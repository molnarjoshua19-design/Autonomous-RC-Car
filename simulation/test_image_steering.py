"""Evaluate image-based steering on the processed CVAT dataset.

The evaluator deliberately keeps inference, post-processing, detection, and
steering as separate timed stages.  A single CNN prediction is made for each
image and is reused by all six pipelines.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from control.steering_controller import SteeringController
from models.unet import UNet
from perception.mask_processing import process_mask
from perception.track_detection import detect_track as detect_v1
from perception.track_detection_v2 import detect_track as detect_v2
from perception.track_detection_v3 import detect_track as detect_v3


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 320
HEIGHT = 240
POINTS = ("near", "middle", "far")
POINT_COLORS = {
    "near": (0, 255, 0),       # BGR: green
    "middle": (0, 255, 255),  # BGR: yellow
    "far": (0, 0, 255),       # BGR: red
}
DEFAULT_MODEL = ROOT / "models" / "unet_test_v6b_best.pth"
DEFAULT_DATASET = ROOT / "dataset" / "processed"
DEFAULT_OUTPUT = ROOT / "results" / "steering" / "evaluation" / "real_images"


@dataclass
class Sample:
    image_path: Path
    mask_path: Path


@dataclass
class Evaluation:
    sample: Sample
    image: np.ndarray
    ground_truth: np.ndarray
    raw_mask: np.ndarray
    processed_mask: np.ndarray
    reference: dict[str, dict[str, Any] | None]
    results: dict[str, dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--kp", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--export", action="store_true", help="Export every comparison image")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--exclude-ambiguous",
        action="store_true",
        help="Exclude samples with multiple mask segments at a measurement row from aggregate metrics",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("--device must be auto, cpu, or cuda")
    return torch.device(requested)


def load_model(model_path: Path, device: torch.device) -> UNet:
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def find_samples(split: str) -> list[Sample]:
    image_dir = DEFAULT_DATASET / split / "images"
    mask_dir = DEFAULT_DATASET / split / "masks"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Expected dataset directories: {image_dir} and {mask_dir}")

    image_exts = {".jpg", ".jpeg", ".png"}
    images: dict[str, Path] = {}
    for path in image_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in image_exts:
            key = path.stem
            if key in images:
                raise ValueError(f"Duplicate image filename stem: {key}")
            images[key] = path

    masks: dict[str, Path] = {}
    for path in mask_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".png":
            key = path.stem
            if key in masks:
                raise ValueError(f"Duplicate mask filename stem: {key}")
            masks[key] = path

    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(
            f"Image/mask stem mismatch: {len(missing_masks)} missing masks, "
            f"{len(missing_images)} missing images"
        )
    samples = [Sample(images[key], masks[key]) for key in sorted(images)]
    if not samples:
        raise ValueError(f"No image/mask pairs found in split {split}")
    return samples


def load_sample(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError(f"Could not load {sample.image_path.name} or its mask")
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Dimension mismatch for {sample.image_path.name}: "
            f"image={image.shape[:2]}, mask={mask.shape}"
        )
    values = np.unique(mask)
    if not np.isin(values, (0, 1, 255)).all():
        raise ValueError(
            f"Mask {sample.mask_path.name} is not binary; values include {values[:12].tolist()}"
        )
    mask = (mask > 0).astype(np.uint8) * 255
    resized_image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(mask, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask


def warm_up(model: UNet, device: torch.device) -> None:
    dummy = torch.zeros((1, 3, HEIGHT, WIDTH), device=device)
    with torch.inference_mode():
        for _ in range(5):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model: UNet, image: np.ndarray, threshold: float, device: torch.device) -> tuple[np.ndarray, float]:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    probabilities = torch.sigmoid(model(tensor))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency = (time.perf_counter() - started) * 1000.0
    mask = (probabilities.squeeze() >= threshold).cpu().numpy().astype(np.uint8) * 255
    return mask, latency


def segmentation_metrics(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    prediction = prediction > 127
    target = target > 127
    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()
    union = tp + fp + fn
    denominator = 2 * tp + fp + fn
    return (
        float(tp / union) if union else 1.0,
        float(2 * tp / denominator) if denominator else 1.0,
    )


def ambiguous_rows(mask: np.ndarray) -> list[str]:
    found = []
    for name, fraction in (("near", 0.83), ("middle", 0.58), ("far", 0.33)):
        row = int(mask.shape[0] * fraction)
        pixels = np.flatnonzero(mask[row] > 0)
        segments = 0 if not len(pixels) else 1 + int(np.count_nonzero(np.diff(pixels) > 1))
        if segments > 1:
            found.append(name)
    return found


def calculate_detection_metrics(
    reference: dict[str, dict[str, Any] | None],
    prediction: dict[str, dict[str, Any] | None],
    controller: SteeringController,
) -> dict[str, Any]:
    errors: dict[str, float] = {}
    for point in POINTS:
        ref = reference.get(point)
        pred = prediction.get(point)
        if ref is not None and pred is not None:
            errors[point] = abs(float(pred["center"]) - float(ref["center"]))
    reference_steering = controller.calculate_steering(reference)
    predicted_steering = controller.calculate_steering(prediction)
    steering_error = (
        abs(predicted_steering - reference_steering)
        if predicted_steering is not None and reference_steering is not None
        else None
    )
    confidence_values = [
        float(prediction[p]["confidence"])
        for p in POINTS
        if prediction.get(p) is not None and prediction[p].get("confidence") is not None
    ]
    return {
        **{f"reference_{p}_center": None if reference.get(p) is None else float(reference[p]["center"]) for p in POINTS},
        **{f"predicted_{p}_center": None if prediction.get(p) is None else float(prediction[p]["center"]) for p in POINTS},
        **{f"{p}_absolute_error": errors.get(p) for p in POINTS},
        "center_mae_px": float(np.mean(list(errors.values()))) if errors else None,
        "reference_steering": reference_steering,
        "predicted_steering": predicted_steering,
        "absolute_steering_error": steering_error,
        "valid_detection_points": sum(prediction.get(p) is not None for p in POINTS),
        "matched_detection_points": len(errors),
        "missing_detection_points": sum(reference.get(p) is not None and prediction.get(p) is None for p in POINTS),
        "false_detection_points": sum(reference.get(p) is None and prediction.get(p) is not None for p in POINTS),
        "false_track_detection": int(reference_steering is None and predicted_steering is not None),
        "false_track_loss": int(reference_steering is not None and predicted_steering is None),
        "detection_confidence": float(np.mean(confidence_values)) if confidence_values else None,
    }


def timed_call(function: Callable[[np.ndarray], Any], mask: np.ndarray) -> tuple[Any, float]:
    started = time.perf_counter()
    value = function(mask)
    return value, (time.perf_counter() - started) * 1000.0


def evaluate_sample(
    sample: Sample,
    model: UNet,
    device: torch.device,
    threshold: float,
    controller: SteeringController,
) -> Evaluation:
    image, ground_truth = load_sample(sample)
    raw_mask, inference_ms = predict(model, image, threshold, device)
    filtered_mask, processing_ms = timed_call(lambda m: process_mask(m, select_main=True), raw_mask.copy())
    reference = detect_v1(ground_truth)
    detectors: dict[str, Callable[[np.ndarray], dict[str, Any]]] = {
        "V1": detect_v1,
        "V2": detect_v2,
        "V3": detect_v3,
    }
    variants = {"raw": (raw_mask, 0.0), "processed": (filtered_mask, processing_ms)}
    results: dict[str, dict[str, Any]] = {}
    for variant, (mask, mask_processing_ms) in variants.items():
        iou, dice = segmentation_metrics(mask, ground_truth)
        for algorithm, detector in detectors.items():
            track, detection_ms = timed_call(detector, mask)
            started = time.perf_counter()
            metrics = calculate_detection_metrics(reference, track, controller)
            steering_ms = (time.perf_counter() - started) * 1000.0
            pipeline = f"{variant}_{algorithm}"
            results[pipeline] = {
                "pipeline": pipeline,
                "variant": variant,
                "algorithm": algorithm,
                "track": track,
                "segmentation_iou": iou,
                "dice_score": dice,
                "cnn_inference_latency_ms": inference_ms,
                "mask_processing_latency_ms": mask_processing_ms,
                "track_detection_latency_ms": detection_ms,
                "steering_calculation_latency_ms": steering_ms,
                "total_pipeline_latency_ms": inference_ms + mask_processing_ms + detection_ms + steering_ms,
                **metrics,
            }
    return Evaluation(sample, image, ground_truth, raw_mask, filtered_mask, reference, results)


def finite_values(rows: list[dict[str, Any]], key: str, include_ambiguous: bool = True) -> list[float]:
    values = []
    for row in rows:
        if not include_ambiguous and row.get("ambiguous_ground_truth"):
            continue
        value = row.get(key)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return values


def flatten_rows(evaluations: list[Evaluation]) -> list[dict[str, Any]]:
    rows = []
    for evaluation in evaluations:
        ambiguous = ",".join(ambiguous_rows(evaluation.ground_truth))
        for result in evaluation.results.values():
            row = {
                "image_filename": evaluation.sample.image_path.name,
                "image_path": str(evaluation.sample.image_path),
                "mask_path": str(evaluation.sample.mask_path),
                "ambiguous_ground_truth": bool(ambiguous),
                "ambiguous_measurement_rows": ambiguous or None,
            }
            row.update({key: value for key, value in result.items() if key != "track"})
            rows.append(row)
    return rows


def aggregate_summary(rows: list[dict[str, Any]], exclude_ambiguous: bool) -> list[dict[str, Any]]:
    summaries = []
    for pipeline in ("raw_V1", "raw_V2", "raw_V3", "processed_V1", "processed_V2", "processed_V3"):
        pipeline_rows = [r for r in rows if r["pipeline"] == pipeline]
        included = [r for r in pipeline_rows if not exclude_ambiguous or not r["ambiguous_ground_truth"]]
        steering_errors = finite_values(included, "absolute_steering_error")
        latencies = finite_values(included, "total_pipeline_latency_ms")
        center_errors = finite_values(included, "center_mae_px")
        ious = finite_values(included, "segmentation_iou")
        dices = finite_values(included, "dice_score")
        refs = [(r["reference_steering"], r["predicted_steering"]) for r in included
                if r["reference_steering"] is not None and r["predicted_steering"] is not None]
        signed_errors = [pred - ref for ref, pred in refs]
        summary = {
            "pipeline": pipeline,
            "evaluated_images": len(pipeline_rows),
            "aggregate_images": len(included),
            "ambiguous_images_excluded": len(pipeline_rows) - len(included),
            "mean_center_mae_px": float(np.mean(center_errors)) if center_errors else None,
            "mean_steering_mae": float(np.mean(steering_errors)) if steering_errors else None,
            "steering_rmse": float(np.sqrt(np.mean(np.square(signed_errors)))) if signed_errors else None,
            "median_steering_error": float(np.median(steering_errors)) if steering_errors else None,
            "maximum_steering_error": float(np.max(steering_errors)) if steering_errors else None,
            "steering_error_p95": float(np.percentile(steering_errors, 95)) if steering_errors else None,
            "mean_segmentation_iou": float(np.mean(ious)) if ious else None,
            "mean_dice_score": float(np.mean(dices)) if dices else None,
            "valid_detection_rate": float(np.mean([r["valid_detection_points"] == 3 for r in included])) if included else None,
            "false_track_detection_count": int(sum(r["false_track_detection"] for r in included)),
            "false_track_loss_count": int(sum(r["false_track_loss"] for r in included)),
            "mean_processing_latency_ms": float(np.mean(latencies)) if latencies else None,
            "processing_latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "center_mae_samples": len(center_errors),
            "steering_mae_samples": len(steering_errors),
            "steering_rmse_samples": len(signed_errors),
            "segmentation_iou_samples": len(ious),
            "dice_samples": len(dices),
            "latency_samples": len(latencies),
        }
        summaries.append(summary)
    return summaries


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: ("N/A" if value is None else value) for key, value in row.items()} for row in rows)


def draw_track(canvas: np.ndarray, track: dict[str, dict[str, Any] | None], color: tuple[int, int, int], thickness: int = 2) -> None:
    points = []
    for point in POINTS:
        detection = track.get(point)
        if detection is None:
            continue
        row = int(detection["row"])
        left, right, center = int(detection["left"]), int(detection["right"]), int(detection["center"])
        cv2.line(canvas, (left, row), (right, row), color, thickness)
        cv2.circle(canvas, (left, row), 3, (255, 0, 0), -1)
        cv2.circle(canvas, (right, row), 3, (255, 0, 0), -1)
        cv2.circle(canvas, (center, row), 5, POINT_COLORS[point], -1)
        points.append((center, row))
    if len(points) >= 2:
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, (255, 0, 255), 2)


def draw_arrow(canvas: np.ndarray, steering: float | None) -> None:
    if steering is None:
        return
    start = (WIDTH // 2, HEIGHT - 8)
    end = (int(WIDTH / 2 + float(steering) * 100), HEIGHT - 52)
    cv2.arrowedLine(canvas, start, end, (0, 165, 255), 3, tipLength=0.25)


def text_value(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def create_comparison_image(evaluation: Evaluation, variant: str) -> np.ndarray:
    mask = evaluation.raw_mask if variant == "raw" else evaluation.processed_mask
    panels = []
    for algorithm in ("V1", "V2", "V3"):
        result = evaluation.results[f"{variant}_{algorithm}"]
        canvas = cv2.resize(evaluation.image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).copy()
        green = canvas.copy()
        green[mask > 127] = (0, 130, 0)
        canvas = cv2.addWeighted(canvas, 0.60, green, 0.40, 0)
        draw_track(canvas, evaluation.reference, (255, 0, 0), 1)
        draw_track(canvas, result["track"], (255, 0, 0), 2)
        draw_arrow(canvas, result["predicted_steering"])
        header = np.zeros((35, WIDTH, 3), dtype=np.uint8)
        cv2.putText(header, f"{variant.title()} + Track {algorithm}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        info = np.zeros((145, WIDTH, 3), dtype=np.uint8)
        lines = [
            f"Ref/P: {text_value(result['reference_steering'])} / {text_value(result['predicted_steering'])}",
            f"Center MAE: {text_value(result['center_mae_px'], 1)} px | Steer err: {text_value(result['absolute_steering_error'])}",
            f"Valid/matched: {result['valid_detection_points']}/3 / {result['matched_detection_points']}",
            f"IoU/Dice: {text_value(result['segmentation_iou'], 3)} / {text_value(result['dice_score'], 3)}",
            f"Latency: {text_value(result['total_pipeline_latency_ms'], 2)} ms",
            "Blue=reference boundaries; colored points=predicted centers",
        ]
        for index, line in enumerate(lines):
            cv2.putText(info, line, (6, 19 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, canvas, info)))
    heading = np.zeros((38, WIDTH * 3, 3), dtype=np.uint8)
    ambiguous = ", ".join(ambiguous_rows(evaluation.ground_truth)) or "none"
    cv2.putText(heading, f"{evaluation.sample.image_path.name} | ambiguous rows: {ambiguous}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((heading, np.hstack(panels)))


def save_plots(summaries: list[dict[str, Any]], rows: list[dict[str, Any]], folder: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        print(f"Warning: plots skipped because matplotlib is unavailable: {error}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    labels = [s["pipeline"] for s in summaries]

    def bar(name: str, key: str, ylabel: str) -> None:
        values = [s[key] if s[key] is not None else np.nan for s in summaries]
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(labels, values)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=35)
        figure.tight_layout()
        figure.savefig(folder / name, dpi=150)
        plt.close(figure)

    bar("mean_center_mae.png", "mean_center_mae_px", "pixels")
    bar("mean_steering_mae.png", "mean_steering_mae", "absolute steering error")
    bar("steering_rmse.png", "steering_rmse", "steering RMSE")
    bar("processing_latency.png", "mean_processing_latency_ms", "milliseconds")
    for metric, filename, title in (("segmentation_iou", "segmentation_iou.png", "IoU"), ("dice_score", "segmentation_dice.png", "Dice")):
        figure, axis = plt.subplots(figsize=(10, 5))
        for variant in ("raw", "processed"):
            vals = [r[metric] for r in rows if r["variant"] == variant]
            axis.boxplot(vals, positions=[0 if variant == "raw" else 1], tick_labels=[variant])
        axis.set_title(f"Raw versus processed segmentation {title}")
        figure.tight_layout()
        figure.savefig(folder / filename, dpi=150)
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 6))
    for pipeline in labels:
        data = [r for r in rows if r["pipeline"] == pipeline and r["reference_steering"] is not None and r["predicted_steering"] is not None]
        axis.scatter([r["reference_steering"] for r in data], [r["predicted_steering"] for r in data], s=10, label=pipeline)
    axis.set_xlabel("reference steering")
    axis.set_ylabel("predicted steering")
    axis.legend(fontsize=7)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(folder / "reference_vs_predicted_steering.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(10, 5))
    for pipeline in labels:
        values = finite_values([r for r in rows if r["pipeline"] == pipeline], "absolute_steering_error")
        axis.hist(values, bins=20, alpha=0.35, label=pipeline)
    axis.set_xlabel("absolute steering error")
    axis.set_ylabel("samples")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(folder / "steering_error_distribution.png", dpi=150)
    plt.close(figure)


def export_images(evaluations: list[Evaluation], output: Path, export_all: bool) -> None:
    comparison = output / "comparison_images"
    comparison.mkdir(parents=True, exist_ok=True)
    if export_all:
        for evaluation in evaluations:
            for variant in ("raw", "processed"):
                filename = f"{evaluation.sample.image_path.stem}_{variant}.png"
                cv2.imwrite(str(comparison / filename), create_comparison_image(evaluation, variant))
    for pipeline in ("raw_V1", "raw_V2", "raw_V3", "processed_V1", "processed_V2", "processed_V3"):
        ranked = sorted(
            evaluations,
            key=lambda item: item.results[pipeline]["absolute_steering_error"]
            if item.results[pipeline]["absolute_steering_error"] is not None else -1,
            reverse=True,
        )[:10]
        for rank, evaluation in enumerate(ranked, 1):
            variant = evaluation.results[pipeline]["variant"]
            path = comparison / f"worst_{pipeline}_{rank:02d}_{evaluation.sample.image_path.stem}.png"
            cv2.imwrite(str(path), create_comparison_image(evaluation, variant))


def interactive(evaluations: list[Evaluation], output: Path, export_all: bool) -> None:
    if not evaluations:
        return
    index = 0
    variant = "raw"
    window = "Image Steering Evaluation"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print("A: previous | D: next | F: raw/processed | S: save | E: export all | R: reset | Q: quit")
    try:
        while True:
            display = create_comparison_image(evaluations[index], variant)
            cv2.imshow(window, display)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("a"), ord("A")):
                index = (index - 1) % len(evaluations)
            elif key in (ord("d"), ord("D")):
                index = (index + 1) % len(evaluations)
            elif key in (ord("f"), ord("F")):
                variant = "processed" if variant == "raw" else "raw"
            elif key in (ord("r"), ord("R")):
                index = 0
            elif key in (ord("s"), ord("S")):
                path = output / "comparison_images" / f"current_{evaluations[index].sample.image_path.stem}_{variant}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), display)
                print(f"Saved {path}")
            elif key in (ord("e"), ord("E")):
                export_images(evaluations, output, True)
                print(f"Exported comparisons to {output / 'comparison_images'}")
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    device = resolve_device(args.device)
    samples = find_samples(args.split)
    if args.limit is not None:
        samples = samples[:args.limit]
    model = load_model(args.model, device)
    warm_up(model, device)
    controller = SteeringController(kp=args.kp)
    print(f"Device: {device} | split: {args.split} | samples: {len(samples)}")

    evaluations = []
    for index, sample in enumerate(samples, 1):
        evaluations.append(evaluate_sample(sample, model, device, args.threshold, controller))
        if index == 1 or index % 25 == 0 or index == len(samples):
            print(f"Evaluated {index}/{len(samples)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output_dir / f"{args.split}_{timestamp}"
    output.mkdir(parents=True, exist_ok=True)
    rows = flatten_rows(evaluations)
    summaries = aggregate_summary(rows, args.exclude_ambiguous)
    write_csv(output / "image_results.csv", rows)
    write_csv(output / "summary.csv", summaries)
    with (output / "summary.json").open("w") as handle:
        json.dump(json_safe(summaries), handle, indent=2)
    configuration = {
        "model": str(args.model), "split": args.split, "threshold": args.threshold,
        "input_resolution": [WIDTH, HEIGHT], "device": str(device), "kp": args.kp,
        "weights": {"near": 0.2, "middle": 0.3, "far": 0.5},
        "process_mask_select_main": True, "exclude_ambiguous": args.exclude_ambiguous,
        "sample_count": len(samples), "timestamp": timestamp,
    }
    with (output / "configuration.json").open("w") as handle:
        json.dump(configuration, handle, indent=2)
    save_plots(summaries, rows, output / "plots")
    export_images(evaluations, output, args.export)
    ambiguous_count = sum(bool(ambiguous_rows(e.ground_truth)) for e in evaluations)
    print(f"Ambiguous ground-truth images: {ambiguous_count}")
    print(f"Results: {output}")
    if not args.no_display:
        interactive(evaluations, output, args.export)


if __name__ == "__main__":
    main()
