"""Offline Geometry V2.4 bench analysis and coverage-threshold evaluation.

This tool consumes exported ``frame_results.csv`` files only.  It never opens
Pixhawk, camera, or steering hardware and never transmits RC overrides.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.geometry_steering_v2_4 import GeometrySteeringControllerV2_4


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in csv.DictReader(path.open(newline="")):
        row["timestamp"] = float(row.get("timestamp") or 0.0)
        row["original_valid"] = row.get("final_steering", "") not in ("", "None")
        row["original_confidence"] = float(row.get("overall_confidence") or 0.0)
        row["geometry_rows_parsed"] = json.loads(row.get("geometry_rows") or "[]")
        valid = [item for item in row["geometry_rows_parsed"] if item.get("valid")]
        z = [float(item["z"]) for item in valid]
        row["coverage"] = max(z) - min(z) if z else 0.0
        row["valid_point_count"] = len(valid)
        row["valid_z"] = z
        rows.append(row)
    return rows


def periods(rows: list[dict[str, Any]], valid_key: str = "original_valid") -> list[dict[str, Any]]:
    invalid = [index for index, row in enumerate(rows) if not row[valid_key]]
    result: list[dict[str, Any]] = []
    if not invalid:
        return result
    start = previous = invalid[0]
    for index in invalid[1:]:
        if index == previous + 1:
            previous = index
            continue
        result.append(_period(rows, start, previous))
        start = previous = index
    result.append(_period(rows, start, previous))
    return result


def _period(rows: list[dict[str, Any]], start: int, end: int) -> dict[str, Any]:
    next_valid = next((index for index in range(end + 1, len(rows)) if rows[index]["original_valid"]), None)
    return {
        "start_frame_index": start,
        "end_frame_index": end,
        "frame_count": end - start + 1,
        "start_time": rows[start]["timestamp"],
        "end_time": rows[end]["timestamp"],
        "duration_seconds": max(0.0, rows[end]["timestamp"] - rows[start]["timestamp"]),
        "isolated": start == end,
        "time_until_valid_seconds": None if next_valid is None else max(0.0, rows[next_valid]["timestamp"] - rows[end]["timestamp"]),
        "first_failure_confidence": rows[start]["original_confidence"],
        "first_failure_coverage": rows[start]["coverage"],
        "first_failure_valid_points": rows[start]["valid_point_count"],
    }


def threshold_result(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    controller = GeometrySteeringControllerV2_4(min_vertical_coverage=threshold)
    outputs: list[float | None] = []
    point_counts: list[int] = []
    z_values: list[float] = []
    for row in rows:
        valid_measurements = [item for item in row["geometry_rows_parsed"] if item.get("valid")]
        geometry = {
            "valid_measurements": valid_measurements,
            "image_size": {"width": 320, "height": 240},
            "fit": {"candidate_point_count": len(valid_measurements)},
        }
        result = controller.calculate(geometry, timestamp=row["timestamp"])
        outputs.append(result.get("steering") if result.get("valid") else None)
        point_counts.append(int(result.get("confidence_components", {}).get("valid_point_count", len(valid_measurements))))
        z_values.extend(float(item["z"]) for item in valid_measurements)
    valid = np.asarray([value for value in outputs if value is not None], dtype=float)
    changes = np.abs(np.diff(valid)) if len(valid) > 1 else np.asarray([], dtype=float)
    no_points = sum(count == 0 for count in point_counts)
    relaxed_accepts = sum(value is not None and not row["original_valid"] for value, row in zip(outputs, rows))
    return {
        "minimum_vertical_coverage": threshold,
        "frames": len(rows),
        "valid_frames": int(len(valid)),
        "valid_fraction": float(len(valid) / max(1, len(rows))),
        "mean_abs_steering_change": float(np.mean(changes)) if len(changes) else None,
        "p95_abs_steering_change": float(np.percentile(changes, 95)) if len(changes) else None,
        "steering_std": float(np.std(valid)) if len(valid) else None,
        "potential_relaxed_accepts": relaxed_accepts,
        "complete_track_loss_frames_rejected": no_points,
        "valid_point_count_mean": float(np.mean(point_counts)) if point_counts else None,
        "invalid_periods": len(periods([{**row, "original_valid": value is not None} for row, value in zip(rows, outputs)])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows: list[dict[str, Any]], output: Path, label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = [row["timestamp"] - rows[0]["timestamp"] for row in rows]
    coverage = [row["coverage"] for row in rows]
    confidence = [row["original_confidence"] for row in rows]
    points = [row["valid_point_count"] for row in rows]
    steering = [float(row["final_steering"]) if row["original_valid"] else np.nan for row in rows]
    state = [row.get("supervisor_state", "") for row in rows]
    figure, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    axes[0].plot(time, coverage); axes[0].axhline(.25, color="r", linestyle="--"); axes[0].set_ylabel("coverage")
    axes[1].plot(time, confidence); axes[1].set_ylabel("confidence"); axes[1].set_ylim(0, 1)
    axes[2].plot(time, points); axes[2].set_ylabel("valid points")
    axes[3].plot(time, steering); axes[3].set_ylabel("steering")
    axes[4].plot(time, [1 if value == "ACTIVE" else 0 for value in state]); axes[4].set_ylabel("ACTIVE"); axes[4].set_xlabel("time (s)")
    figure.suptitle(label); figure.tight_layout(); figure.savefig(output / "geometry_v24_bench_timeline.png", dpi=150); plt.close(figure)


def analyze(path: Path, output_root: Path) -> dict[str, Any]:
    rows = read_rows(path)
    output = output_root / path.parent.name
    output.mkdir(parents=True, exist_ok=True)
    invalid_periods = periods(rows)
    for row in rows:
        row.pop("geometry_rows_parsed", None)
        row.pop("valid_z", None)
    write_csv(output / "coverage_analysis.csv", rows)
    write_csv(output / "invalid_periods.csv", invalid_periods)
    thresholds = [threshold_result(read_rows(path), threshold) for threshold in (.30, .25, .20, .15, .10)]
    write_csv(output / "threshold_evaluation.csv", thresholds)
    make_plots(read_rows(path), output, path.parent.name)
    summary = {
        "source": str(path), "frames": len(rows),
        "coverage_distribution": {key: float(value) for key, value in zip(("min", "median", "p95", "max"), np.percentile([row["coverage"] for row in rows], [0, 50, 95, 100]))},
        "invalid_frames": sum(not row["original_valid"] for row in rows),
        "invalid_periods": len(invalid_periods),
        "isolated_invalid_frames": sum(item["isolated"] for item in invalid_periods),
        "sustained_invalid_periods": sum(not item["isolated"] for item in invalid_periods),
        "periods": invalid_periods,
        "thresholds": thresholds,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("results/steering/bench_geometry_v2_4_usb"))
    parser.add_argument("--output-root", type=Path, default=Path("results/steering/bench_geometry_v2_4_usb/analysis"))
    args = parser.parse_args()
    summaries = [analyze(path, args.output_root) for path in sorted(args.input_root.glob("*/frame_results.csv"))]
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
