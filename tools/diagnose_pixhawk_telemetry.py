"""Read-only MAVLink telemetry diagnostics and bench-log analysis.

This tool never sends RC overrides, arm/disarm commands, mode changes, or
parameter writes.  In live modes one background thread is the only MAVLink
reader; inference, geometry, and display work run outside that reader.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
import sys

import cv2

# Keep both ``python -m tools.diagnose_pixhawk_telemetry`` and direct script
# execution usable from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hardware.pixhawk_connection import PixhawkConnection


MESSAGE_TYPES = ("HEARTBEAT", "RC_CHANNELS", "SERVO_OUTPUT_RAW")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def numeric(value: Any) -> float | None:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, max(0, int(math.ceil(fraction * len(values))) - 1))
    return values[index]


def plot_age_samples(samples: list[dict[str, Any]], output: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not samples:
        return
    elapsed = [numeric(row.get("elapsed_s")) for row in samples]
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, color in (("heartbeat_age", "tab:blue"), ("rc_age", "tab:orange"), ("servo_age", "tab:green")):
        ax.plot(elapsed, [numeric(row.get(name)) for row in samples], label=name, color=color, linewidth=1)
    ax.axhline(0.75, color="tab:orange", linestyle="--", alpha=.5, label="RC safety threshold")
    ax.axhline(2.5, color="tab:blue", linestyle="--", alpha=.5, label="heartbeat safety threshold")
    ax.set(xlabel="Elapsed time (s)", ylabel="Telemetry age (s)", title=title)
    ax.grid(alpha=.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def bench_analysis(bench_dir: Path, output_root: Path) -> dict[str, Any]:
    hardware = list(csv.DictReader((bench_dir / "hardware_telemetry.csv").open(newline="")))
    frames = list(csv.DictReader((bench_dir / "frame_results.csv").open(newline="")))
    events = list(csv.DictReader((bench_dir / "telemetry_events.csv").open(newline="")))
    transmissions = list(csv.DictReader((bench_dir / "transmission_events.csv").open(newline="")))
    output = output_root / bench_dir.name
    output.mkdir(parents=True, exist_ok=True)

    frame_by_number = {str(row.get("frame_number")): row for row in frames}
    age_samples: list[dict[str, Any]] = []
    for row in hardware:
        frame = frame_by_number.get(str(row.get("frame_number")), {})
        age_samples.append({
            "frame_number": row.get("frame_number"),
            "elapsed_s": numeric(frame.get("timestamp")) - numeric(frames[0].get("timestamp")) if frames else None,
            "heartbeat_age": row.get("heartbeat_age"),
            "rc_age": row.get("rc_age"),
            "servo_age": row.get("servo_age"),
            "supervisor_state": row.get("supervisor_state"),
            "active_fault": row.get("active_fault"),
        })
    write_csv(output / "telemetry_age_samples.csv", age_samples)
    plot_age_samples(age_samples, output / "telemetry_age.png", f"MAVLink telemetry age — {bench_dir.name}")

    marker_rows: list[dict[str, Any]] = []
    previous_state = None
    for row in frames:
        state = row.get("supervisor_state")
        if state != previous_state:
            marker_rows.append({"event": state, "frame_number": row.get("frame_number"), "elapsed_s": numeric(row.get("timestamp")) - numeric(frames[0].get("timestamp")), "reason": row.get("active_fault") or row.get("command_rejection_reason")})
        if row.get("transmitted_rc1_pwm") not in (None, ""):
            marker_rows.append({"event": "first_or_transmitted_rc1", "frame_number": row.get("frame_number"), "elapsed_s": numeric(row.get("timestamp")) - numeric(frames[0].get("timestamp")), "reason": row.get("transmitted_rc1_pwm")})
        previous_state = state
    write_csv(output / "event_markers.csv", marker_rows)

    summary: dict[str, Any] = {"bench_directory": str(bench_dir), "frames": len(frames), "telemetry_rows": len(hardware),
                                "transmission_events": len(transmissions), "state_counts": dict(Counter(row.get("supervisor_state") for row in frames))}
    for name, key in (("heartbeat", "heartbeat_age"), ("rc", "rc_age"), ("servo", "servo_age")):
        values = [numeric(row.get(key)) for row in hardware]
        values = [value for value in values if value is not None]
        summary[f"max_{name}_age_s"] = max(values) if values else None
        summary[f"p95_{name}_age_s"] = percentile(values, .95)
    for message_type in MESSAGE_TYPES:
        rows = [row for row in events if row.get("message_type") == message_type]
        intervals = [numeric(row.get("interval")) for row in rows]
        intervals = [value for value in intervals if value is not None]
        gaps = [int(numeric(row.get("sequence_gap")) or 0) for row in rows]
        summary[f"{message_type.lower()}_event_count"] = len(rows)
        summary[f"{message_type.lower()}_max_interval_s"] = max(intervals) if intervals else None
        summary[f"{message_type.lower()}_missing_sequence_packets"] = sum(max(0, gap - 1) for gap in gaps)
    for key in ("receive_loop_max_interval", "receive_loop_max_duration"):
        values = [numeric(row.get(key)) for row in hardware]
        values = [value for value in values if value is not None]
        summary[key] = max(values) if values else None
    summary["receive_errors"] = sorted({row.get("receive_errors") for row in hardware if row.get("receive_errors") not in (None, "", "[]")})
    summary["sequence_gap_snapshots"] = sorted({row.get("sequence_gaps") for row in hardware if row.get("sequence_gaps") not in (None, "", "{}")})
    if frames:
        summary["run_duration_s"] = numeric(frames[-1].get("timestamp")) - numeric(frames[0].get("timestamp"))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _read_loop(connection: PixhawkConnection, stop: threading.Event, samples: list[dict[str, Any]], start: float) -> None:
    """The sole MAVLink reader for live diagnostics."""
    while not stop.is_set():
        loop_start = time.monotonic()
        try:
            connection.poll_available(max_messages=256, timeout=.05)
        except Exception as exc:
            connection.record_receive_error(exc)
            samples.append({"elapsed_s": time.monotonic() - start, "error": str(exc)})
            return
        samples.append({
            "elapsed_s": time.monotonic() - start,
            "receive_loop_duration_s": time.monotonic() - loop_start,
            "heartbeat_age": connection.telemetry_age("HEARTBEAT"),
            "rc_age": connection.telemetry_age("RC_CHANNELS"),
            "servo_age": connection.telemetry_age("SERVO_OUTPUT_RAW"),
        })


def _open_source(args: argparse.Namespace) -> cv2.VideoCapture:
    source: int | str = args.video if args.video else int(args.camera) if str(args.camera).isdigit() else args.camera
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera/video source: {source}")
    return capture


def live_diagnostic(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    connection = PixhawkConnection(args.device, args.baud, gcs_system_id=args.gcs_sysid)
    connection.connect()
    interval_requests = None
    if args.request_intervals:
        interval_requests = connection.request_telemetry_streams(
            heartbeat_hz=1.0,
            rc_channels_hz=args.rc_frequency,
            servo_output_raw_hz=args.servo_frequency,
        )
    stop = threading.Event()
    reader_samples: list[dict[str, Any]] = []
    start = time.monotonic()
    reader = threading.Thread(target=_read_loop, args=(connection, stop, reader_samples, start), name="diagnostic-mavlink-reader", daemon=True)
    reader.start()

    capture = None
    pipeline = None
    if args.mode != "telemetry":
        from simulation.test_image_steering import load_model, resolve_device, warm_up
        from control.live_steering_pipeline import LiveSteeringPipeline
        from simulation.run_live_steering import draw_result
        capture = _open_source(args)
        device = resolve_device(args.device_for_model)
        model = load_model(Path(args.model), device)
        warm_up(model, device)
        pipeline = LiveSteeringPipeline(model, device, fps=args.fps, pipeline="geometry_v2_4",
                                        threshold=.5, max_steering=1.0, steering_rate=1.5,
                                        geometry_v24_width_calibration=args.width_calibration,
                                        geometry_min_confidence=.55, geometry_parameters=None,
                                        median_window=3, ema_alpha=.5)

    processing_rows: list[dict[str, Any]] = []
    age_rows: list[dict[str, Any]] = []
    window = "Pixhawk telemetry diagnostic"
    if args.mode == "visualization" and not args.no_display:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while time.monotonic() - start < args.duration:
            sample_time = time.monotonic() - start
            age_rows.append({"elapsed_s": sample_time, "heartbeat_age": connection.telemetry_age("HEARTBEAT"),
                             "rc_age": connection.telemetry_age("RC_CHANNELS"), "servo_age": connection.telemetry_age("SERVO_OUTPUT_RAW")})
            if capture is None:
                time.sleep(.02)
                continue
            ok, frame = capture.read()
            if not ok:
                break
            t0 = time.perf_counter()
            result = pipeline.process(frame, sample_time)
            inference_ms = float(result.inference_ms)
            geometry_ms = float(result.detection_ms + result.confidence_ms + result.filter_ms + result.rate_limit_ms)
            visualization_ms = 0.0
            if args.mode == "visualization":
                v0 = time.perf_counter()
                processing_fps = 1.0 / max(1e-9, time.perf_counter() - t0)
                telemetry = {
                    "heartbeat_age": connection.telemetry_age("HEARTBEAT"),
                    "rc_age": connection.telemetry_age("RC_CHANNELS"),
                    "servo_age": connection.telemetry_age("SERVO_OUTPUT_RAW"),
                    "heartbeat_rate_hz": connection.message_rate("HEARTBEAT"),
                    "rc_message_rate_hz": connection.message_rate("RC_CHANNELS"),
                    "servo_message_rate_hz": connection.message_rate("SERVO_OUTPUT_RAW"),
                    "heartbeat_max_interval": connection.message_max_interval("HEARTBEAT"),
                    "rc_max_interval": connection.message_max_interval("RC_CHANNELS"),
                    "servo_max_interval": connection.message_max_interval("SERVO_OUTPUT_RAW"),
                    "transmitted_count": 0,
                    "transmission_frequency_hz": 0.0,
                    "last_transmitted_pwm": None,
                    "last_transmit_age": None,
                    "command_age": None,
                    "rc1": None,
                    "servo1": None,
                    "swb": None,
                    "hardware_authorized": False,
                    "supervisor_state": "DIAGNOSTIC_READ_ONLY",
                    "processing_fps": processing_fps,
                    "geometry_min_vertical_coverage": pipeline.geometry_controller.min_vertical_coverage,
                }
                display = draw_result(frame, result, "diagnostic", None, telemetry, None, None)
                if not args.no_display:
                    cv2.imshow(window, display)
                    cv2.waitKey(1)
                visualization_ms = (time.perf_counter() - v0) * 1000.0
            elapsed_processing = time.perf_counter() - t0
            processing_rows.append({"elapsed_s": sample_time, "processing_fps": 1.0 / max(1e-9, elapsed_processing), "total_processing_ms": elapsed_processing * 1000.0,
                                    "inference_ms": inference_ms, "geometry_ms": geometry_ms,
                                    "visualization_ms": visualization_ms, "steering_valid": result.final_steering is not None,
                                    "steering_command": result.final_steering,
                                    "geometry_confidence": result.steering_components.get("overall_confidence") if result.steering_components else None,
                                    "geometry_vertical_coverage": result.steering_components.get("confidence_components", {}).get("vertical_coverage") if result.steering_components else None,
                                    "geometry_min_vertical_coverage": pipeline.geometry_controller.min_vertical_coverage if result.steering_components else None,
                                    "geometry_valid_point_count": result.steering_components.get("confidence_components", {}).get("valid_point_count") if result.steering_components else None,
                                    "geometry": result.geometry,
                                    "steering_components": result.steering_components,
                                    "mask_foreground_pixels": int((result.raw_mask > 127).sum()),
                                    "pipeline": result.pipeline_name})
    finally:
        stop.set()
        reader.join(timeout=2.0)
        if capture is not None:
            capture.release()
        if args.mode == "visualization" and not args.no_display:
            cv2.destroyAllWindows()
        connection.close()

    write_csv(output / "receive_loop_samples.csv", reader_samples)
    write_csv(output / "telemetry_age_samples.csv", age_rows)
    write_csv(output / "processing_samples.csv", processing_rows)
    plot_age_samples(age_rows, output / "telemetry_age.png", f"Telemetry age — diagnostic mode {args.mode}")
    summary = {"mode": args.mode, "duration_requested_s": args.duration, "reader_samples": len(reader_samples),
               "processing_samples": len(processing_rows), "receive_errors": connection.receive_errors,
               "message_interval_requests": interval_requests,
               "telemetry": connection.telemetry_diagnostics(),
               "max_observed_reader_duration_s": max((numeric(row.get("receive_loop_duration_s")) or 0 for row in reader_samples), default=0),
               "max_observed_reader_interval_s": max((numeric(reader_samples[i].get("elapsed_s")) - numeric(reader_samples[i - 1].get("elapsed_s")) for i in range(1, len(reader_samples))), default=0),
               "max_heartbeat_age_s": max((numeric(row.get("heartbeat_age")) or 0 for row in age_rows), default=0),
               "max_rc_age_s": max((numeric(row.get("rc_age")) or 0 for row in age_rows), default=0),
               "max_servo_age_s": max((numeric(row.get("servo_age")) or 0 for row in age_rows), default=0)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("telemetry", "inference", "visualization", "bench-log"), default="telemetry")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--gcs-sysid", type=int, default=255)
    parser.add_argument("--camera", default="1")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("saved_models/unet_test_v6b_best.pth"))
    parser.add_argument("--device-for-model", default="cuda")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--request-intervals", action="store_true",
                        help="opt in to one-shot SET_MESSAGE_INTERVAL requests")
    parser.add_argument("--rc-frequency", dest="rc_frequency", type=float, default=5.0)
    parser.add_argument("--servo-frequency", dest="servo_frequency", type=float, default=5.0)
    parser.add_argument("--width-calibration", default="results/steering/geometry_v2_4/calibration/width_calibration.json")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/steering/telemetry_diagnostics"))
    parser.add_argument("--bench-dir", action="append", type=Path)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    output = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "bench-log":
        if not args.bench_dir:
            raise SystemExit("bench-log mode requires at least one --bench-dir")
        summaries = [bench_analysis(path, output) for path in args.bench_dir]
        (output / "all_summaries.json").write_text(json.dumps(summaries, indent=2, default=str))
        print(f"Bench diagnostic output: {output}")
        return
    summary = live_diagnostic(args, output)
    print(json.dumps(summary, indent=2, default=str))
    print(f"Diagnostic output: {output}")


if __name__ == "__main__":
    main()
