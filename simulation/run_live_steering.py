"""Live camera/recorded-video steering integration.

Visualization is the default. Hardware transmission requires both
``--hardware-enable`` and ``--confirm-secured`` and is never enabled by this
module implicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from control.live_steering_pipeline import LiveSteeringPipeline, LiveSteeringResult
from control.steering_confidence_v3 import ConfidenceV3Parameters
from hardware.live_steering_supervisor import LiveSteeringSupervisor
from hardware.pixhawk_connection import PixhawkConnection
from hardware.pixhawk_steering import PixhawkSteering
from hardware.pwm_mapping import SteeringPWMMapper
from control.steering_rate_limiter import SteeringRateLimiter
from perception.live_camera import CameraFrame, LiveCamera
from perception.track_geometry_v2 import GeometryParameters
from simulation.test_image_steering import HEIGHT, ROOT, WIDTH, load_model, resolve_device, warm_up


DEFAULT_MODEL = ROOT / "models" / "unet_test_v6b_best.pth"
DEFAULT_OUTPUT = ROOT / "results" / "steering" / "live"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("visualization", "bench", "assisted"), default="visualization")
    parser.add_argument("--video", type=Path, help="original recording for deterministic dry-run testing")
    parser.add_argument("--camera", default=None, help="USB index, /dev/videoN, or RTSP URL")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--pipeline", choices=("baseline_filter", "confidence_v3_filter", "baseline", "confidence_v3", "geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"), default="geometry_v2_4")
    parser.add_argument("--kp", type=float, default=.8,
                        help="proportional steering gain (default: 0.8)")
    parser.add_argument("--max-steering", type=float, default=1.0,
                        help="maximum normalized steering magnitude (default: 1.0)")
    parser.add_argument("--steering-rate", type=float, default=1.5,
                        help="normalized steering slew rate in units/s (default: 1.5)")
    parser.add_argument("--geometry-k-lateral", type=float, default=1.0)
    parser.add_argument("--geometry-k-heading", type=float, default=1.5)
    parser.add_argument("--geometry-k-curvature", type=float, default=1.0)
    parser.add_argument("--geometry-v22-k-lateral", type=float, default=1.0)
    parser.add_argument("--geometry-v22-k-heading", type=float, default=.8)
    parser.add_argument("--geometry-v22-k-curvature", type=float, default=.5)
    parser.add_argument("--geometry-v22-min-lookahead-separation", type=float, default=.07)
    parser.add_argument("--geometry-v23-k-theta", type=float, default=1.0)
    parser.add_argument("--geometry-v23-theta-max-degrees", type=float, default=30.0)
    parser.add_argument("--geometry-v24-k-theta", type=float, default=1.0)
    parser.add_argument("--geometry-v24-theta-max-degrees", type=float, default=30.0)
    parser.add_argument("--geometry-v24-width-calibration", type=Path, default=ROOT / "calibration" / "width_calibration.json")
    parser.add_argument("--geometry-min-confidence", type=float, default=.55)
    parser.add_argument("--geometry-min-vertical-coverage", type=float, default=.25)
    parser.add_argument("--median-window", type=int, default=3)
    parser.add_argument("--ema-alpha", type=float, default=.50)
    parser.add_argument("--transmit-rate", type=float, default=20.0,
                        help="MAVLink RC1 transmission frequency (partner reference: 20 Hz)")
    parser.add_argument("--command-timeout", type=float, default=.25,
                        help="maximum age of a perception command before release")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hardware-enable", action="store_true")
    parser.add_argument("--confirm-secured", action="store_true")
    parser.add_argument("--enable-assisted-driving", action="store_true")
    parser.add_argument("--confirm-assisted-safety", action="store_true",
                        help="confirm stationary, takeover, loss-of-link, and track-loss tests")
    parser.add_argument("--gcs-sysid", type=int, default=255)
    parser.add_argument("--serial-device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--request-telemetry", action="store_true",
                        help="opt in to one-shot SET_MESSAGE_INTERVAL requests")
    parser.add_argument("--rc-telemetry-frequency", type=float, default=5.0)
    parser.add_argument("--servo-telemetry-frequency", type=float, default=5.0)
    parser.add_argument("--rc1-min", type=int, default=1000)
    parser.add_argument("--rc1-trim", type=int, default=1500)
    parser.add_argument("--rc1-max", type=int, default=2000)
    parser.add_argument("--rc1-reversed", action="store_true")
    parser.add_argument("--steering-calibration", choices=("final", "original", "partner"), default="final",
                        help="PWM profile; final is 1050/1500/1950")
    parser.add_argument("--camera-stale-timeout", type=float, default=.5)
    parser.add_argument("--v3-config", type=Path, help="frozen V3 configuration.json from calibration")
    return parser.parse_args()


def load_v3_parameters(path: Path | None) -> ConfidenceV3Parameters:
    if path is None:
        return ConfidenceV3Parameters(
            expected_widths={"near": 284.0, "middle": 244.0, "far": 164.0},
            displacement_sigma_px_per_second={"near": 45.0, "middle": 60.0, "far": 165.0},
            confidence_ema_alpha=.50,
        )
    with path.open() as stream:
        config = json.load(stream)
    values = config.get("confidence_v3_parameters", config)
    return ConfidenceV3Parameters(
        expected_widths=values.get("expected_widths"),
        displacement_sigma_px_per_second=values.get("displacement_sigma_per_second"),
        confidence_ema_alpha=float(config.get("selected_confidence_ema_alpha", values.get("confidence_ema_alpha", .50))),
    )


def wait_for_telemetry(connection: PixhawkConnection, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        connection.poll_available(max_messages=256, timeout=.1)
        if (connection.heartbeat_age() is not None and connection.heartbeat_age() <= 2.5 and
                connection.telemetry_age("RC_CHANNELS") is not None and connection.telemetry_age("RC_CHANNELS") <= .75 and
                connection.telemetry_age("SERVO_OUTPUT_RAW") is not None and connection.telemetry_age("SERVO_OUTPUT_RAW") <= .75):
            return True
    return False


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows and not fields:
        return
    fields = list(fields or [])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(json_safe(value), separators=(",", ":")) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def write_summary_plots(rows: list[dict[str, Any]], output: Path) -> None:
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    timestamps = [row["timestamp"] for row in rows]
    figure, axis = plt.subplots(figsize=(11, 5))
    for key, label in (("baseline_steering", "baseline"), ("confidence_steering", "confidence V3"), ("final_steering", "final")):
        values = [row[key] if row[key] is not None else np.nan for row in rows]
        axis.plot(timestamps, values, label=label)
    axis.set_title("Live steering commands")
    axis.set_xlabel("source/evaluation time (s)")
    axis.set_ylabel("normalized steering")
    axis.grid(True, alpha=.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(plots / "steering_commands.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(timestamps, [row["overall_confidence"] if row["overall_confidence"] is not None else np.nan for row in rows], label="overall confidence")
    axis.set_title("Overall confidence")
    axis.set_xlabel("source/evaluation time (s)")
    axis.set_ylabel("confidence")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(plots / "overall_confidence.png", dpi=150)
    plt.close(figure)


def draw_result(frame: np.ndarray, result: LiveSteeringResult, mode: str,
                camera_age: float | None, telemetry: dict[str, Any] | None,
                transmitted_pwm: int | None, requested_pwm: int | None = None) -> np.ndarray:
    image = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).copy()
    overlay = image.copy()
    overlay[result.raw_mask > 127] = (0, 150, 0)
    image = cv2.addWeighted(image, .60, overlay, .40, 0)
    points = []
    if result.pipeline_name in {"geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"} and result.geometry is not None:
        for row in result.geometry.get("rows", []):
            color = ((255, 180, 0) if str(row.get("measurement_type", "")).startswith("ESTIMATED") or row.get("measurement_type") == "estimated" else (0, 220, 0) if row.get("measurement_type") == "DIRECT" or row.get("measurement_type") == "direct" else (255, 0, 255) if row.get("measurement_type") == "TEMPORAL_SUPPORTED" else (0, 0, 255))
            if row.get("center") is not None:
                y = int(row["row"]); left = row.get("left"); right = row.get("right"); center = int(row["center"])
                if left is not None and right is not None:
                    cv2.line(image, (int(left), y), (int(right), y), color, 1)
                cv2.circle(image, (center, y), 3, color, -1)
                if row.get("valid"): points.append((center, y))
        curve = result.geometry.get("curve_points", [])
        if len(curve) > 1:
            cv2.polylines(image, [np.asarray(curve, dtype=np.int32)], False, (255, 0, 255), 2)
        for name, color in (("near", (255, 255, 0)), ("middle", (255, 128, 0)), ("far", (0, 128, 255))):
            target = result.geometry.get("lookahead", {}).get(name)
            if target:
                cv2.circle(image, (int(target["pixel_x"]), int(target["pixel_y"])), 6, color, 2)
        if len(points) > 1:
            cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (255, 0, 255), 1)
        if result.pipeline_name == "geometry_v2_4" and result.steering_components is not None:
            for item in result.steering_components.get("measurement_points", []):
                if item.get("source") == "TEMPORAL_SUPPORTED":
                    cv2.circle(image, (int(item["center"]), int(item["row"])), 4, (255, 0, 255), 2)
        if result.pipeline_name == "geometry_v2_3" and result.steering_components is not None:
            details = result.steering_components
            vehicle = details.get("vehicle_reference")
            target = details.get("weighted_target")
            if vehicle is not None:
                vehicle_point = (int(vehicle["x"]), int(vehicle["y"]))
                cv2.circle(image, vehicle_point, 5, (255, 255, 255), 2)
            if target is not None:
                target_point = (int(target["x"]), int(target["y"]))
                cv2.circle(image, target_point, 7, (0, 165, 255), 2)
                if vehicle is not None:
                    cv2.line(image, vehicle_point, target_point, (0, 165, 255), 2)
        if result.pipeline_name == "geometry_v2_4" and result.steering_components is not None:
            details = result.steering_components
            vehicle = details.get("vehicle_reference"); target = details.get("weighted_target")
            if vehicle and target:
                vp = (int(vehicle["x"]), int(vehicle["y"])); tp = (int(target["x"]), int(target["y"]))
                cv2.circle(image, vp, 5, (255, 255, 255), 2); cv2.circle(image, tp, 7, (0, 165, 255), 2); cv2.line(image, vp, tp, (0, 165, 255), 2)
                cv2.putText(image, f"weights={details.get('lookahead_weights')}", (5, 135), cv2.FONT_HERSHEY_SIMPLEX, .34, (0, 165, 255), 1, cv2.LINE_AA)
    else:
        for name, color in (("near", (0, 255, 0)), ("middle", (0, 255, 255)), ("far", (0, 0, 255))):
            data = result.track.get(name)
            confidence = result.confidence.get("confidence", {}).get(name, 0.0)
            if data is None:
                continue
            row, center = int(data["row"]), int(data["center"])
            cv2.line(image, (int(data["left"]), row), (int(data["right"]), row), color, 2)
            cv2.circle(image, (center, row), 5, color, -1)
            cv2.putText(image, f"{name[0].upper()} {confidence:.2f}", (center + 5, row - 5), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
            points.append((center, row))
        if len(points) > 1:
            cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (255, 0, 255), 2)
    calculated_pwm = None if result.final_steering is None else int(round(1500 + 450 * result.final_steering))
    lines = [
        f"MODE {mode} | pipeline={result.pipeline_name or mode}",
        f"raw={result.baseline_steering} conf={result.confidence_steering} filtered={result.filtered_steering}",
        f"rate={result.rate_limited_steering} final={result.final_steering} calc PWM={calculated_pwm} requested PWM={requested_pwm} actual TX={transmitted_pwm}",
        f"overall confidence={result.confidence.get('overall_confidence')} camera age={camera_age}",
        f"inference={result.inference_ms:.1f}ms detection={result.detection_ms:.1f}ms",
        f"processing FPS={telemetry.get('processing_fps') if telemetry else None}",
    ]
    if result.pipeline_name in {"geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"} and result.steering_components is not None:
        details = result.steering_components
        components = details.get("contributions", {})
        confidence_components = details.get("confidence_components", {})
        lines.extend([
            f"geometry valid={details.get('valid')} reason={details.get('invalid_reason')}",
            f"lat={details.get('lateral_error')} head={details.get('heading_error')} curve={details.get('curvature_error')}",
            f"contrib L/H/C={components.get('lateral')}/{components.get('heading')}/{components.get('curvature')} raw={details.get('steering_raw')}",
            f"points={confidence_components.get('valid_point_count')} coverage={confidence_components.get('vertical_coverage')} min={telemetry.get('geometry_min_vertical_coverage') if telemetry else None} residual={confidence_components.get('fit_residual')}",
            f"fit={details.get('fit_mode', details.get('fit_degree'))} direct/estimated={confidence_components.get('direct_point_count')}/{confidence_components.get('estimated_point_count')}",
        ])
        if result.pipeline_name == "geometry_v2_3":
            lines.extend([
                f"target={details.get('weighted_target')} vehicle={details.get('vehicle_reference')}",
                f"theta={details.get('theta_degrees')} deg target steering={details.get('steering_raw')}",
            ])
        if result.pipeline_name == "geometry_v2_4":
            lines.extend([f"target={details.get('weighted_target')} weights={details.get('lookahead_weights')}",
                          f"theta={details.get('theta_degrees')} deg temporal={details.get('temporal_recovery_count')}"])
    if telemetry:
        lines.append(f"TX={telemetry.get('last_transmitted_pwm', transmitted_pwm)} count={telemetry.get('transmitted_count')} Hz={telemetry.get('transmission_frequency_hz')}")
        lines.append(f"RC1={telemetry.get('rc1')} SERVO1={telemetry.get('servo1')} requested={requested_pwm}")
        lines.append(f"TX age={telemetry.get('last_transmit_age')} command age={telemetry.get('command_age')}")
        lines.append(f"HB={telemetry.get('heartbeat_age')} RC={telemetry.get('rc_age')} SERVO={telemetry.get('servo_age')} SWB={telemetry.get('swb')}")
        lines.append(f"RX Hz HB={telemetry.get('heartbeat_rate_hz'):.2f} RC={telemetry.get('rc_message_rate_hz'):.2f} SERVO={telemetry.get('servo_message_rate_hz'):.2f}")
        lines.append(f"RX max gap HB={telemetry.get('heartbeat_max_interval'):.3f} RC={telemetry.get('rc_max_interval'):.3f} SERVO={telemetry.get('servo_max_interval'):.3f}")
        lines.append(f"state={telemetry.get('supervisor_state')} authorized={telemetry.get('hardware_authorized')}")
        lines.append(f"perception={telemetry.get('perception_state')} invalid={telemetry.get('consecutive_invalid_frames')} valid={telemetry.get('consecutive_valid_frames')}")
        lines.append(f"block={telemetry.get('perception_blocking_reason') or telemetry.get('authorization_blocking_condition')}")
        lines.append(f"fault={telemetry.get('active_fault')} release={telemetry.get('last_release_reason')} reject={telemetry.get('last_rejection_reason')}")
        if telemetry.get("hardware_authorized") is False:
            lines.append("AI calculating; PHYSICAL STEERING DISABLED — press R to reauthorize")
    for index, line in enumerate(lines):
        cv2.putText(image, line, (5, 15 + index * 17), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def telemetry_snapshot(connection: PixhawkConnection, steering: PixhawkSteering | None = None,
                       supervisor: LiveSteeringSupervisor | None = None) -> dict[str, Any]:
    status = connection.status()
    rc = connection.rc_channel_values(connection.read_rc_channels())
    servo = connection.read_servo_output()
    snapshot = {
        "heartbeat_age": connection.heartbeat_age(),
        "rc_age": connection.telemetry_age("RC_CHANNELS"),
        "servo_age": connection.telemetry_age("SERVO_OUTPUT_RAW"),
        "rc1": rc[0], "rc3": rc[2], "rc6": rc[5],
        "servo1": getattr(servo, "servo1_raw", None), "servo3": getattr(servo, "servo3_raw", None),
        "mode": status.get("mode"), "armed": status.get("armed"),
        "swb": None if rc[5] is None else ("computer" if rc[5] >= 1800 else "manual"),
    }
    if steering is not None:
        snapshot.update(steering._diagnostics())
    telemetry_diagnostics = connection.telemetry_diagnostics()
    snapshot.update({
        "heartbeat_rate_hz": telemetry_diagnostics["message_rates_hz"].get("HEARTBEAT", 0.0),
        "rc_message_rate_hz": telemetry_diagnostics["message_rates_hz"].get("RC_CHANNELS", 0.0),
        "servo_message_rate_hz": telemetry_diagnostics["message_rates_hz"].get("SERVO_OUTPUT_RAW", 0.0),
        "heartbeat_message_count": telemetry_diagnostics["message_counts"].get("HEARTBEAT", 0),
        "rc_message_count": telemetry_diagnostics["message_counts"].get("RC_CHANNELS", 0),
        "servo_message_count": telemetry_diagnostics["message_counts"].get("SERVO_OUTPUT_RAW", 0),
        "heartbeat_max_interval": telemetry_diagnostics["message_max_intervals"].get("HEARTBEAT", 0.0),
        "rc_max_interval": telemetry_diagnostics["message_max_intervals"].get("RC_CHANNELS", 0.0),
        "servo_max_interval": telemetry_diagnostics["message_max_intervals"].get("SERVO_OUTPUT_RAW", 0.0),
        "sequence_gaps": telemetry_diagnostics["sequence_gaps"],
        "receive_loop_calls": telemetry_diagnostics["receive_loop_calls"],
        "receive_loop_max_interval": telemetry_diagnostics["receive_loop_max_interval"],
        "receive_loop_max_duration": telemetry_diagnostics["receive_loop_max_duration"],
        "receive_errors": telemetry_diagnostics["receive_errors"],
    })
    if supervisor is not None:
        snapshot.update(supervisor.diagnostics())
    return snapshot


def main() -> None:
    args = parse_args()
    if args.mode == "assisted" and not args.enable_assisted_driving:
        raise SystemExit("Assisted driving is disabled by default; add --enable-assisted-driving after completing bench validation.")
    if args.mode == "assisted" and not args.confirm_assisted_safety:
        raise SystemExit("Assisted driving also requires --confirm-assisted-safety after validating takeover and loss behavior.")
    if args.mode in {"bench", "assisted"} and not args.hardware_enable:
        raise SystemExit(f"{args.mode} mode requires explicit --hardware-enable; visualization is the safe dry-run mode.")
    if args.hardware_enable and not args.confirm_secured:
        raise SystemExit("Hardware mode requires --confirm-secured with the vehicle secured and drive motor disconnected.")
    if args.mode == "visualization" and args.hardware_enable:
        raise SystemExit("Visualization mode cannot transmit hardware commands; use --mode bench explicitly.")
    if args.video is None and args.camera is None:
        args.camera = "0"
    source: int | str | Path
    if args.video is not None:
        source = args.video
    else:
        try:
            source = int(args.camera)
        except (TypeError, ValueError):
            source = args.camera
    device = resolve_device(args.device)
    model = load_model(args.model, device)
    warm_up(model, device)
    v3_parameters = load_v3_parameters(args.v3_config)
    pipeline = LiveSteeringPipeline(model, device, fps=args.fps, pipeline=args.pipeline,
                                    threshold=args.threshold, max_steering=args.max_steering,
                                    steering_rate=args.steering_rate, kp=args.kp,
                                    v3_parameters=v3_parameters,
                                    geometry_gains=(args.geometry_k_lateral, args.geometry_k_heading, args.geometry_k_curvature),
                                    geometry_v22_gains=(args.geometry_v22_k_lateral, args.geometry_v22_k_heading, args.geometry_v22_k_curvature),
                                    geometry_v22_minimum_separation=args.geometry_v22_min_lookahead_separation,
                                    geometry_v23_k_theta=args.geometry_v23_k_theta,
                                    geometry_v23_theta_max_degrees=args.geometry_v23_theta_max_degrees,
                                    geometry_v24_k_theta=args.geometry_v24_k_theta,
                                    geometry_v24_theta_max_degrees=args.geometry_v24_theta_max_degrees,
                                    geometry_v24_min_vertical_coverage=args.geometry_min_vertical_coverage,
                                    geometry_v24_width_calibration=str(args.geometry_v24_width_calibration) if args.pipeline == "geometry_v2_4" else None,
                                    geometry_min_confidence=args.geometry_min_confidence,
                                    geometry_parameters=None if args.pipeline != "geometry_v2_1" else GeometryParameters(min_vertical_coverage=args.geometry_min_vertical_coverage, allow_estimated_boundaries=True),
                                    median_window=args.median_window, ema_alpha=args.ema_alpha)
    camera = LiveCamera(source, args.width, args.height, args.fps, latest_only=True)
    camera.start()

    connection = None
    steering = None
    supervisor = None
    hardware_ready = False
    if args.hardware_enable:
        connection = PixhawkConnection(args.serial_device, args.baud, gcs_system_id=args.gcs_sysid)
        if args.steering_calibration in {"final", "partner"}:
            mapper = SteeringPWMMapper.from_profile(
                args.steering_calibration, reversed=args.rc1_reversed,
                max_normalized_magnitude=1.0)
        else:
            mapper = SteeringPWMMapper(
                args.rc1_min, args.rc1_trim, args.rc1_max,
                reversed=args.rc1_reversed, max_normalized_magnitude=1.0)
        steering = PixhawkSteering(
            connection, channel=1,
            mapper=mapper,
            # The perception pipeline already applies the required 1.5
            # normalized-units/s limiter.  Do not apply a second slew limiter
            # at the MAVLink boundary.
            rate_limiter=SteeringRateLimiter(None),
            stale_timeout=.5, dry_run=False, hardware_enabled=True,
            authorized_gcs_sysid=args.gcs_sysid,
            command_duration=.5,
            heartbeat_stale_timeout=2.5,
            rc_telemetry_stale_timeout=.75,
        )
        connection.connect()
        if args.request_telemetry:
            request_results = connection.request_telemetry_streams(
                heartbeat_hz=1.0,
                rc_channels_hz=args.rc_telemetry_frequency,
                servo_output_raw_hz=args.servo_telemetry_frequency,
            )
            print("MAVLink message interval requests:", json.dumps(request_results, default=str))
        else:
            print("Passive telemetry mode: no MAVLink message interval requests sent.")
        telemetry_ready = wait_for_telemetry(connection)
        supervisor = LiveSteeringSupervisor(connection, steering, args.transmit_rate, args.command_timeout,
                                            # Perception loss is a recoverable,
                                            # operator-gated block. Critical
                                            # hardware faults remain latched by
                                            # PixhawkSteering.watchdog().
                                            latch_perception_fault=False,
                                            require_authorization_transition=args.pipeline == "geometry_v2_4",
                                            minimum_valid_perception_frames=3)
        supervisor.start()
        if telemetry_ready:
            if args.pipeline == "geometry_v2_4":
                print("Hardware telemetry ready; waiting for a deliberate RC6 low-to-high authorization transition.")
            else:
                try:
                    steering.enable(operator_confirmed=True)
                    hardware_ready = True
                    print("Hardware telemetry ready; AI steering enabled only for current valid perception results.")
                except (PermissionError, RuntimeError) as exc:
                    print(f"Hardware remains idle: {exc}")
        else:
            print("Hardware remains idle: startup telemetry was not fresh.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output_dir / timestamp
    if args.export or args.save_video:
        output.mkdir(parents=True, exist_ok=True)
    frame_rows: list[dict[str, Any]] = []
    hardware_rows: list[dict[str, Any]] = []
    safety_events: list[dict[str, Any]] = []
    transmission_events: list[dict[str, Any]] = []
    writer = None
    last_sequence = -1
    processed = 0
    camera_fault_reported = False
    window = "Autonomous RC Car Live Steering"
    if not args.no_display:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while args.max_frames is None or processed < args.max_frames:
            packet: CameraFrame | None
            if camera.is_file:
                packet = camera.read_next()
            else:
                packet = camera.latest(last_sequence)
                if packet is None:
                    if camera.error or camera.is_stale(args.camera_stale_timeout):
                        if supervisor is not None:
                            supervisor.invalidate("camera_disconnected_or_stale")
                        if not camera_fault_reported:
                            safety_events.append({"timestamp": time.time(), "event": "camera_fault", "reason": camera.error or "camera_frame_stale"})
                            camera_fault_reported = True
                    time.sleep(.005)
                    continue
            if packet is None:
                break
            last_sequence = packet.sequence
            timestamp_value = packet.sequence / (camera.source_fps or args.fps) if camera.is_file else packet.capture_time
            result = pipeline.process(packet.frame, timestamp_value)
            command_submitted = False
            if supervisor is not None:
                if result.final_steering is None:
                    supervisor.invalidate(result.invalid_reason or "invalid_perception")
                else:
                    # Perception remains live after a release.  publish() only
                    # stores the fresh command; authorization is a separate
                    # operator-controlled state transition.
                    command_submitted = supervisor.publish(result.final_steering, time.monotonic())
            telemetry = telemetry_snapshot(connection, steering, supervisor) if connection is not None else None
            if telemetry is not None and args.pipeline == "geometry_v2_4":
                telemetry["geometry_min_vertical_coverage"] = pipeline.geometry_controller.min_vertical_coverage
            if telemetry is not None:
                hardware_ready = bool(telemetry.get("hardware_authorized", False))
            requested_pwm = None if result.final_steering is None or steering is None else steering.mapper.to_pwm(result.final_steering)
            transmitted = None if telemetry is None else telemetry.get("last_transmitted_pwm")
            current_transmission_count = None if telemetry is None else telemetry.get("transmitted_count")
            previous_transmission_count = frame_rows[-1].get("transmission_count") if frame_rows else None
            transmission_this_frame = bool(
                current_transmission_count is not None and
                (previous_transmission_count is None or current_transmission_count > previous_transmission_count)
            )
            frame_rows.append({
                "frame_number": packet.sequence, "timestamp": timestamp_value,
                "source_timestamp": packet.source_time, "camera_age": camera.frame_age(),
                "pipeline": args.pipeline, "mode": args.mode,
                "baseline_steering": result.baseline_steering,
                "confidence_steering": result.confidence_steering,
                "filtered_steering": result.filtered_steering,
                "rate_limited_steering": result.rate_limited_steering,
                "final_steering": result.final_steering,
                "calculated_steering_pwm": None if result.final_steering is None else int(round(1500 + 450 * result.final_steering)),
                "overall_confidence": result.confidence.get("overall_confidence"),
                "row_confidence": result.confidence.get("confidence"),
                "confidence_state": {row: result.confidence.get("confidence_diagnostics", {}).get(row, {}).get("state") for row in ("near", "middle", "far")},
                "invalid_reason": result.invalid_reason,
                "inference_ms": result.inference_ms, "detection_ms": result.detection_ms,
                "confidence_ms": result.confidence_ms, "filter_ms": result.filter_ms,
                "rate_limit_ms": result.rate_limit_ms,
                "geometry_valid": None if result.steering_components is None else result.steering_components.get("valid"),
                "geometry_invalid_reason": None if result.steering_components is None else result.steering_components.get("invalid_reason"),
                "geometry_confidence_components": None if result.steering_components is None else result.steering_components.get("confidence_components"),
                "geometry_vertical_coverage": None if result.steering_components is None else result.steering_components.get("confidence_components", {}).get("vertical_coverage"),
                "geometry_min_vertical_coverage": None if result.steering_components is None else pipeline.geometry_controller.min_vertical_coverage,
                "geometry_valid_point_count": None if result.steering_components is None else result.steering_components.get("confidence_components", {}).get("valid_point_count"),
                "geometry_temporal_point_count": None if result.steering_components is None else result.steering_components.get("confidence_components", {}).get("temporal_point_count"),
                "geometry_steering_components": None if result.steering_components is None else result.steering_components.get("contributions"),
                "geometry_lookahead": None if result.steering_components is None else result.steering_components.get("lookahead"),
                "geometry_weighted_target": None if result.steering_components is None else result.steering_components.get("weighted_target"),
                "geometry_lookahead_weights": None if result.steering_components is None else result.steering_components.get("lookahead_weights"),
                "geometry_temporal_recovery_count": None if result.steering_components is None else result.steering_components.get("temporal_recovery_count"),
                "geometry_rows": None if result.geometry is None else result.geometry.get("rows"),
                "geometry_curve_points": None if result.geometry is None else result.geometry.get("curve_points"),
                "requested_rc1_pwm": requested_pwm,
                "transmitted_rc1_pwm": transmitted if transmission_this_frame else None,
                "last_transmitted_rc1_pwm": transmitted,
                "command_submitted": command_submitted,
                "transmission_success": transmission_this_frame and telemetry is not None and telemetry.get("last_rejection_reason") in (None, "sent"),
                "transmission_failure_reason": None if telemetry is None else telemetry.get("last_rejection_reason"),
                "command_accepted": telemetry is not None and telemetry.get("supervisor_state") == "ACTIVE",
                "command_rejection_reason": None if telemetry is None else telemetry.get("last_rejection_reason") or (None if supervisor is None or supervisor.last_result is None else supervisor.last_result.get("reason")),
                "transmission_count": None if telemetry is None else telemetry.get("transmitted_count"),
                "transmission_frequency_hz": None if telemetry is None else telemetry.get("transmission_frequency_hz"),
                "command_age": None if telemetry is None else telemetry.get("command_age"),
                "supervisor_state": None if telemetry is None else telemetry.get("supervisor_state"),
                "hardware_authorized": None if telemetry is None else telemetry.get("hardware_authorized"),
                "hardware_ready": hardware_ready,
                "authorization_state": None if telemetry is None else telemetry.get("authorization_state"),
                "authorization_blocking_condition": None if telemetry is None else telemetry.get("authorization_blocking_condition"),
                "perception_state": None if telemetry is None else telemetry.get("perception_state"),
                "consecutive_invalid_frames": None if telemetry is None else telemetry.get("consecutive_invalid_frames"),
                "consecutive_valid_frames": None if telemetry is None else telemetry.get("consecutive_valid_frames"),
                "perception_blocking_reason": None if telemetry is None else telemetry.get("perception_blocking_reason"),
                "rc6_telemetry_age": None if telemetry is None else telemetry.get("rc_telemetry_age"),
                "last_rc6_authorization_snapshot": None if telemetry is None else telemetry.get("last_override_snapshot"),
                "active_fault": None if telemetry is None else telemetry.get("active_fault"),
                "reported_rc1_pwm": None if telemetry is None else telemetry["rc1"],
                "servo1_pwm": None if telemetry is None else telemetry["servo1"],
                "servo3_pwm": None if telemetry is None else telemetry["servo3"],
            })
            if telemetry is not None:
                hardware_rows.append({"frame_number": packet.sequence, **telemetry})
            processed += 1
            if not args.no_display:
                display = draw_result(packet.frame, result, args.pipeline, camera.frame_age(), telemetry, transmitted, requested_pwm)
            elif args.save_video:
                display = draw_result(packet.frame, result, args.pipeline, camera.frame_age(), telemetry, transmitted, requested_pwm)
            else:
                display = None
            if args.save_video and display is not None:
                if writer is None:
                    writer = cv2.VideoWriter(str(output / "annotated_live.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (display.shape[1], display.shape[0]))
                writer.write(display)
            if not args.no_display:
                cv2.imshow(window, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r") and supervisor is not None:
                    try:
                        supervisor.reauthorize(operator_confirmed=True)
                        hardware_ready = True
                        print("Operator reauthorization accepted; steering will resume only with fresh perception and telemetry.")
                    except (PermissionError, RuntimeError) as exc:
                        print(f"Reauthorization rejected: {exc}")
    except KeyboardInterrupt:
        safety_events.append({"timestamp": time.time(), "event": "keyboard_interrupt", "reason": "operator_shutdown"})
    finally:
        if supervisor is not None:
            safety_events.extend(supervisor.events)
            supervisor.stop()
        camera.close()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    if args.export:
        write_csv(output / "frame_results.csv", frame_rows)
        write_csv(output / "hardware_telemetry.csv", hardware_rows,
                  ["frame_number", "heartbeat_age", "rc_age", "servo_age", "rc1", "rc3", "rc6", "servo1", "servo3", "mode", "armed", "swb"])
        write_csv(output / "safety_events.csv", safety_events, ["timestamp", "event", "reason"])
        if steering is not None:
            transmission_events.extend(steering.transmission_events)
        write_csv(output / "transmission_events.csv", transmission_events,
                  ["timestamp", "kind", "requested_pwm", "transmitted_pwm", "authorized", "outcome", "error"])
        if connection is not None:
            write_csv(output / "telemetry_events.csv", connection.telemetry_events,
                      ["timestamp", "monotonic", "message_type", "source_system", "source_component", "sequence", "interval", "sequence_gap"])
        summary = {"processed_frames": processed, "mode": args.mode, "pipeline": args.pipeline,
                   "hardware_enabled": args.hardware_enable, "hardware_ready": hardware_ready,
                   "valid_steering_frames": sum(row["final_steering"] is not None for row in frame_rows),
                   "commands_calculated": sum(row["final_steering"] is not None for row in frame_rows),
                   "commands_submitted": sum(row.get("command_submitted", False) for row in frame_rows),
                   "commands_accepted": sum(row.get("command_accepted", False) for row in frame_rows),
                   "transmission_attempts": sum(event.get("kind") == "steering" for event in transmission_events),
                   "successful_transmissions": sum(event.get("kind") == "steering" and event.get("outcome") == "sent" for event in transmission_events),
                   "transmitted_steering_count": steering.transmitted_count if steering is not None else 0,
                   "commands_transmitted": steering.transmitted_count if steering is not None else 0,
                   "frames_displaying_new_transmission": sum(row.get("transmitted_rc1_pwm") is not None for row in frame_rows),
                   "commands_rejected": sum(row["command_rejection_reason"] not in (None, "sent") for row in frame_rows),
                   "commands_released": sum(event.get("kind") == "release" for event in transmission_events),
                   "camera_error": camera.error, "camera_frozen": camera.frozen}
        summary["message_interval_requests"] = connection.message_interval_requests if connection is not None else []
        with (output / "summary.json").open("w") as stream:
            json.dump(json_safe(summary), stream, indent=2)
        with (output / "configuration.json").open("w") as stream:
            json.dump(json_safe(vars(args)), stream, indent=2, default=str)
        write_summary_plots(frame_rows, output)
        print(f"Live results: {output}")
    print(f"Processed {processed} frames in {args.mode} mode")


if __name__ == "__main__":
    main()
