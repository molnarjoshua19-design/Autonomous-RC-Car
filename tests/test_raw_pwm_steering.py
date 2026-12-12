"""Stationary raw RC1 PWM diagnostic.

This utility intentionally does not import the lane model, camera, normalized
steering controller, filters, or rate limiter.  It sends one fixed RC1 PWM
value at 20 Hz for two seconds, with RC2..RC8 set to MAVLink's ignore value.
It is safe-by-default and requires both command-line and interactive consent.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from hardware.pixhawk_connection import PixhawkConnection

MIN_PWM, MAX_PWM = 1000, 2000
SEND_HZ = 20.0
TEST_DURATION = 2.0
IGNORE = 65535


def rc1_values(pwm: int) -> tuple[int, ...]:
    """Return the exact CH1..CH8 payload for a steering-only override."""
    if not MIN_PWM <= int(pwm) <= MAX_PWM:
        raise ValueError(f"PWM must be in {MIN_PWM}..{MAX_PWM}")
    return (int(pwm), IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE)


def release_values() -> tuple[int, ...]:
    """Return the exact CH1..CH8 payload that releases only RC1."""
    return (0, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE)


def send_rc1(master: Any, pwm: int) -> None:
    """Send one fixed RC1 override using the installed pymavlink API."""
    values = rc1_values(pwm)
    master.mav.rc_channels_override_send(
        master.target_system,
        getattr(master, "target_component", 1) or 1,
        *values,
    )


def release_rc1(master: Any) -> None:
    values = release_values()
    master.mav.rc_channels_override_send(
        master.target_system,
        getattr(master, "target_component", 1) or 1,
        *values,
    )


def transmit_fixed_pwm(
    send: Callable[[int], None], pwm: int, duration: float = TEST_DURATION,
    frequency_hz: float = SEND_HZ, *, clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Transmit a fixed value without normalization or rate limiting.

    The injected clock/sleep make the 20 Hz / two-second contract testable
    without opening a serial device or waiting in unit tests.
    """
    rc1_values(pwm)
    if duration <= 0 or frequency_hz <= 0:
        raise ValueError("duration and frequency must be positive")
    period = 1.0 / frequency_hz
    started = clock()
    deadline = started + duration
    next_send = started
    count = 0
    errors: list[str] = []
    while clock() < deadline:
        now = clock()
        if now < next_send:
            sleep(next_send - now)
            continue
        try:
            send(int(pwm))
            count += 1
        except Exception as exc:  # report the failure; caller handles release
            errors.append(str(exc))
            break
        next_send += period
    elapsed = max(0.0, min(duration, clock() - started))
    return {"count": count, "elapsed": elapsed, "frequency_hz": count / elapsed if elapsed else 0.0, "errors": errors}


def parse_pwm(value: str) -> int:
    try:
        pwm = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("PWM must be an integer") from exc
    if not MIN_PWM <= pwm <= MAX_PWM:
        raise argparse.ArgumentTypeError(f"PWM must be in {MIN_PWM}..{MAX_PWM}")
    return pwm


def telemetry(connection: PixhawkConnection) -> dict[str, Any]:
    status = connection.status()
    rc = PixhawkConnection.rc_channel_values(connection.read_rc_channels())
    servo = connection.read_servo_output()
    master = connection.master
    return {
        "target_system": getattr(master, "target_system", None),
        "target_component": getattr(master, "target_component", None),
        "source_system": getattr(master, "source_system", 255),
        "reported_rc1_pwm": rc[0], "reported_rc6_pwm": rc[5],
        "reported_servo1_pwm": getattr(servo, "servo1_raw", None),
        "armed": status.get("armed"), "mode": status.get("mode"),
        "heartbeat_age": connection.heartbeat_age(),
        "rc_telemetry_age": connection.telemetry_age("RC_CHANNELS"),
        "servo_telemetry_age": connection.telemetry_age("SERVO_OUTPUT_RAW"),
        "authorized": rc[5] is not None and rc[5] >= 1800,
    }


def safe_to_transmit(connection: PixhawkConnection, args: argparse.Namespace) -> tuple[bool, str]:
    status = connection.status()
    if status.get("armed"):
        return False, "vehicle_armed"
    if status.get("mode") not in (None, "MANUAL"):
        return False, f"mode_not_manual:{status.get('mode')}"
    if connection.heartbeat_age() is None or connection.heartbeat_age() > args.heartbeat_timeout:
        return False, "heartbeat_stale"
    if connection.telemetry_age("RC_CHANNELS") is None or connection.telemetry_age("RC_CHANNELS") > args.rc_timeout:
        return False, "rc_telemetry_stale"
    if connection.telemetry_age("SERVO_OUTPUT_RAW") is None or connection.telemetry_age("SERVO_OUTPUT_RAW") > args.servo_timeout:
        return False, "servo_telemetry_stale"
    rc = PixhawkConnection.rc_channel_values(connection.read_rc_channels())
    if rc[5] is None or rc[5] < args.override_threshold:
        return False, "computer-steering-authorization-disabled"
    return True, "authorized"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pwm", type=parse_pwm, help=f"one fixed PWM in {MIN_PWM}..{MAX_PWM}")
    group.add_argument("--interactive", action="store_true",
                       help="keep the connection open for explicitly authorized PWM entries")
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--gcs-sysid", type=int, default=255)
    parser.add_argument("--override-threshold", type=int, default=1800)
    parser.add_argument("--heartbeat-timeout", type=float, default=2.5)
    parser.add_argument("--rc-timeout", type=float, default=.75)
    parser.add_argument("--servo-timeout", type=float, default=.75)
    parser.add_argument("--output-dir", type=Path, default=Path("results/steering/raw_pwm"))
    parser.add_argument("--hardware-enable", action="store_true")
    parser.add_argument("--confirm-secured", action="store_true")
    args = parser.parse_args()
    if not args.hardware_enable or not args.confirm_secured:
        raise SystemExit("Require --hardware-enable --confirm-secured with motor disconnected and vehicle secured")

    output = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    rejection_reasons: list[str] = []
    connection = PixhawkConnection(args.device, args.baud, gcs_system_id=args.gcs_sysid)
    fault: str | None = None
    release_reason = "not_started"
    sent_count = 0
    transmitted: list[int] = []
    start = time.monotonic()

    def record(event: str, requested: int | None, actual: int | None,
               error: str | None = None, *, count: int | None = None,
               safety_fault: str | None = None) -> None:
        snapshot = telemetry(connection)
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": event,
            "requested_pwm": requested, "transmitted_pwm": actual,
            "transmission_count": sent_count if count is None else count,
            "authorization_state": snapshot["authorized"],
            "safety_fault": fault if safety_fault is None else safety_fault,
            "transmission_error": error,
            **snapshot,
        }
        rows.append(row)
        print(
            f"event={event} requested={requested} transmitted={actual} count={sent_count if count is None else count} "
            f"target={snapshot['target_system']}/{snapshot['target_component']} "
            f"source={snapshot['source_system']} RC1={snapshot['reported_rc1_pwm']} "
            f"SERVO1={snapshot['reported_servo1_pwm']} RC6={snapshot['reported_rc6_pwm']} "
            f"armed={snapshot['armed']} hb_age={snapshot['heartbeat_age']} "
            f"authorized={snapshot['authorized']} fault={fault if safety_fault is None else safety_fault} error={error}", flush=True)

    def run_test(pwm: int) -> tuple[int, list[int], list[str], str | None, str]:
        """Run exactly one explicitly authorized two-second fixed-PWM test."""
        nonlocal fault
        count = 0
        values: list[int] = []
        errors: list[str] = []
        test_fault: str | None = None
        test_start = time.monotonic()
        next_send = test_start
        deadline = test_start + TEST_DURATION
        try:
            while time.monotonic() < deadline:
                connection.poll_available(max_messages=256, timeout=0.0)
                authorized, reason = safe_to_transmit(connection, args)
                if not authorized:
                    test_fault = reason
                    errors.append(reason)
                    record("fault", pwm, None, reason, count=count, safety_fault=test_fault)
                    break
                now = time.monotonic()
                if now < next_send:
                    time.sleep(next_send - now)
                    continue
                try:
                    send_rc1(connection.master, pwm)
                    count += 1
                    values.append(pwm)
                    record("transmit", pwm, pwm, count=count, safety_fault=test_fault)
                except Exception as exc:
                    test_fault = "transmission_exception"
                    errors.append(str(exc))
                    record("transmission_exception", pwm, None, str(exc), count=count, safety_fault=test_fault)
                    break
                next_send += 1.0 / SEND_HZ
        finally:
            try:
                release_rc1(connection.master)
                record("release", None, 0, count=count, safety_fault=test_fault)
            except Exception as exc:
                errors.append(f"release:{exc}")
                record("release_exception", None, None, str(exc), count=count, safety_fault=test_fault)
        fault = test_fault
        return count, values, errors, test_fault, "completed" if test_fault is None else test_fault

    try:
        connection.connect()
        connection.request_telemetry_streams()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            connection.poll_available(max_messages=256, timeout=.1)
            if safe_to_transmit(connection, args)[0]:
                break
        authorized, reason = safe_to_transmit(connection, args)
        if not authorized:
            fault = reason
            rejection_reasons.append(reason)
            record("rejected", args.pwm, None, reason)
            release_reason = "rejected"
        else:
            pending = [args.pwm] if args.pwm is not None else None
            while True:
                pwm = pending.pop(0) if pending else None
                if pwm is None:
                    entered = input(f"Steering PWM [{MIN_PWM}-{MAX_PWM}] (blank/q to exit): ").strip().lower()
                    if entered in ("", "q", "quit"):
                        break
                    try:
                        pwm = parse_pwm(entered)
                    except argparse.ArgumentTypeError as exc:
                        print(f"Rejected: {exc}", flush=True)
                        rejection_reasons.append(str(exc))
                        continue
                    if input(f"Authorize fixed RC1={pwm} for 2 seconds? [y/N]: ").strip().lower() not in ("y", "yes"):
                        rejection_reasons.append("operator_did_not_authorize")
                        print("Not transmitted.", flush=True)
                        continue
                elif input(f"Press Enter to authorize fixed RC1={pwm} for 2 seconds (motor disconnected)...").strip() != "":
                    rejection_reasons.append("operator_did_not_authorize")
                    print("Not transmitted.", flush=True)
                    break
                count, values, errors, test_fault, release_reason = run_test(pwm)
                sent_count += count
                transmitted.extend(values)
                rejection_reasons.extend(errors)
                if test_fault is not None:
                    break
                if not args.interactive:
                    break
    except KeyboardInterrupt:
        fault = "keyboard_interrupt"
        rejection_reasons.append(fault)
        release_reason = fault
        record("keyboard_interrupt", args.pwm, None)
    except Exception as exc:
        fault = "connection_exception"
        rejection_reasons.append(str(exc))
        release_reason = fault
        print(f"connection exception: {exc}", flush=True)
    finally:
        # run_test releases after every completed test.  This final release is
        # only a shutdown safeguard for connection failures or interrupts.
        if connection.master is not None:
            try:
                release_rc1(connection.master)
            except Exception as exc:
                rejection_reasons.append(f"release:{exc}")
                print(f"release exception: {exc}", flush=True)
        connection.close()

    elapsed = max(0.0, time.monotonic() - start)
    servo_values = [row["reported_servo1_pwm"] for row in rows if row["reported_servo1_pwm"] is not None]
    summary = {
        "requested_pwm": args.pwm, "total_transmission_count": sent_count,
        "transmitted_pwm_min": min(transmitted) if transmitted else None,
        "transmitted_pwm_max": max(transmitted) if transmitted else None,
        "reported_servo1_pwm_min": min(servo_values) if servo_values else None,
        "reported_servo1_pwm_max": max(servo_values) if servo_values else None,
        "actual_transmission_frequency_hz": sent_count / TEST_DURATION,
        "elapsed_wall_time": elapsed, "release_reason": release_reason,
        "rejection_reasons": rejection_reasons,
        "approximately_40_opportunities": 38 <= sent_count <= 42,
    }
    with (output / "raw_pwm_measurements.csv").open("w", newline="") as stream:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    with (output / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    with (output / "configuration.json").open("w") as stream:
        json.dump({"pwm": args.pwm, "device": args.device, "baud": args.baud,
                   "gcs_sysid": args.gcs_sysid, "frequency_hz": SEND_HZ,
                   "duration_s": TEST_DURATION}, stream, indent=2)
    print(f"Summary: {json.dumps(summary, sort_keys=True)}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
