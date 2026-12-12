"""Read-only Pixhawk connection and optional telemetry monitor."""
from __future__ import annotations

import argparse
import json
import time

from hardware.pixhawk_connection import PARAMETERS, PixhawkConnection


def _channels(message, prefix: str, count: int = 8) -> list[int | None]:
    if prefix == "chan":
        return PixhawkConnection.rc_channel_values(message, count)
    suffix = "_raw" if prefix == "servo" else ""
    return [getattr(message, f"{prefix}{i}{suffix}", None) if message else None for i in range(1, count + 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--timeout", type=float, default=5.)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--duration", type=float, default=0., help="monitor duration; zero means until Ctrl+C")
    parser.add_argument("--read-params", action="store_true")
    args = parser.parse_args()
    connection = PixhawkConnection(args.device, args.baud, args.timeout)
    try:
        print(json.dumps(connection.connect(), indent=2, default=str))
        if args.read_params:
            print("Parameters:")
            print(json.dumps(connection.read_parameters(PARAMETERS), indent=2, default=str))
        if not args.monitor:
            return
        print("Telemetry requests:", json.dumps(connection.request_telemetry_streams(), default=str))
        started = time.monotonic()
        while not args.duration or time.monotonic() - started < args.duration:
            connection.poll(.2)
            rc = connection.last_messages.get("RC_CHANNELS")
            servo = connection.last_messages.get("SERVO_OUTPUT_RAW")
            age = connection.heartbeat_age()
            warnings = []
            if age is None or age > 3.: warnings.append("heartbeat missing/stale")
            for name in ("RC_CHANNELS", "SERVO_OUTPUT_RAW"):
                stamp = connection.last_message_time.get(name)
                if stamp is None or time.monotonic() - stamp > 1.:
                    warnings.append(f"{name} missing/stale")
            print(json.dumps({"heartbeat_age_s": age, "system_id": connection.source_system_id,
                              "component_id": connection.source_component_id,
                              "mode": connection.status()["mode"], "armed": connection.status()["armed"],
                              "rc_1_8": _channels(rc, "chan"), "servo_1_8": _channels(servo, "servo"),
                              "rates_hz": {n: connection.message_rate(n) for n in ("HEARTBEAT", "RC_CHANNELS", "SERVO_OUTPUT_RAW")},
                              "warnings": warnings}, default=str), flush=True)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    except Exception as exc:
        print(f"Pixhawk connection failed: {exc}")
        raise SystemExit(1)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
