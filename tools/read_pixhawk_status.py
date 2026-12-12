"""Read-only Pixhawk telemetry audit; never requests parameters or sends RC overrides."""

from __future__ import annotations

import argparse
import json
import time

from hardware.pixhawk_connection import PixhawkConnection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--gcs-sysid", type=int, default=255)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    connection = PixhawkConnection(args.device, args.baud, gcs_system_id=args.gcs_sysid)
    try:
        status = connection.connect()
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            connection.poll_available(max_messages=256, timeout=.1)
        rc = connection.rc_channel_values(connection.read_rc_channels())
        servo = connection.read_servo_output()
        print(json.dumps({"status": status, "heartbeat_age": connection.heartbeat_age(),
                          "rc_telemetry_age": connection.telemetry_age("RC_CHANNELS"),
                          "servo_telemetry_age": connection.telemetry_age("SERVO_OUTPUT_RAW"),
                          "rc1_steering": rc[0], "rc3_throttle": rc[2], "rc5_arm_switch": rc[4],
                          "rc6_override_authorization": rc[5],
                          "servo1_steering": getattr(servo, "servo1_raw", None),
                          "servo3_esc": getattr(servo, "servo3_raw", None),
                          "telemetry": connection.telemetry_diagnostics()}, indent=2, default=str))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
