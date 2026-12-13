from pymavlink import mavutil

master = mavutil.mavlink_connection(
    "/dev/ttyACM0",
    baud=115200
)

print("Connecting to Pixhawk...")
master.wait_heartbeat(timeout=10)

params = [
    "RCMAP_ROLL",
    "RCMAP_THROTTLE",
    "SERVO1_FUNCTION",
    "SERVO1_MIN",
    "SERVO1_TRIM",
    "SERVO1_MAX",
    "SERVO1_REVERSED",
    "SERVO3_FUNCTION",
    "SERVO3_MIN",
    "SERVO3_TRIM",
    "SERVO3_MAX",
    "SERVO3_REVERSED",
    "RC5_OPTION",
    "MODE_CH",
    "RC_OVERRIDE_TIME",
    "MAV_GCS_SYSID",
    "MAV_OPTIONS",
    "FS_GCS_ENABLE"
]

for param in params:
    master.mav.param_request_read_send(
        master.target_system,
        1,
        param.encode(),
        -1
    )

    while True:
        msg = master.recv_match(
            type="PARAM_VALUE",
            blocking=True,
            timeout=3
        )

        if msg is None:
            print(f"{param}: No response")
            break

        if msg.param_id.rstrip("\x00") == param:
            print(f"{param}: {msg.param_value}")
            break

master.close()
