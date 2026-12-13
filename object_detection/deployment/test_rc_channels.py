from pymavlink import mavutil

master = mavutil.mavlink_connection(
    "/dev/ttyACM0",
    baud=115200,
    source_system=255
)

print("Connecting to Pixhawk...")

if master.wait_heartbeat(timeout=10) is None:
    raise RuntimeError("No heartbeat received")

print("Connected!")
print("Move the switches and joysticks.\n")

master.mav.request_data_stream_send(
    master.target_system,
    1,
    mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS,
    5,
    1
)

try:
    while True:
        msg = master.recv_match(
            type="RC_CHANNELS",
            blocking=True,
            timeout=3
        )

        if msg:
            print(
                f"Steering: {msg.chan1_raw} | "
                f"Throttle: {msg.chan3_raw} | "
                f"SwA: {msg.chan5_raw} | "
                f"SwB: {msg.chan6_raw}"
            )

except KeyboardInterrupt:
    print("\nTest complete.")

finally:
    master.close()