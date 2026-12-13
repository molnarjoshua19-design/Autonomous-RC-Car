import time
from pymavlink import mavutil

master = mavutil.mavlink_connection(
    "/dev/ttyACM0",
    baud=115200,
    source_system=255
)

print("Connecting to Pixhawk...")

heartbeat = master.wait_heartbeat(timeout=10)

if heartbeat is None:
    raise RuntimeError("No heartbeat received")

print("Pixhawk connected!")


def steering(pwm):
    master.mav.rc_channels_override_send(
        master.target_system,
        1,
        pwm,       # CH1: Steering
        65535,     # CH2: Ignore
        1500,      # CH3: Neutral throttle
        65535,
        65535,
        65535,
        65535,
        65535
    )


def hold_steering(pwm, duration=2):
    end = time.monotonic() + duration

    while time.monotonic() < end:
        steering(pwm)
        time.sleep(0.1)


try:
    input("Press Enter to begin steering test...")

    print("Neutral: 1500")
    hold_steering(1500)

    print("Test 1: 1300")
    hold_steering(1300)

    print("Neutral: 1500")
    hold_steering(1500)

    print("Test 2: 1700")
    hold_steering(1700)

    print("Neutral: 1500")
    hold_steering(1500)

finally:
    steering(1500)

    # Release RC overrides
    master.mav.rc_channels_override_send(
        master.target_system,
        1,
        0, 65535, 0, 65535,
        65535, 65535, 65535, 65535
    )

    master.close()
    print("Test complete. Overrides released.")