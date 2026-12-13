
import time
from pymavlink import mavutil

master = mavutil.mavlink_connection(
    "/dev/ttyACM0",
    baud=115200,
    source_system=255
)

print("Connecting to Pixhawk...")

if master.wait_heartbeat(timeout=10) is None:
    raise RuntimeError("No heartbeat received")

print("Pixhawk connected!")


def throttle(pwm):
    master.mav.rc_channels_override_send(
        master.target_system,
        1,
        1500,       # Steering neutral
        65535,      # Ignore CH2
        pwm,        # Throttle
        65535,
        65535,
        65535,
        65535,
        65535
    )


def hold_throttle(pwm, duration=2):
    end = time.monotonic() + duration

    while time.monotonic() < end:
        throttle(pwm)
        time.sleep(0.1)


try:
    for pwm in [1625, 1650, 1675, 1700]:

        answer = input(
            f"Test {pwm} PWM? (y/n): "
        )

        if answer.lower() != "y":
            break

        print(f"Testing throttle: {pwm}")
        hold_throttle(pwm, 1)

        print("Returning to neutral")
        hold_throttle(1500, 2)

finally:
    hold_throttle(1500, 1)

    # Release RC overrides
    master.mav.rc_channels_override_send(
        master.target_system,
        1,
        0, 65535, 0, 65535,
        65535, 65535, 65535, 65535
    )

    master.close()
    print("Throttle test complete.")
