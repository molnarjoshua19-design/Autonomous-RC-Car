
import time
from pymavlink import mavutil


class VehicleControl:

    STEERING_LEFT = 1050
    STEERING_CENTER = 1500
    STEERING_RIGHT = 1950

    THROTTLE_STOP = 1500
    THROTTLE_FORWARD = 1609

    def __init__(self):
        self.master = mavutil.mavlink_connection(
            "/dev/ttyACM0",
            baud=115200,
            source_system=255
        )

        if self.master.wait_heartbeat(timeout=10) is None:
            raise RuntimeError("Pixhawk not connected")

        print("Pixhawk connected")

    def send_pwm(self, steering, throttle):
        self.master.mav.rc_channels_override_send(
            self.master.target_system,
            1,
            steering,
            65535,
            throttle,
            65535,
            65535,
            65535,
            65535,
            65535
        )

    def drive(self, command):

        commands = {
            "STRAIGHT": (1500, 1625),
            "TURN LEFT": (1300, 1625),
            "TURN RIGHT": (1700, 1625),
            "STOP": (1500, 1500)
        }

        steering, throttle = commands.get(
            command, (1500, 1500)
        )

        self.send_pwm(steering, throttle)

    def stop(self):
        self.send_pwm(1500, 1500)

    def release(self):
        self.master.mav.rc_channels_override_send(
            self.master.target_system,
            1,
            0, 65535, 0, 65535,
            65535, 65535, 65535, 65535
        )

    def close(self):
        try:
            for _ in range(10):
                self.stop()
                time.sleep(0.05)
        finally:
            try:
                self.release()
            finally:
                self.master.close()
