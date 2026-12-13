
import time
import threading
from pymavlink import mavutil


class VehicleControl:

    # Steering calibration
    STEERING_LEFT = 1300
    STEERING_CENTER = 1500
    STEERING_RIGHT = 1700

    # Throttle calibration
    THROTTLE_STOP = 1500
    THROTTLE_FORWARD = 1625

    # Safety settings
    COMMAND_TIMEOUT = 0.25
    SEND_INTERVAL = 0.05

    def __init__(self):

        self.master = mavutil.mavlink_connection(
            "/dev/ttyACM0",
            baud=115200,
            source_system=255
        )

        print("Connecting to Pixhawk...")

        if self.master.wait_heartbeat(timeout=10) is None:
            self.master.close()
            raise RuntimeError("Pixhawk not connected")

        print("Pixhawk connected")

        self.command = "STOP"
        self.last_update = 0
        self.running = True
        self.lock = threading.Lock()

        self.worker = threading.Thread(
            target=self.control_loop,
            daemon=True
        )

        self.worker.start()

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

        with self.lock:
            self.command = command
            self.last_update = time.monotonic()

    def control_loop(self):

        commands = {
            "STRAIGHT": (
                self.STEERING_CENTER,
                self.THROTTLE_FORWARD
            ),
            "TURN LEFT": (
                self.STEERING_LEFT,
                self.THROTTLE_FORWARD
            ),
            "TURN RIGHT": (
                self.STEERING_RIGHT,
                self.THROTTLE_FORWARD
            ),
            "STOP": (
                self.STEERING_CENTER,
                self.THROTTLE_STOP
            )
        }

        try:
            while self.running:

                with self.lock:

                    age = time.monotonic() - self.last_update

                    if age > self.COMMAND_TIMEOUT:
                        command = "STOP"
                    else:
                        command = self.command

                steering, throttle = commands.get(
                    command,
                    (self.STEERING_CENTER, self.THROTTLE_STOP)
                )

                self.send_pwm(steering, throttle)

                time.sleep(self.SEND_INTERVAL)

        except Exception as error:

            print(f"Vehicle control error: {error}")
            self.running = False

    def stop(self):

        self.drive("STOP")

    def release(self):

        self.master.mav.rc_channels_override_send(
            self.master.target_system,
            1,
            0,
            65535,
            0,
            65535,
            65535,
            65535,
            65535,
            65535
        )

    def close(self):

        self.running = False
        self.worker.join()

        try:

            for _ in range(10):

                self.send_pwm(
                    self.STEERING_CENTER,
                    self.THROTTLE_STOP
                )

                time.sleep(0.05)

        finally:

            try:
                self.release()

            finally:
                self.master.close()

        print("Vehicle control closed")
