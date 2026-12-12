from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

from hardware.pixhawk_steering import PixhawkSteering
from tests.test_pixhawk_steering import wait_for_startup_telemetry


class DelayedTelemetry:
    def __init__(self, release_after: int | None):
        self.release_after = release_after
        self.poll_count = 0
        self.stamps: dict[str, float] = {}

    def poll(self, timeout: float) -> None:
        self.poll_count += 1
        if self.release_after is not None and self.poll_count >= self.release_after:
            now = time.monotonic()
            self.stamps = {'HEARTBEAT': now, 'RC_CHANNELS': now, 'SERVO_OUTPUT_RAW': now}

    def heartbeat_age(self):
        stamp = self.stamps.get('HEARTBEAT')
        return None if stamp is None else time.monotonic() - stamp

    def telemetry_age(self, name):
        stamp = self.stamps.get(name)
        return None if stamp is None else time.monotonic() - stamp


class StartupTests(unittest.TestCase):
    def test_delayed_initial_telemetry_is_drained(self):
        connection = DelayedTelemetry(release_after=3)
        self.assertTrue(wait_for_startup_telemetry(connection, timeout=1., poll_interval=.001))
        self.assertGreaterEqual(connection.poll_count, 3)

    def test_missing_initial_telemetry_times_out_safely(self):
        connection = DelayedTelemetry(release_after=None)
        self.assertFalse(wait_for_startup_telemetry(connection, timeout=.01, poll_interval=.001))

    def test_startup_with_switch_low_stays_idle(self):
        class Connection:
            master = SimpleNamespace()
            def telemetry_age(self, name): return 0.
            def read_rc_channels(self): return SimpleNamespace(chan6_raw=1000)
            def status(self): return {'is_ardurover': True, 'mode': 'MANUAL', 'armed': False}
        steering = PixhawkSteering(Connection(), dry_run=False, hardware_enabled=True)
        with self.assertRaises(PermissionError):
            steering.enable(operator_confirmed=True)
        self.assertFalse(steering.enabled)

    def test_startup_with_switch_high_requires_new_enable_then_command(self):
        class Connection:
            master = SimpleNamespace()
            def telemetry_age(self, name): return 0.
            def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
            def status(self): return {'is_ardurover': True, 'mode': 'MANUAL', 'armed': False}
        steering = PixhawkSteering(Connection(), dry_run=False, hardware_enabled=True)
        self.assertFalse(steering.enabled)
        steering.enable(operator_confirmed=True)
        self.assertTrue(steering.enabled)


if __name__ == '__main__':
    unittest.main()
