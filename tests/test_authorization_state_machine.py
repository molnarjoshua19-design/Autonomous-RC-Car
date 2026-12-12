from __future__ import annotations

import time
import threading
import unittest
from types import SimpleNamespace

from hardware.live_steering_supervisor import LiveSteeringSupervisor
from hardware.pixhawk_connection import PixhawkConnection
from hardware.pixhawk_steering import PixhawkSteering
from hardware.pwm_mapping import SteeringPWMMapper
from control.steering_rate_limiter import SteeringRateLimiter


class AuthorizationConnection:
    def __init__(self, rc6: int = 1000, rc_age: float = 0.01) -> None:
        self.rc6 = rc6
        self.rc_age = rc_age
        self.heartbeat_age_value = 0.01

    def telemetry_age(self, name: str) -> float:
        return self.rc_age

    def heartbeat_age(self) -> float:
        return self.heartbeat_age_value

    def read_rc_channels(self):
        return SimpleNamespace(chan6_raw=self.rc6, chan1_raw=1500, chan3_raw=1495)


class AuthorizationSteering:
    def __init__(self, connection: AuthorizationConnection) -> None:
        self.connection = connection
        self.mapper = SteeringPWMMapper()
        self.enabled = False
        self.safety_fault_latched = False
        self.heartbeat_stale_timeout = 2.5
        self.rc_telemetry_stale_timeout = 0.75
        self.last_release_reason = None
        self.updates = []
        self.releases = []

    def override_switch_snapshot(self):
        age = self.connection.telemetry_age("RC_CHANNELS")
        if age > self.rc_telemetry_stale_timeout:
            return {"enabled": False, "reason": "rc6_telemetry_stale", "pwm": None, "age": age}
        high = self.connection.rc6 >= 1800
        return {"enabled": high, "reason": "override_switch_enabled" if high else "override_switch_disabled",
                "pwm": self.connection.rc6, "age": age}

    def enable(self, operator_confirmed=False):
        if not operator_confirmed:
            raise PermissionError("operator confirmation required")
        if self.safety_fault_latched:
            raise PermissionError("safety fault is latched")
        if not self.override_switch_snapshot()["enabled"]:
            raise PermissionError("override_switch_disabled")
        self.enabled = True

    def watchdog(self):
        if not self.enabled:
            return None
        if self.connection.heartbeat_age() > self.heartbeat_stale_timeout:
            self.fault("heartbeat_lost")
            return "heartbeat_lost"
        if self.connection.telemetry_age("RC_CHANNELS") > self.rc_telemetry_stale_timeout:
            self.fault("rc6_telemetry_stale")
            return "rc6_telemetry_stale"
        if self.connection.rc6 < 1800:
            self.fault("override_switch_disabled")
            return "override_switch_disabled"
        return None

    def fault(self, reason):
        self.safety_fault_latched = True
        self.enabled = False
        self.last_release_reason = reason
        self.releases.append(reason)

    def acknowledge_safety_fault(self, operator_confirmed=False):
        if not operator_confirmed:
            raise PermissionError("operator confirmation required")
        self.safety_fault_latched = False

    def expire_command(self, reason="command_expired"):
        self.enabled = False
        self.last_release_reason = reason

    def update(self, command, timestamp):
        self.updates.append(command)
        return {"valid": True, "transmitted": True, "pwm": self.mapper.to_pwm(command)}

    def shutdown(self):
        self.enabled = False


class AuthorizationStateMachineTests(unittest.TestCase):
    def make_supervisor(self, rc6=1000):
        connection = AuthorizationConnection(rc6)
        steering = AuthorizationSteering(connection)
        supervisor = LiveSteeringSupervisor(
            connection, steering, require_authorization_transition=True)
        return connection, steering, supervisor

    def test_startup_disabled_waits_then_authorizes_on_low_to_high(self):
        connection, steering, supervisor = self.make_supervisor(1000)
        supervisor._control_step(time.monotonic())
        self.assertFalse(steering.enabled)
        connection.rc6 = 2000
        supervisor.publish(.2)
        supervisor._control_step(time.monotonic())
        self.assertTrue(steering.enabled)
        self.assertEqual(steering.updates, [.2])

    def test_startup_enabled_does_not_auto_authorize(self):
        connection, steering, supervisor = self.make_supervisor(2000)
        supervisor.publish(.1)
        supervisor._control_step(time.monotonic())
        self.assertFalse(steering.enabled)
        connection.rc6 = 1000
        supervisor._control_step(time.monotonic())
        connection.rc6 = 2000
        supervisor._control_step(time.monotonic())
        self.assertTrue(steering.enabled)

    def test_stale_rc6_cannot_authorize(self):
        connection, steering, supervisor = self.make_supervisor(1000)
        connection.rc_age = 2.0
        supervisor._control_step(time.monotonic())
        connection.rc6 = 2000
        supervisor._control_step(time.monotonic())
        self.assertFalse(steering.enabled)
        self.assertEqual(supervisor.diagnostics()["authorization_blocking_condition"], "rc6_telemetry_stale")

    def test_takeover_latches_fault_and_high_switch_does_not_resume(self):
        connection, steering, supervisor = self.make_supervisor(1000)
        supervisor._control_step(time.monotonic())
        connection.rc6 = 2000
        now = time.monotonic()
        supervisor.publish(.3, now)
        supervisor._control_step(now + .01)
        self.assertTrue(steering.enabled)
        connection.rc6 = 1000
        supervisor._control_step(time.monotonic())
        self.assertTrue(steering.safety_fault_latched)
        connection.rc6 = 2000
        supervisor.publish(.2, time.monotonic())
        supervisor._control_step(time.monotonic())
        self.assertFalse(steering.enabled)
        self.assertEqual(supervisor.state, "FAULT_LATCHED")

    def test_heartbeat_recovery_does_not_resume_without_explicit_reauthorization(self):
        connection, steering, supervisor = self.make_supervisor(1000)
        supervisor._control_step(time.monotonic())
        connection.rc6 = 2000
        now = time.monotonic()
        supervisor.publish(.2, now)
        supervisor._control_step(now + .01)
        connection.heartbeat_age_value = 3.0
        supervisor._control_step(time.monotonic())
        self.assertTrue(steering.safety_fault_latched)
        connection.heartbeat_age_value = .01
        supervisor.publish(.1, time.monotonic())
        supervisor._control_step(time.monotonic())
        self.assertFalse(steering.enabled)
        self.assertEqual(supervisor.state, "FAULT_LATCHED")

    def test_stale_telemetry_rejects_explicit_reauthorization(self):
        connection, steering, supervisor = self.make_supervisor(1000)
        supervisor._control_step(time.monotonic())
        connection.rc6 = 2000
        now = time.monotonic()
        supervisor.publish(.2, now)
        supervisor._control_step(now + .01)
        steering.fault("heartbeat_lost")
        connection.rc_age = 2.0
        supervisor.publish(.1, time.monotonic())
        with self.assertRaises(RuntimeError):
            supervisor.reauthorize(operator_confirmed=True)
        self.assertTrue(steering.safety_fault_latched)

    def test_receive_and_rc1_transmit_can_run_concurrently(self):
        class Mav:
            def __init__(self):
                self.calls = []

            def rc_channels_override_send(self, *values):
                self.calls.append(values)

        class Master:
            source_system = 255
            target_system = 1
            target_component = 1

            def __init__(self):
                self.mav = Mav()

            def recv_match(self, **kwargs):
                return None

        master = Master()
        connection = PixhawkConnection(connection=master)
        connection.connected = True
        steering = PixhawkSteering(connection, dry_run=False, hardware_enabled=True,
                                    rate_limiter=SteeringRateLimiter(None))
        steering.enabled = True
        errors = []

        def receive():
            try:
                for _ in range(100):
                    connection.poll_available(max_messages=8, timeout=0.0)
            except Exception as exc:  # pragma: no cover - failure detail
                errors.append(exc)

        def transmit():
            try:
                for index in range(100):
                    steering.update(0.1, time.monotonic() + index * .001)
            except Exception as exc:  # pragma: no cover - failure detail
                errors.append(exc)

        reader = threading.Thread(target=receive)
        writer = threading.Thread(target=transmit)
        reader.start(); writer.start(); reader.join(); writer.join()
        self.assertFalse(errors)
        self.assertEqual(len(master.mav.calls), 100)
        self.assertTrue(all(call[2] != 65535 for call in master.mav.calls))
        self.assertTrue(all(call[4] == 65535 for call in master.mav.calls))


if __name__ == "__main__":
    unittest.main()
