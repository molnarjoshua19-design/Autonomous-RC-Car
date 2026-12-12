from __future__ import annotations

import unittest
import time

import numpy as np

from control.live_steering_pipeline import LiveSteeringPipeline
from hardware.live_steering_supervisor import LiveSteeringSupervisor
from perception.live_camera import LiveCamera


class FakeConnection:
    def poll_available(self, **kwargs):
        return 0

    def heartbeat_age(self):
        return 0.01

    def telemetry_age(self, name):
        return 0.01


class FakeSteering:
    def __init__(self, enabled=True, fault=False):
        self.enabled = enabled
        self.safety_fault_latched = fault
        self.faults = []
        self.log = []
        self.expirations = 0
        self.heartbeat_stale_timeout = 2.5
        self.rc_telemetry_stale_timeout = .75

    def watchdog(self):
        return None

    def fault(self, reason):
        self.faults.append(reason)
        self.safety_fault_latched = True
        self.enabled = False

    def update(self, command, timestamp):
        result = {"valid": True, "transmitted_pwm": 1500}
        self.log.append((command, timestamp))
        return result

    def expire_command(self, reason="command_expired"):
        self.expirations += 1
        self.enabled = False

    def enable(self, operator_confirmed=False):
        if not operator_confirmed:
            raise PermissionError("operator confirmation required")
        self.enabled = True

    def acknowledge_safety_fault(self, operator_confirmed=False):
        self.safety_fault_latched = False

    def shutdown(self):
        self.enabled = False


class LiveIntegrationTests(unittest.TestCase):
    def test_camera_latest_frame_and_frozen_detection(self):
        camera = LiveCamera(0)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(7):
            camera._publish(frame, time.monotonic(), None)
        packet = camera.latest()
        self.assertIsNotNone(packet)
        self.assertEqual(packet.frame.shape, (240, 320, 3))
        self.assertTrue(camera.frozen)

    def test_camera_disconnection_is_reported(self):
        camera = LiveCamera('/definitely/not/a/camera')
        with self.assertRaises(RuntimeError):
            camera.start()

    def test_live_pipeline_limit_is_applied_before_rate_limiter(self):
        pipeline = LiveSteeringPipeline.__new__(LiveSteeringPipeline)
        pipeline.max_steering = .20
        self.assertEqual(pipeline._limit(.50), .20)
        self.assertEqual(pipeline._limit(-.50), -.20)
        self.assertIsNone(pipeline._limit(None))

    def test_supervisor_does_not_publish_when_disabled_or_faulted(self):
        for steering in (FakeSteering(enabled=False), FakeSteering(enabled=True, fault=True)):
            supervisor = LiveSteeringSupervisor(FakeConnection(), steering)
            self.assertTrue(supervisor.publish(.1))
            self.assertFalse(supervisor.publish(None))
            supervisor._control_step(time.monotonic())
            self.assertEqual(steering.log, [])

    def test_supervisor_waits_idle_for_first_perception(self):
        steering = FakeSteering(enabled=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering, command_timeout=.25)
        supervisor._control_step(100.0)
        self.assertEqual(supervisor.state, "IDLE")
        self.assertEqual(steering.expirations, 0)
        self.assertEqual(steering.log, [])
        self.assertFalse(any(event["event"] == "command_expired" for event in supervisor.events))

    def test_invalid_perception_before_first_command_stays_idle(self):
        steering = FakeSteering(enabled=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering)
        supervisor.invalidate("invalid_or_insufficient_perception")
        supervisor._control_step(100.0)
        self.assertEqual(supervisor.state, "IDLE")
        self.assertEqual(steering.expirations, 0)
        self.assertTrue(steering.enabled)

    def test_published_timestamp_is_used_and_stale_command_releases(self):
        steering = FakeSteering(enabled=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering, command_timeout=.25)
        self.assertTrue(supervisor.publish(.4, timestamp=10.0))
        supervisor._control_step(10.1)
        self.assertEqual(steering.log, [(.4, 10.1)])
        self.assertEqual(supervisor.state, "ACTIVE")
        supervisor._control_step(10.36)
        self.assertEqual(steering.expirations, 1)
        self.assertEqual(supervisor.state, "EXPIRED")
        self.assertTrue(any(event["event"] == "command_expired" for event in supervisor.events))

    def test_perception_continues_but_reauthorization_is_required_after_release(self):
        steering = FakeSteering(enabled=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering, command_timeout=.25)
        self.assertTrue(supervisor.publish(.2, timestamp=10.0))
        supervisor._control_step(10.01)
        self.assertTrue(supervisor.publish(.4, timestamp=10.02))
        supervisor.invalidate("invalid_or_insufficient_perception")
        supervisor._control_step(10.03)
        self.assertEqual(supervisor.state, "PERCEPTION_INVALID")
        self.assertEqual(steering.expirations, 1)
        fresh_time = time.monotonic()
        self.assertTrue(supervisor.publish(-.5, timestamp=fresh_time))
        supervisor._control_step(fresh_time + .01)
        self.assertEqual(supervisor.state, "WAIT_AUTHORIZATION")
        self.assertEqual(len(steering.log), 1)
        self.assertFalse(supervisor.diagnostics()["hardware_authorized"])
        supervisor.reauthorize(operator_confirmed=True)
        supervisor._control_step(time.monotonic())
        self.assertEqual(supervisor.state, "ACTIVE")
        self.assertEqual([command for command, _ in steering.log], [.2, -.5])

    def test_latched_telemetry_fault_requires_explicit_reauthorization(self):
        steering = FakeSteering(enabled=False, fault=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering)
        self.assertTrue(supervisor.publish(.3, timestamp=time.monotonic()))
        supervisor._control_step(time.monotonic())
        self.assertEqual(supervisor.state, "FAULT_LATCHED")
        self.assertEqual(steering.log, [])
        supervisor.reauthorize(operator_confirmed=True)
        supervisor._control_step(time.monotonic())
        self.assertEqual(supervisor.state, "ACTIVE")
        self.assertEqual(len(steering.log), 1)

    def test_v24_perception_fault_latches_and_requires_reauthorization(self):
        steering = FakeSteering(enabled=True)
        supervisor = LiveSteeringSupervisor(FakeConnection(), steering, latch_perception_fault=True)
        supervisor.publish(.2, timestamp=10.0)
        supervisor._control_step(10.01)
        supervisor.publish(.3, timestamp=10.02)
        supervisor.invalidate("track_loss")
        supervisor._control_step(10.03)
        self.assertTrue(steering.safety_fault_latched)
        self.assertFalse(steering.enabled)
        self.assertEqual(supervisor.state, "PERCEPTION_INVALID")


if __name__ == '__main__':
    unittest.main()
