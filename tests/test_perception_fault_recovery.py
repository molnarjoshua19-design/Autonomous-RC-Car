from __future__ import annotations

import time

import torch

from control.geometry_steering_v2_4 import GeometrySteeringControllerV2_4
from hardware.live_steering_supervisor import LiveSteeringSupervisor
from tests.test_live_integration import FakeConnection, FakeSteering
from control.live_steering_pipeline import LiveSteeringPipeline
from hardware.live_steering_supervisor import LiveSteeringSupervisor
from tests.test_live_integration import FakeConnection, FakeSteering


def test_perception_block_releases_without_latching_and_requires_stable_reauthorization() -> None:
    steering = FakeSteering(enabled=True)
    supervisor = LiveSteeringSupervisor(
        FakeConnection(), steering, minimum_valid_perception_frames=3)
    supervisor.publish(.2, timestamp=10.0)
    supervisor._control_step(10.01)
    supervisor.invalidate("insufficient_vertical_coverage")
    assert steering.expirations == 1
    assert steering.safety_fault_latched is False
    assert supervisor.diagnostics()["perception_state"] == "BLOCKED"

    now = time.monotonic()
    supervisor.publish(.1, timestamp=now)
    supervisor.publish(.1, timestamp=now + .01)
    try:
        supervisor.reauthorize(operator_confirmed=True)
    except RuntimeError as error:
        assert "stable valid perception" in str(error)
    else:
        raise AssertionError("reauthorization must require three valid frames")
    supervisor.publish(.1, timestamp=now + .02)
    assert supervisor.reauthorize(operator_confirmed=True) is True
    assert steering.safety_fault_latched is False


def test_complete_track_loss_is_invalid_and_does_not_produce_steering() -> None:
    controller = GeometrySteeringControllerV2_4(min_vertical_coverage=.25)
    result = controller.calculate({
        "valid_measurements": [],
        "image_size": {"width": 320, "height": 240},
        "fit": {},
    }, timestamp=1.0)
    assert result["valid"] is False
    assert result["steering"] is None
    assert result["invalid_reason"] == "missing_or_insufficient_segmentation"


def test_v24_thresholds_propagate_and_zero_does_not_bypass_geometry_requirements() -> None:
    for threshold in (.25, .20, .00):
        pipeline = LiveSteeringPipeline(
            torch.nn.Identity(), torch.device("cpu"), pipeline="geometry_v2_4",
            geometry_v24_min_vertical_coverage=threshold)
        assert pipeline.geometry_parameters.min_vertical_coverage == threshold
        assert pipeline.geometry_controller.min_vertical_coverage == threshold

    measurements = [{
        "valid": True, "row": row, "center": 110.0,
        "reliability": 1.0, "measurement_type": "DIRECT",
    } for row in (125, 133, 141, 149, 157, 165, 173, 178)]
    geometry = {"valid_measurements": measurements,
                "image_size": {"width": 320, "height": 240},
                "fit": {"candidate_point_count": len(measurements)}}
    assert GeometrySteeringControllerV2_4(min_vertical_coverage=.25).calculate(geometry, 1.0)["valid"] is False
    assert GeometrySteeringControllerV2_4(min_vertical_coverage=.20).calculate(geometry, 1.0)["valid"] is True
    assert GeometrySteeringControllerV2_4(min_vertical_coverage=0.0).calculate(geometry, 1.0)["valid"] is True

    insufficient = {**geometry, "valid_measurements": measurements[:1]}
    result = GeometrySteeringControllerV2_4(min_vertical_coverage=0.0).calculate(insufficient, 1.0)
    assert result["valid"] is False
    assert result["invalid_reason"] == "insufficient_reliable_centerline_points"


def test_communication_loss_remains_a_critical_latched_fault() -> None:
    class BrokenConnection(FakeConnection):
        def poll_available(self, **kwargs):
            raise OSError("USB link lost")

    steering = FakeSteering(enabled=True)
    supervisor = LiveSteeringSupervisor(BrokenConnection(), steering)
    supervisor._telemetry_loop()
    assert steering.safety_fault_latched is True
    assert supervisor.events[-1]["event"] == "telemetry_error"
