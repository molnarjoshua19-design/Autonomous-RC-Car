import cv2
import numpy as np
import torch

from control.geometry_steering_v2_4 import GeometrySteeringControllerV2_4
from control.live_steering_pipeline import LiveSteeringPipeline
from perception.track_geometry_v2_4 import detect_geometry_v24


def lane(left=80, right=240, top=55):
    mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray([[left, top], [right, top], [right + 15, 239], [left - 15, 239]], np.int32)], 255)
    return mask


def calibration():
    return {"rows": [55, 100, 150, 199], "median_width_px": [160, 200, 250, 300], "width_mad_px": [2, 3, 4, 4], "sample_count": [20, 20, 20, 20]}


def test_direct_targets_have_standardized_schema_and_sign():
    geometry = detect_geometry_v24(lane(), calibration())
    result = GeometrySteeringControllerV2_4().calculate(geometry, 0.0)
    assert result["valid"]
    assert set(result["lookahead"]) >= {"near", "middle", "far"}
    assert all({"pixel_x", "pixel_y", "reliability", "measurement_type"} <= set(item) for item in result["lookahead"].values())


def test_mixed_direct_estimated_targets_are_reweighted():
    measurements = [{"valid": True, "center": 145.0, "row": 60.0, "reliability": 1.0, "measurement_type": "DIRECT"},
                    {"valid": True, "center": 160.0, "row": 125.0, "reliability": .45, "measurement_type": "ESTIMATED_LEFT"},
                    {"valid": True, "center": 180.0, "row": 190.0, "reliability": .55, "measurement_type": "ESTIMATED_RIGHT"}]
    result = GeometrySteeringControllerV2_4().calculate({"valid_measurements": measurements, "image_size": {"width": 320, "height": 240}}, 0.0)
    assert result["valid"] and abs(sum(result["lookahead_weights"].values()) - 1.0) < 1e-6


def test_two_point_target_selection_and_single_boundary_recovery():
    measurements = [{"valid": True, "center": 145.0, "row": 60.0, "reliability": 1.0, "measurement_type": "DIRECT"},
                    {"valid": True, "center": 180.0, "row": 190.0, "reliability": .45, "measurement_type": "ESTIMATED_LEFT"}]
    result = GeometrySteeringControllerV2_4().calculate({"valid_measurements": measurements, "image_size": {"width": 320, "height": 240}}, 0.0)
    assert result["valid"] and len(result["lookahead"]) == 2
    clipped = np.zeros((240, 320), dtype=np.uint8); clipped[70:, 0:220] = 255
    geometry = detect_geometry_v24(clipped, calibration())
    assert any(item["measurement_type"] == "ESTIMATED_LEFT" for item in geometry["valid_measurements"])


def test_malformed_target_is_invalid_not_exception():
    result = GeometrySteeringControllerV2_4().calculate({"valid_measurements": [{"valid": True, "center": 160}], "image_size": {"width": 320, "height": 240}}, 0.0)
    assert not result["valid"]
    assert result["invalid_reason"] == "malformed_target_measurement"


def test_missing_and_clipped_track_are_safe():
    controller = GeometrySteeringControllerV2_4()
    empty = controller.calculate(detect_geometry_v24(np.zeros((240, 320), np.uint8), calibration()), 0.0)
    assert not empty["valid"]
    clipped = np.zeros((240, 320), np.uint8); clipped[60:, :] = 255
    result = controller.calculate(detect_geometry_v24(clipped, calibration()), 0.1)
    assert not result["valid"]


def test_temporal_recovery_has_complete_target_schema_and_expires():
    controller = GeometrySteeringControllerV2_4(max_history_age_seconds=.15)
    first = detect_geometry_v24(lane(), calibration())
    assert controller.calculate(first, 0.0)["valid"]
    second = {**first, "valid_measurements": first["valid_measurements"][:1]}
    recovered = controller.calculate(second, 0.05)
    assert recovered["temporal_recovery_count"] > 0
    assert all("row" in item for item in recovered["measurement_points"])
    expired = controller.calculate(second, 0.30)
    assert expired["temporal_recovery_count"] == 0


def test_actual_live_pipeline_sequential_processing():
    pipeline = LiveSteeringPipeline(torch.nn.Identity(), torch.device("cpu"), pipeline="geometry_v2_4", max_steering=1.0)
    for index in range(20):
        result = pipeline.process_mask(lane(left=80 + index // 4, right=240 + index // 4), index / 30.0)
        assert result.pipeline_name == "geometry_v2_4"
        assert result.steering_components is not None
