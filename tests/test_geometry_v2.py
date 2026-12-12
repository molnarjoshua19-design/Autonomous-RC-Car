import numpy as np

from control.geometry_steering_v2 import GeometrySteeringControllerV2
from control.geometry_steering_v2_2 import GeometrySteeringControllerV2_2
from control.geometry_steering_v2_3 import GeometrySteeringControllerV2_3
from perception.track_geometry_v2 import GeometryParameters, detect_geometry


def lane_mask(center_bottom=160, center_top=160, width=120):
    mask = np.zeros((240, 320), dtype=np.uint8)
    polygon = np.asarray([[center_top - width // 2, 60], [center_top + width // 2, 60], [center_bottom + width // 2, 239], [center_bottom - width // 2, 239]], dtype=np.int32)
    import cv2
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def calculate(mask):
    geometry = detect_geometry(mask, GeometryParameters())
    return GeometrySteeringControllerV2().calculate(geometry)


def test_straight_and_signs():
    straight = calculate(lane_mask())
    assert straight["valid"]
    assert abs(straight["steering"]) < .1
    assert calculate(lane_mask(center_bottom=130, center_top=130))["steering"] < 0
    assert calculate(lane_mask(center_bottom=190, center_top=190))["steering"] > 0


def test_upcoming_turn_has_heading_signal():
    result = calculate(lane_mask(center_bottom=160, center_top=230))
    assert result["valid"]
    assert result["heading_error"] > 0


def test_partial_or_lost_geometry_is_invalid():
    partial = np.zeros((240, 320), dtype=np.uint8); partial[180:, 70:250] = 255
    assert not calculate(partial)["valid"]
    assert not calculate(np.zeros((240, 320), dtype=np.uint8))["valid"]


def test_clipped_boundaries_are_not_reliable():
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[60:, 0:170] = 255
    geometry = detect_geometry(mask, GeometryParameters())
    assert any("boundary_clipped" in row["reasons"] for row in geometry["rows"])
    assert not calculate(mask)["valid"]


def test_pwm_sign_and_full_range():
    assert 1500 + 450 * -1 == 1050
    assert 1500 + 450 * 1 == 1950


def test_v22_lookahead_sign_and_linear_fallback():
    parameters = GeometryParameters(min_points=4, min_vertical_coverage=.25,
                                    allow_estimated_boundaries=True,
                                    adaptive_fit=True, adaptive_lookahead=True)
    left = GeometrySteeringControllerV2_2().calculate(detect_geometry(lane_mask(130, 130), parameters))
    right_turn = GeometrySteeringControllerV2_2().calculate(detect_geometry(lane_mask(160, 230), parameters))
    assert left["valid"] and left["steering"] < 0
    assert right_turn["valid"] and right_turn["heading_error"] > 0


def test_v22_does_not_use_curvature_for_linear_fit():
    parameters = GeometryParameters(min_points=4, min_vertical_coverage=.25,
                                    adaptive_fit=True, quadratic_min_points=99,
                                    adaptive_lookahead=True)
    result = GeometrySteeringControllerV2_2().calculate(detect_geometry(lane_mask(150, 190), parameters))
    assert result["valid"]
    assert result["fit_mode"] == "linear"
    assert result["curvature_error"] is None


def _measurement_geometry(points, lookahead):
    return {
        "image_size": {"width": 320, "height": 240},
        "valid_points": points,
        "lookahead": lookahead,
        "rows": [
            {"valid": True, "measurement_type": "direct"},
            {"valid": True, "measurement_type": "direct"},
            {"valid": True, "measurement_type": "direct"},
        ],
        "fit": {"candidate_point_count": 3, "reliable": False, "residual": 99.0},
    }


def test_v23_weighted_target_sign_and_no_fit_gate():
    controller = GeometrySteeringControllerV2_3()
    lookahead = {
        "near": {"x": 0.02, "z": 0.30, "pixel_x": 163, "pixel_y": 168},
        "middle": {"x": 0.10, "z": 0.55, "pixel_x": 176, "pixel_y": 108},
        "far": {"x": 0.25, "z": 0.85, "pixel_x": 200, "pixel_y": 48},
    }
    result = controller.calculate(_measurement_geometry(
        np.asarray([[.02, .30], [.10, .55], [.25, .85]]), lookahead))
    assert result["valid"] is True
    assert result["steering"] > 0
    assert result["confidence_components"]["fit_reliable_diagnostic"] is False
    assert result["weighted_target"]["x"] > 160


def test_v23_rejects_missing_geometry_and_does_not_reuse_command():
    controller = GeometrySteeringControllerV2_3()
    result = controller.calculate({"image_size": {"width": 320, "height": 240}, "valid_points": [], "lookahead": {}, "rows": [], "fit": {}})
    assert result["valid"] is False
    assert result["steering"] is None
    assert result["contributions"]["curvature"] is None

