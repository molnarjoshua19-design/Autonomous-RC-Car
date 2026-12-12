"""Single-frame live perception and steering composition."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np
import torch

from control.confidence_steering import ConfidenceSteeringController
from control.steering_confidence_v3 import ConfidenceEstimatorV3, ConfidenceV3Parameters
from control.steering_controller import SteeringController
from control.steering_filter import MedianEMASteeringFilter
from control.steering_rate_limiter import SteeringRateLimiter
from control.geometry_steering_v2 import GeometrySteeringControllerV2
from control.geometry_steering_v2_2 import GeometrySteeringControllerV2_2
from control.geometry_steering_v2_3 import GeometrySteeringControllerV2_3
from control.geometry_steering_v2_4 import GeometrySteeringControllerV2_4
from perception.track_detection_v3 import detect_track
from perception.track_geometry_v2 import GeometryParameters, detect_geometry
from perception.track_geometry_v2_4 import GeometryV24Parameters, detect_geometry_v24, load_width_calibration
from simulation.test_image_steering import predict


@dataclass
class LiveSteeringResult:
    timestamp: float
    raw_mask: np.ndarray
    track: dict[str, dict[str, Any] | None]
    baseline_steering: float | None
    confidence_steering: float | None
    filtered_steering: float | None
    rate_limited_steering: float | None
    final_steering: float | None
    confidence: dict[str, Any]
    inference_ms: float
    detection_ms: float
    confidence_ms: float
    filter_ms: float
    rate_limit_ms: float
    invalid_reason: str | None
    geometry: dict[str, Any] | None = None
    steering_components: dict[str, Any] | None = None
    pipeline_name: str = ""


class LiveSteeringPipeline:
    """Run U-Net, Track Detection V3, Confidence V3, filtering and slew limit."""

    def __init__(self, model: torch.nn.Module, device: torch.device,
                 fps: float = 30.0, pipeline: str = "confidence_v3_filter",
                 threshold: float = .5, max_steering: float = .20,
                 steering_rate: float = 1.5, kp: float = .8,
                 v3_parameters: ConfidenceV3Parameters | None = None,
                 geometry_parameters: GeometryParameters | None = None,
                 geometry_gains: tuple[float, float, float] = (1.0, 1.5, 1.0),
                 geometry_v22_gains: tuple[float, float, float] = (1.0, .8, .5),
                 geometry_v22_minimum_separation: float = .07,
                 geometry_v23_k_theta: float = 1.0,
                 geometry_v23_theta_max_degrees: float = 30.0,
                 geometry_v24_k_theta: float = 1.0,
                 geometry_v24_theta_max_degrees: float = 30.0,
                 geometry_v24_min_vertical_coverage: float = .25,
                 geometry_v24_width_calibration: str | None = None,
                 geometry_min_confidence: float = .55,
                 median_window: int = 3, ema_alpha: float = .50) -> None:
        if pipeline not in {"baseline_filter", "confidence_v3_filter", "baseline", "confidence_v3", "geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"}:
            raise ValueError("unsupported steering pipeline")
        if not 0 < max_steering <= 1 or not math.isfinite(max_steering):
            raise ValueError("max_steering must be in (0, 1]")
        if not 0 <= geometry_v24_min_vertical_coverage <= 1 or not math.isfinite(geometry_v24_min_vertical_coverage):
            raise ValueError("geometry_v24_min_vertical_coverage must be finite and in [0, 1]")
        self.model, self.device = model, device
        self.fps, self.pipeline, self.threshold = float(fps), pipeline, float(threshold)
        self.max_steering = float(max_steering)
        self.baseline = SteeringController(kp=kp)
        params = v3_parameters or ConfidenceV3Parameters(
            expected_widths={"near": 284.0, "middle": 244.0, "far": 164.0},
            displacement_sigma_px_per_second={"near": 45.0, "middle": 60.0, "far": 165.0},
            confidence_ema_alpha=.50,
        )
        self.confidence_controller = ConfidenceSteeringController(
            kp=kp,
            confidence_estimator=ConfidenceEstimatorV3(fps=fps, parameters=params),
            minimum_overall_confidence=.05,
            minimum_reliable_rows=1,
        )
        self.filter = MedianEMASteeringFilter(window_size=median_window, alpha=ema_alpha)
        self.rate_limiter = SteeringRateLimiter(steering_rate)
        if geometry_parameters is not None:
            self.geometry_parameters = geometry_parameters
        elif pipeline == "geometry_v2_1":
            self.geometry_parameters = GeometryParameters(min_vertical_coverage=.25, allow_estimated_boundaries=True)
        elif pipeline == "geometry_v2_2":
            self.geometry_parameters = GeometryParameters(
                min_points=4, min_vertical_coverage=.25, allow_estimated_boundaries=True,
                edge_clipping_tolerance=3, adaptive_fit=True, quadratic_min_points=6,
                quadratic_min_coverage=.45, adaptive_lookahead=True)
        elif pipeline == "geometry_v2_3":
            self.geometry_parameters = GeometryParameters(
                min_points=3, min_vertical_coverage=.18, allow_estimated_boundaries=True,
                edge_clipping_tolerance=3, adaptive_fit=True, quadratic_min_points=6,
                quadratic_min_coverage=.45, adaptive_lookahead=True, measurement_only=True)
        elif pipeline == "geometry_v2_4":
            self.geometry_parameters = GeometryV24Parameters(
                min_vertical_coverage=float(geometry_v24_min_vertical_coverage))
        else:
            self.geometry_parameters = GeometryParameters()
        if pipeline == "geometry_v2_2":
            self.geometry_controller = GeometrySteeringControllerV2_2(
                k_lateral=geometry_v22_gains[0], k_heading=geometry_v22_gains[1],
                k_curvature=geometry_v22_gains[2], minimum_confidence=geometry_min_confidence,
                minimum_separation=geometry_v22_minimum_separation)
        elif pipeline == "geometry_v2_3":
            self.geometry_controller = GeometrySteeringControllerV2_3(
                k_theta=geometry_v23_k_theta, theta_max_degrees=geometry_v23_theta_max_degrees,
                minimum_confidence=geometry_min_confidence, minimum_points=3)
        elif pipeline == "geometry_v2_4":
            self.geometry_controller = GeometrySteeringControllerV2_4(
                k_theta=geometry_v24_k_theta, theta_max_degrees=geometry_v24_theta_max_degrees,
                minimum_confidence=geometry_min_confidence, minimum_points=2,
                min_vertical_coverage=self.geometry_parameters.min_vertical_coverage)
        else:
            self.geometry_controller = GeometrySteeringControllerV2(
                k_lateral=geometry_gains[0], k_heading=geometry_gains[1],
                k_curvature=geometry_gains[2], minimum_confidence=geometry_min_confidence)
        self.width_calibration = load_width_calibration(geometry_v24_width_calibration)

    def reset(self) -> None:
        self.confidence_controller.reset()
        self.geometry_controller.reset()
        self.filter.reset()
        self.rate_limiter.reset()

    def _limit(self, value: float | None) -> float | None:
        if value is None:
            return None
        return float(np.clip(value, -self.max_steering, self.max_steering))

    def process(self, frame: np.ndarray, timestamp: float) -> LiveSteeringResult:
        resized = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        raw_mask, inference_ms = predict(self.model, resized, self.threshold, self.device)
        return self.process_mask(raw_mask, timestamp, inference_ms=inference_ms)

    def process_mask(self, raw_mask: np.ndarray, timestamp: float, inference_ms: float = 0.0) -> LiveSteeringResult:
        """Process a precomputed mask; used by offline comparisons to share CNN inference."""
        started = time.perf_counter()
        track = detect_track(raw_mask)
        detection_ms = (time.perf_counter() - started) * 1000.0

        baseline = self._limit(self.baseline.calculate_steering(track))
        started = time.perf_counter()
        confidence_details = self.confidence_controller.calculate(track, timestamp=timestamp)
        confidence_steering = self._limit(confidence_details["steering"])
        confidence_ms = (time.perf_counter() - started) * 1000.0

        geometry = None
        geometry_details = None
        if self.pipeline in {"geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"}:
            started = time.perf_counter()
            geometry = (detect_geometry_v24(raw_mask, self.width_calibration, self.geometry_parameters)
                        if self.pipeline == "geometry_v2_4" else detect_geometry(raw_mask, self.geometry_parameters))
            detection_ms = (time.perf_counter() - started) * 1000.0
            geometry_details = (self.geometry_controller.calculate(geometry, timestamp=timestamp)
                                if self.pipeline == "geometry_v2_4" else self.geometry_controller.calculate(geometry))
            selected = self._limit(geometry_details["steering"])
            confidence_details = {
                "overall_confidence": geometry_details["overall_confidence"],
                "confidence": geometry_details["confidence_components"],
                "confidence_diagnostics": geometry_details,
                "geometry_valid": geometry_details["valid"],
            }
        else:
            selected = confidence_steering if self.pipeline.startswith("confidence") else baseline
        if selected is None:
            self.filter.reset()
            self.rate_limiter.reset()
            return LiveSteeringResult(timestamp, raw_mask, track if self.pipeline not in {"geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"} else {}, baseline, confidence_steering,
                                      None, None, None, confidence_details, inference_ms,
                                      detection_ms, confidence_ms, 0.0, 0.0,
                                      geometry_details.get("invalid_reason") if geometry_details else "invalid_or_insufficient_perception",
                                      geometry, geometry_details, self.pipeline)

        filtered = selected
        filter_ms = 0.0
        if self.pipeline.endswith("filter"):
            started = time.perf_counter()
            filtered = self._limit(self.filter.update(selected))
            filter_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        rate_limited = self._limit(self.rate_limiter.update(filtered, timestamp))
        rate_limit_ms = (time.perf_counter() - started) * 1000.0
        reason = None if rate_limited is not None else "rate_limiter_invalid"
        return LiveSteeringResult(timestamp, raw_mask, track if self.pipeline not in {"geometry_v2", "geometry_v2_1", "geometry_v2_2", "geometry_v2_3", "geometry_v2_4"} else {}, baseline, confidence_steering,
                                  filtered, rate_limited, rate_limited, confidence_details,
                                  inference_ms, detection_ms, confidence_ms, filter_ms,
                                  rate_limit_ms, reason, geometry, geometry_details, self.pipeline)
