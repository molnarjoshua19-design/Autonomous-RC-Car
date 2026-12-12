"""Recoverable, clipping-aware confidence for Track Detection V3.

V3 keeps the detector measurements unchanged and only estimates how much each
row should contribute to steering.  It is deliberately permissive: a valid
row remains usable in LOW confidence, while LOST is reserved for complete
track loss.  This preserves steering availability and makes confidence a
diagnostic/weighting signal rather than a second detector.

The temporal residual is measured against the robust displacement shared by
the rows available in the current frame.  Thus a coherent sharp turn is
accepted, while one row moving independently receives a soft penalty.  The
confidence state is an EMA of the combined spatial/temporal confidence:

    c_ema[t] = alpha*c_raw[t] + (1-alpha)*c_ema[t-1]

No future samples are used and all histories are bounded to the three rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from control.steering_confidence_v1 import ROWS, SpatialConfidenceEstimatorV1, SpatialConfidenceParameters, _number


@dataclass(frozen=True)
class ConfidenceV3Parameters:
    expected_widths: Mapping[str, float] | None = None
    width_sigmas: Mapping[str, float] | None = None
    displacement_sigma_px_per_second: Mapping[str, float] | None = None
    width_change_sigma_px_per_second: Mapping[str, float] | None = None
    confidence_ema_alpha: float = 0.5
    moderate_threshold: float = 0.40
    high_threshold: float = 0.75
    clipping_factors: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.expected_widths is None:
            object.__setattr__(self, "expected_widths", {"near": 110.0, "middle": 90.0, "far": 65.0})
        if self.width_sigmas is None:
            object.__setattr__(self, "width_sigmas", {"near": 55.0, "middle": 48.0, "far": 40.0})
        if self.displacement_sigma_px_per_second is None:
            object.__setattr__(self, "displacement_sigma_px_per_second", {"near": 130.0, "middle": 155.0, "far": 190.0})
        if self.width_change_sigma_px_per_second is None:
            object.__setattr__(self, "width_change_sigma_px_per_second", {"near": 120.0, "middle": 110.0, "far": 100.0})
        if self.clipping_factors is None:
            object.__setattr__(self, "clipping_factors", {"none": 1.0, "one": 0.85, "both": 0.70})
        if not 0.0 < self.confidence_ema_alpha <= 1.0:
            raise ValueError("confidence_ema_alpha must be in (0, 1]")
        if not 0.0 <= self.moderate_threshold < self.high_threshold <= 1.0:
            raise ValueError("confidence state thresholds must be ordered in [0, 1]")


class ConfidenceEstimatorV3(SpatialConfidenceEstimatorV1):
    """Clipping-aware spatial confidence with coherent adaptive temporal motion."""

    def __init__(self, image_width: float = 320.0, fps: float = 30.0,
                 parameters: ConfidenceV3Parameters | None = None) -> None:
        params = parameters or ConfidenceV3Parameters()
        spatial = SpatialConfidenceParameters(
            expected_widths=params.expected_widths,
            width_sigmas=params.width_sigmas,
            geometry_sigma_px=75.0,
            ambiguity_scale=0.10,
            minimum_width_px=5.0,
        )
        super().__init__(image_width=image_width, parameters=spatial)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.v3_parameters = params
        self._history: dict[str, dict[str, float]] = {}
        self._ema: dict[str, float] = {}

    def reset(self) -> None:
        self._history.clear()
        self._ema.clear()

    def _clip_factor(self, data: Mapping[str, Any]) -> float:
        left = bool(data.get("left_clipped", False)); right = bool(data.get("right_clipped", False))
        key = "both" if left and right else "one" if left or right else "none"
        return float(self.v3_parameters.clipping_factors[key])

    def estimate(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None) -> dict[str, dict[str, Any]]:
        track_data = track_data or {}
        if not any(track_data.get(row) is not None for row in ROWS):
            self.reset()
            return {row: {"row": row, "confidence": 0.0, "spatial_confidence": 0.0,
                          "temporal_confidence": 0.0, "state": "LOST", "factors": {},
                          "missing_indicators": ["measurement_missing"], "reasons": ["track_loss"]}
                    for row in ROWS}

        spatial = super().estimate(track_data)
        current_centers = {row: _number((track_data.get(row) or {}).get("center")) for row in ROWS}
        prior_centers = {row: self._history[row]["center"] for row in ROWS if row in self._history}
        deltas = [current_centers[row] - prior_centers[row] for row in ROWS
                  if current_centers[row] is not None and row in prior_centers]
        shared_delta = float(np.median(deltas)) if deltas else 0.0
        result: dict[str, dict[str, Any]] = {}
        for row in ROWS:
            item = dict(spatial[row]); data = track_data.get(row); reasons = list(item.get("reasons", []))
            raw_spatial = float(item.get("confidence", 0.0))
            item["spatial_confidence"] = raw_spatial
            item.setdefault("factors", {})["clipping"] = self._clip_factor(data) if data is not None else 0.0
            item["factors"]["spatial"] = raw_spatial
            previous = self._history.get(row)
            if data is None or raw_spatial <= 0.0:
                temporal = 0.0
                reasons.append("measurement_missing" if data is None else "spatial_measurement_invalid")
            elif previous is None:
                temporal = 1.0
                reasons.append("temporal_history_initializing")
            else:
                elapsed = max(1e-3, (timestamp - previous["timestamp"]) if timestamp is not None else 1.0 / self.fps)
                center = _number(data.get("center")); width = _number(data.get("width"))
                displacement = (center - previous["center"]) if center is not None else 0.0
                residual = abs(displacement - shared_delta)
                sigma = max(1e-3, float(self.v3_parameters.displacement_sigma_px_per_second[row]) * elapsed)
                width_sigma = max(1e-3, float(self.v3_parameters.width_change_sigma_px_per_second[row]) * elapsed)
                width_change = abs(width - previous["width"]) if width is not None else 0.0
                displacement_factor = math.exp(-0.5 * (residual / sigma) ** 2)
                width_factor = math.exp(-0.5 * (width_change / width_sigma) ** 2)
                temporal = math.sqrt(displacement_factor * width_factor)
                item["displacement_px"] = abs(displacement); item["coherent_displacement_px"] = shared_delta
                item["displacement_residual_px"] = residual; item["width_change_px"] = width_change; item["elapsed_seconds"] = elapsed
                item["factors"].update({"displacement": displacement_factor, "width_change": width_factor, "coherence": displacement_factor})
                if residual > sigma: reasons.append("non_coherent_temporal_motion")
            # V1's spatial confidence already includes the calibrated clipping
            # factor; retain it once and add only the V3 temporal term here.
            combined = float(np.clip(raw_spatial * temporal, 0.0, 1.0))
            previous_ema = self._ema.get(row)
            smoothed = combined if previous_ema is None else self.v3_parameters.confidence_ema_alpha * combined + (1.0 - self.v3_parameters.confidence_ema_alpha) * previous_ema
            self._ema[row] = float(np.clip(smoothed, 0.0, 1.0))
            state = "HIGH" if smoothed >= self.v3_parameters.high_threshold else "MODERATE" if smoothed >= self.v3_parameters.moderate_threshold else "LOW"
            item["raw_combined_confidence"] = combined; item["temporal_confidence"] = float(np.clip(temporal, 0.0, 1.0)); item["confidence"] = float(np.clip(smoothed, 0.0, 1.0)); item["state"] = state; item["reasons"] = reasons
            if data is not None and _number(data.get("center")) is not None and _number(data.get("width")) is not None:
                self._history[row] = {"center": float(data["center"]), "width": float(data["width"]), "timestamp": float(timestamp) if timestamp is not None else (previous or {}).get("timestamp", 0.0) + 1.0 / self.fps}
            result[row] = item
        return result

    def calculate_confidence(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None) -> dict[str, dict[str, Any]]:
        return self.estimate(track_data, timestamp)


SpatialTemporalConfidenceV3 = ConfidenceEstimatorV3
