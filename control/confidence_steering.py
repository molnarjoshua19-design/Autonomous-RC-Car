"""Confidence-weighted proportional steering, compatible with SteeringFilter."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from control.steering_controller import SteeringController
from control.steering_confidence_v1 import ROWS, SpatialConfidenceEstimatorV1
from control.steering_confidence_v2 import TemporalConfidenceEstimatorV2


class ConfidenceSteeringController:
    """Apply detector-row confidence to the existing controller weights."""

    def __init__(self, kp: float = 0.8, weights: Mapping[str, float] | None = None,
                 confidence_estimator: SpatialConfidenceEstimatorV1 | TemporalConfidenceEstimatorV2 | None = None,
                 minimum_overall_confidence: float = 0.0, minimum_reliable_rows: int = 1) -> None:
        if not math.isfinite(kp) or kp < 0: raise ValueError("kp must be finite and non-negative")
        self.kp = float(kp)
        self.weights = dict(weights or SteeringController(kp=kp).weights)
        if set(self.weights) != set(ROWS) or any(not math.isfinite(float(v)) or float(v) < 0 for v in self.weights.values()):
            raise ValueError("weights must contain non-negative near, middle, and far values")
        if not 0 <= minimum_overall_confidence <= 1: raise ValueError("minimum_overall_confidence must be in [0, 1]")
        if not isinstance(minimum_reliable_rows, int) or minimum_reliable_rows < 0 or minimum_reliable_rows > len(ROWS):
            raise ValueError("minimum_reliable_rows must be between 0 and 3")
        self.confidence_estimator = confidence_estimator or SpatialConfidenceEstimatorV1()
        self.minimum_overall_confidence = float(minimum_overall_confidence)
        self.minimum_reliable_rows = minimum_reliable_rows

    def reset(self) -> None:
        self.confidence_estimator.reset()

    def calculate(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None,
                  confidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
        diagnostics = dict(confidence) if confidence is not None else (
            self.confidence_estimator.estimate(track_data, timestamp) if isinstance(self.confidence_estimator, TemporalConfidenceEstimatorV2)
            else self.confidence_estimator.estimate(track_data))
        center_errors: dict[str, float | None] = {row: None for row in ROWS}
        confidence_values: dict[str, float] = {}
        effective_weights = {row: 0.0 for row in ROWS}
        reliable_rows = 0
        weighted_sum = 0.0
        for row in ROWS:
            data = (track_data or {}).get(row)
            value = diagnostics.get(row, {}).get("confidence", 0.0)
            try: score = float(value)
            except (TypeError, ValueError): score = 0.0
            score = float(np.clip(score, 0.0, 1.0))
            confidence_values[row] = score
            if isinstance(data, Mapping):
                try: error = float(data["error"])
                except (KeyError, TypeError, ValueError): error = math.nan
                if math.isfinite(error):
                    center_errors[row] = error
                    effective_weights[row] = float(self.weights[row]) * score
                    weighted_sum += effective_weights[row] * error
                    if score > 0: reliable_rows += 1
        total_weight = sum(self.weights.values())
        effective_total = sum(effective_weights.values())
        overall = sum(self.weights[row] * confidence_values[row] for row in ROWS) / total_weight if total_weight else 0.0
        valid = effective_total > 0 and reliable_rows >= self.minimum_reliable_rows and overall >= self.minimum_overall_confidence
        steering = float(np.clip(self.kp * weighted_sum / effective_total, -1.0, 1.0)) if valid else None
        normalized = {row: effective_weights[row] / effective_total if effective_total else 0.0 for row in ROWS}
        return {"steering": steering, "valid": valid, "overall_confidence": float(np.clip(overall, 0.0, 1.0)),
                "confidence": confidence_values, "confidence_diagnostics": diagnostics, "original_weights": dict(self.weights),
                "effective_weights": effective_weights, "effective_normalized_weights": normalized,
                "center_errors": center_errors, "reliable_row_count": reliable_rows,
                "insufficient_reliable_information": not valid}

    def calculate_steering(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None) -> float | None:
        return self.calculate(track_data, timestamp)["steering"]


ConfidenceWeightedSteeringController = ConfidenceSteeringController

