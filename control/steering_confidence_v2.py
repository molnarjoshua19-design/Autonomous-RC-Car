"""Causal spatial plus temporal confidence for Track Detection V3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from control.steering_confidence_v1 import ROWS, SpatialConfidenceEstimatorV1, SpatialConfidenceParameters, _number


@dataclass(frozen=True)
class TemporalConfidenceParameters:
    displacement_sigma_px_per_second: Mapping[str, float] | None = None
    width_change_sigma_px_per_second: Mapping[str, float] | None = None
    stale_seconds: float = 0.50
    trust_threshold: float = 0.35
    recovery_frames: int = 3
    recovery_multiplier: float = 2.5

    def __post_init__(self) -> None:
        if self.displacement_sigma_px_per_second is None:
            object.__setattr__(self, "displacement_sigma_px_per_second", {"near": 80.0, "middle": 105.0, "far": 145.0})
        if self.width_change_sigma_px_per_second is None:
            object.__setattr__(self, "width_change_sigma_px_per_second", {"near": 80.0, "middle": 70.0, "far": 60.0})
        if self.stale_seconds <= 0 or self.trust_threshold < 0 or self.recovery_frames < 1 or self.recovery_multiplier < 1:
            raise ValueError("invalid temporal confidence parameters")


class TemporalConfidenceEstimatorV2(SpatialConfidenceEstimatorV1):
    """Spatial confidence with row-specific, recoverable temporal penalties."""

    def __init__(self, image_width: float = 320.0, parameters: SpatialConfidenceParameters | None = None,
                 temporal_parameters: TemporalConfidenceParameters | None = None, fps: float = 30.0) -> None:
        super().__init__(image_width, parameters)
        if not math.isfinite(fps) or fps <= 0: raise ValueError("fps must be positive and finite")
        self.fps = float(fps)
        self.temporal_parameters = temporal_parameters or TemporalConfidenceParameters()
        self._history: dict[str, dict[str, float]] = {}

    def reset(self) -> None:
        self._history.clear()

    def _elapsed(self, timestamp: float | None, previous: Mapping[str, float]) -> float:
        if timestamp is not None and previous.get("timestamp") is not None:
            return max(1e-6, timestamp - previous["timestamp"])
        return 1.0 / self.fps

    def estimate(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None) -> dict[str, dict[str, Any]]:
        track_data = track_data or {}
        if not any(track_data.get(row) is not None for row in ROWS):
            self.reset()
            return {row: {"row": row, "confidence": 0.0, "spatial_confidence": 0.0, "temporal_confidence": 0.0,
                          "factors": {}, "missing_indicators": ["measurement_missing"], "reasons": ["track_loss"]} for row in ROWS}
        spatial = super().estimate(track_data)
        result: dict[str, dict[str, Any]] = {}
        for row in ROWS:
            item = dict(spatial[row]); data = track_data.get(row); previous = self._history.get(row)
            temporal_factors: dict[str, float] = {}; reasons = list(item.get("reasons", [])); elapsed = self._elapsed(timestamp, previous or {}) if previous else 1.0 / self.fps
            temporal = 1.0
            if data is None or item["confidence"] <= 0:
                temporal = 0.0; reasons.append("no_temporally_usable_measurement")
            elif previous is None:
                item.setdefault("missing_indicators", []).append("temporal_reference")
                reasons.append("temporal_history_initializing")
            else:
                center = _number(data.get("center")); width = _number(data.get("width"));
                displacement = abs(center - previous["center"]) if center is not None else math.inf
                width_change = abs(width - previous["width"]) if width is not None else math.inf
                disp_sigma = max(float(self.temporal_parameters.displacement_sigma_px_per_second[row]) * elapsed, 1e-6)
                width_sigma = max(float(self.temporal_parameters.width_change_sigma_px_per_second[row]) * elapsed, 1e-6)
                temporal_factors["displacement"] = math.exp(-0.5 * (displacement / disp_sigma) ** 2)
                temporal_factors["width_change"] = math.exp(-0.5 * (width_change / width_sigma) ** 2)
                temporal = math.sqrt(temporal_factors["displacement"] * temporal_factors["width_change"])
                item["displacement_px"] = displacement; item["width_change_px"] = width_change; item["elapsed_seconds"] = elapsed
                if temporal < 0.7: reasons.append("rapid_temporal_change")
                if temporal < 0.35: reasons.append("temporal_consistency_reduced")
            item["spatial_confidence"] = float(item["confidence"])
            item["temporal_confidence"] = float(max(0.0, min(1.0, temporal)))
            item["temporal_factors"] = temporal_factors
            item["confidence"] = float(max(0.0, min(1.0, item["spatial_confidence"] * item["temporal_confidence"])))
            item["reasons"] = reasons
            # Only trusted samples become the reference.  A bounded recovery
            # counter accepts sustained changes, avoiding permanent rejection.
            if data is not None and item["spatial_confidence"] > 0:
                trusted = item["confidence"] >= self.temporal_parameters.trust_threshold
                recovery = int((previous or {}).get("recovery", 0))
                if not trusted: recovery += 1
                else: recovery = 0
                if recovery >= self.temporal_parameters.recovery_frames:
                    trusted = True; recovery = 0; reasons.append("temporal_reacquisition")
                if trusted:
                    self._history[row] = {"center": float(data["center"]), "width": float(data["width"]),
                                          "timestamp": float(timestamp) if timestamp is not None else (previous or {}).get("timestamp", 0.0) + elapsed,
                                          "recovery": float(recovery)}
                elif previous is not None:
                    previous = dict(previous); previous["recovery"] = float(recovery); self._history[row] = previous
            elif data is None:
                self._history.pop(row, None)
            result[row] = item
        return result

    def calculate_confidence(self, track_data: Mapping[str, Any] | None, timestamp: float | None = None) -> dict[str, dict[str, Any]]:
        return self.estimate(track_data, timestamp)


SpatialTemporalConfidenceV2 = TemporalConfidenceEstimatorV2

