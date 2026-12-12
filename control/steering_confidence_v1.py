"""Causal spatial confidence for Track Detection V3 measurements.

The estimator deliberately consumes the detector's public row dictionaries and
does not infer hidden segmentation information.  A row confidence is the
geometric mean of available soft factors; invalid rows are always zero.

For a row r, the initial model is:

    C_r = validity * clipping * region * ambiguity * width * geometry

The factors are in [0, 1].  Missing factors are reported and omitted from the
geometric-mean denominator instead of being silently treated as good or bad.
Widths are row-specific because perspective makes near rows wider than far
rows.  Geometry is a soft consistency cue: curves are not rejected merely
because their centers differ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


ROWS = ("near", "middle", "far")


@dataclass(frozen=True)
class SpatialConfidenceParameters:
    expected_widths: Mapping[str, float] = None  # type: ignore[assignment]
    width_sigmas: Mapping[str, float] = None  # type: ignore[assignment]
    geometry_sigma_px: float = 55.0
    ambiguity_scale: float = 0.18
    minimum_width_px: float = 5.0

    def __post_init__(self) -> None:
        if self.expected_widths is None:
            object.__setattr__(self, "expected_widths", {"near": 110.0, "middle": 90.0, "far": 65.0})
        if self.width_sigmas is None:
            object.__setattr__(self, "width_sigmas", {"near": 48.0, "middle": 40.0, "far": 32.0})
        if self.geometry_sigma_px <= 0 or self.ambiguity_scale < 0 or self.minimum_width_px < 0:
            raise ValueError("confidence scales must be non-negative and geometry_sigma_px must be positive")


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _clip_factor(data: Mapping[str, Any]) -> float | None:
    left = data.get("left_clipped")
    right = data.get("right_clipped")
    if not isinstance(left, (bool, np.bool_)) or not isinstance(right, (bool, np.bool_)):
        return None
    if left and right:
        return 0.70
    if left or right:
        return 0.85
    return 1.00


class SpatialConfidenceEstimatorV1:
    """Estimate independent spatial confidence for near/middle/far rows."""

    def __init__(self, image_width: float = 320.0, parameters: SpatialConfidenceParameters | None = None) -> None:
        if not math.isfinite(image_width) or image_width <= 0:
            raise ValueError("image_width must be positive and finite")
        self.image_width = float(image_width)
        self.parameters = parameters or SpatialConfidenceParameters()

    def reset(self) -> None:
        """Provided for a common V1/V2 integration interface."""

    def estimate_row(self, name: str, data: Mapping[str, Any] | None, track_data: Mapping[str, Any] | None = None) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {"row": name, "validity": 0.0, "factors": {}, "missing_indicators": [], "reasons": []}
        if data is None:
            diagnostics["reasons"].append("measurement_missing")
            diagnostics["confidence"] = 0.0
            return diagnostics
        required = ("center", "error", "width", "left", "right")
        missing = [key for key in required if _number(data.get(key)) is None]
        if missing:
            diagnostics["missing_indicators"].extend(missing)
            diagnostics["reasons"].append("invalid_measurement")
            diagnostics["confidence"] = 0.0
            return diagnostics
        center = _number(data["center"]); width = _number(data["width"]); left = _number(data["left"]); right = _number(data["right"])
        valid = bool(0 <= left <= right < self.image_width and width >= self.parameters.minimum_width_px and 0 <= center < self.image_width)
        diagnostics["validity"] = 1.0 if valid else 0.0
        if not valid:
            diagnostics["reasons"].append("measurement_out_of_bounds")
            diagnostics["confidence"] = 0.0
            return diagnostics
        factors: dict[str, float] = {"validity": 1.0}
        clip = _clip_factor(data)
        if clip is None:
            diagnostics["missing_indicators"].append("boundary_clipping")
        else:
            factors["clipping"] = clip
        segment_count = data.get("segment_count")
        if isinstance(segment_count, (int, float)) and math.isfinite(float(segment_count)) and segment_count >= 1:
            # Multiple regions are not errors.  This gently discounts ambiguity
            # while allowing the selected segment to retain useful confidence.
            factors["region_count"] = 1.0
            factors["ambiguity"] = 1.0 / (1.0 + self.parameters.ambiguity_scale * max(0.0, float(segment_count) - 1.0))
            if segment_count > 1: diagnostics["reasons"].append("multiple_plausible_regions")
        else:
            diagnostics["missing_indicators"].append("segment_count")
        expected = float(self.parameters.expected_widths.get(name, width))
        sigma = max(float(self.parameters.width_sigmas.get(name, expected)), 1e-6)
        factors["width"] = math.exp(-0.5 * ((width - expected) / sigma) ** 2)
        if track_data is not None:
            neighboring = [_number(track_data.get(row, {}).get("center")) for row in ROWS if row != name and isinstance(track_data.get(row), Mapping)]
            neighboring = [value for value in neighboring if value is not None]
            if neighboring:
                distance = min(abs(center - other) for other in neighboring)
                factors["geometric_consistency"] = math.exp(-0.5 * (distance / self.parameters.geometry_sigma_px) ** 2)
            else:
                diagnostics["missing_indicators"].append("geometric_consistency")
        else:
            diagnostics["missing_indicators"].append("geometric_consistency")
        diagnostics["factors"] = factors
        values = [value for value in factors.values() if value > 0 and math.isfinite(value)]
        confidence = float(np.prod(values) ** (1.0 / len(values))) if values else 0.0
        diagnostics["confidence"] = float(np.clip(confidence, 0.0, 1.0))
        if diagnostics["missing_indicators"]:
            diagnostics["reasons"].append("indicators_unavailable")
        return diagnostics

    def estimate(self, track_data: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
        track_data = track_data or {}
        return {row: self.estimate_row(row, track_data.get(row), track_data) for row in ROWS}

    def calculate_confidence(self, track_data: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
        return self.estimate(track_data)


SpatialConfidenceV1 = SpatialConfidenceEstimatorV1

