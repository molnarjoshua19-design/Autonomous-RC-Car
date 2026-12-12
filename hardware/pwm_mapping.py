"""Normalized steering to RC PWM conversion."""

from __future__ import annotations

import math


class SteeringPWMMapper:
    PROFILES = {
        "original": (1000, 1500, 2000),
        "partner": (1300, 1500, 1700),
        # Final lane-following calibration.  Keep the earlier profiles above
        # available for bench comparisons and historical log reproduction.
        "final": (1050, 1500, 1950),
    }

    @classmethod
    def from_profile(cls, name: str, *, reversed: bool = False,
                     max_normalized_magnitude: float = 1.0) -> "SteeringPWMMapper":
        try:
            minimum, trim, maximum = cls.PROFILES[name]
        except KeyError as exc:
            raise ValueError(f"unknown steering calibration profile: {name}") from exc
        return cls(minimum, trim, maximum, reversed=reversed,
                   max_normalized_magnitude=max_normalized_magnitude)

    def __init__(self, minimum_pwm: int = 1100, trim_pwm: int = 1500,
                 maximum_pwm: int = 1900, *, reversed: bool = False,
                 max_normalized_magnitude: float = 0.35) -> None:
        if not (0 < minimum_pwm < trim_pwm < maximum_pwm):
            raise ValueError("PWM endpoints must satisfy minimum < trim < maximum")
        if not math.isfinite(float(max_normalized_magnitude)) or not 0 < max_normalized_magnitude <= 1:
            raise ValueError("max_normalized_magnitude must be in (0, 1]")
        self.minimum_pwm = int(minimum_pwm); self.trim_pwm = int(trim_pwm); self.maximum_pwm = int(maximum_pwm)
        self.reversed = bool(reversed); self.max_normalized_magnitude = float(max_normalized_magnitude)

    def to_pwm(self, normalized: float) -> int:
        value = float(normalized)
        if not math.isfinite(value): raise ValueError("normalized steering must be finite")
        value = max(-self.max_normalized_magnitude, min(self.max_normalized_magnitude, value))
        if self.reversed: value = -value
        if value >= 0:
            span = self.maximum_pwm - self.trim_pwm
            pwm = self.trim_pwm + value * span
        else:
            span = self.trim_pwm - self.minimum_pwm
            pwm = self.trim_pwm + value * span
        return int(round(max(self.minimum_pwm, min(self.maximum_pwm, pwm))))

    def from_pwm(self, pwm: int) -> float:
        value = float(pwm)
        if not math.isfinite(value): raise ValueError("PWM must be finite")
        value = max(self.minimum_pwm, min(self.maximum_pwm, value))
        if value >= self.trim_pwm:
            normalized = (value - self.trim_pwm) / (self.maximum_pwm - self.trim_pwm)
        else:
            normalized = (value - self.trim_pwm) / (self.trim_pwm - self.minimum_pwm)
        return -normalized if self.reversed else normalized

