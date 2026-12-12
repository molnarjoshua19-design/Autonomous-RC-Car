"""Causal steering slew-rate limiting for normalized commands."""

from __future__ import annotations

import math
from typing import Optional


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


class SteeringRateLimiter:
    """Limit command slope using causal elapsed timestamps.

    The first valid command initializes the output. Invalid commands return
    ``None`` and reset state. Long gaps are bounded by ``max_dt`` so a stale
    command cannot silently create an unrestricted recovery jump.
    """

    def __init__(self, max_rate: float | None = 3.0, *, max_dt: float = 0.25) -> None:
        if max_rate is not None and (isinstance(max_rate, bool) or not math.isfinite(float(max_rate)) or float(max_rate) < 0):
            raise ValueError("max_rate must be non-negative or None for unlimited")
        if isinstance(max_dt, bool) or not math.isfinite(float(max_dt)) or float(max_dt) <= 0:
            raise ValueError("max_dt must be positive and finite")
        self.max_rate = None if max_rate is None else float(max_rate)
        self.max_dt = float(max_dt)
        self.reset()

    @property
    def unlimited(self) -> bool:
        return self.max_rate is None

    def reset(self) -> None:
        self._output: float | None = None
        self._timestamp: float | None = None
        self.last_was_limited = False
        self.last_dt: float | None = None
        self.last_reason = "reset"

    def update(self, desired: object, timestamp: object) -> Optional[float]:
        command = _finite(desired)
        now = _finite(timestamp)
        self.last_was_limited = False
        if command is None or now is None:
            self.reset()
            self.last_reason = "invalid_command_or_timestamp"
            return None
        command = _clamp(command)
        if self._output is None:
            self._output = command
            self._timestamp = now
            self.last_dt = None
            self.last_reason = "initialized"
            return command
        raw_dt = now - (self._timestamp if self._timestamp is not None else now)
        dt = min(max(raw_dt, 0.0), self.max_dt)
        self.last_dt = dt
        self._timestamp = now
        if raw_dt < 0:
            self.last_reason = "timestamp_reversed"
        elif raw_dt > self.max_dt:
            self.last_reason = "timestamp_gap_capped"
        else:
            self.last_reason = "normal"
        if self.max_rate is None:
            self._output = command
            return command
        allowed = self.max_rate * dt
        delta = command - self._output
        applied = max(-allowed, min(allowed, delta))
        self.last_was_limited = not math.isclose(applied, delta, rel_tol=0.0, abs_tol=1e-12)
        self._output = _clamp(self._output + applied)
        return self._output

