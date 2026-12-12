"""Causal, stateful temporal filters for normalized steering commands."""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Optional


def _valid(value: object) -> Optional[float]:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


class SteeringFilter:
    """Small common interface used by all filters."""

    def reset(self) -> None:
        raise NotImplementedError

    def update(self, steering: object) -> Optional[float]:
        raise NotImplementedError


class UnfilteredSteeringFilter(SteeringFilter):
    def reset(self) -> None:
        return None

    def update(self, steering: object) -> Optional[float]:
        value = _valid(steering)
        return None if value is None else _clamp(value)


class MovingAverageSteeringFilter(SteeringFilter):
    def __init__(self, window_size: int = 5) -> None:
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self.window_size = window_size
        self._history: deque[float] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._history.clear()

    def update(self, steering: object) -> Optional[float]:
        value = _valid(steering)
        if value is None:
            self.reset()
            return None
        self._history.append(_clamp(value))
        return _clamp(sum(self._history) / len(self._history))


class ExponentialMovingAverageSteeringFilter(SteeringFilter):
    def __init__(self, alpha: float = 0.35) -> None:
        if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be finite and in (0, 1]")
        self.alpha = float(alpha)
        self._value: Optional[float] = None

    def reset(self) -> None:
        self._value = None

    def update(self, steering: object) -> Optional[float]:
        value = _valid(steering)
        if value is None:
            self.reset()
            return None
        value = _clamp(value)
        self._value = value if self._value is None else self.alpha * value + (1.0 - self.alpha) * self._value
        return _clamp(self._value)


class CausalMedianSteeringFilter(SteeringFilter):
    def __init__(self, window_size: int = 5) -> None:
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self.window_size = window_size
        self._history: deque[float] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._history.clear()

    def update(self, steering: object) -> Optional[float]:
        value = _valid(steering)
        if value is None:
            self.reset()
            return None
        self._history.append(_clamp(value))
        return _clamp(float(median(self._history)))


class MedianEMASteeringFilter(SteeringFilter):
    def __init__(self, window_size: int = 3, alpha: float = 0.35) -> None:
        self.median_filter = CausalMedianSteeringFilter(window_size)
        self.ema_filter = ExponentialMovingAverageSteeringFilter(alpha)

    @property
    def window_size(self) -> int:
        return self.median_filter.window_size

    @property
    def alpha(self) -> float:
        return self.ema_filter.alpha

    def reset(self) -> None:
        self.median_filter.reset()
        self.ema_filter.reset()

    def update(self, steering: object) -> Optional[float]:
        value = self.median_filter.update(steering)
        return self.ema_filter.update(value)


# Short aliases make the classes convenient in ROS nodes and notebooks.
UnfilteredFilter = UnfilteredSteeringFilter
MovingAverageFilter = MovingAverageSteeringFilter
EMAFilter = ExponentialMovingAverageSteeringFilter
MedianFilter = CausalMedianSteeringFilter
MedianEMAFilter = MedianEMASteeringFilter

