"""Latest-frame camera input for USB, Linux video devices, RTSP, and videos."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    frame: np.ndarray
    sequence: int
    capture_time: float
    source_time: float | None


class LiveCamera:
    """Capture into a one-frame latest-value buffer.

    Live sources use a reader thread so slow inference never creates an old
    frame queue.  Recorded files can be consumed synchronously with
    ``read_next`` for deterministic dry-run evaluation.
    """

    def __init__(self, source: int | str | Path, width: int = 320,
                 height: int = 240, fps: float | None = None,
                 latest_only: bool = True) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("camera width and height must be positive")
        if fps is not None and fps <= 0:
            raise ValueError("camera fps must be positive")
        self.source = source
        self.width, self.height, self.requested_fps = int(width), int(height), fps
        self.latest_only = bool(latest_only)
        self.capture: cv2.VideoCapture | None = None
        self._latest: CameraFrame | None = None
        self._sequence = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._last_hash: bytes | None = None
        self._same_frame_count = 0
        self.source_fps: float | None = None
        self.source_frame_count: int | None = None

    @property
    def is_file(self) -> bool:
        return isinstance(self.source, (str, Path)) and Path(str(self.source)).is_file()

    def _open(self) -> None:
        source: Any = str(self.source) if isinstance(self.source, Path) else self.source
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open camera/video source: {self.source}")
        if self.width and self.height:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.requested_fps is not None:
            self.capture.set(cv2.CAP_PROP_FPS, self.requested_fps)
        fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.source_fps = fps if np.isfinite(fps) and fps > 0 else self.requested_fps
        count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.source_frame_count = count if count > 0 else None

    def start(self) -> None:
        if self.capture is not None:
            return
        self._open()
        if not self.is_file:
            self._thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
            self._thread.start()

    def _reader(self) -> None:
        assert self.capture is not None
        while not self._stop.is_set():
            ok, frame = self.capture.read()
            captured = time.monotonic()
            if not ok or frame is None:
                self._error = "camera_read_failed_or_disconnected"
                break
            self._publish(frame, captured, None)

    def _publish(self, frame: np.ndarray, captured: float, source_time: float | None) -> CameraFrame:
        resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        digest = resized.tobytes()
        if digest == self._last_hash:
            self._same_frame_count += 1
        else:
            self._same_frame_count = 0
            self._last_hash = digest
        packet = CameraFrame(resized, self._sequence, captured, source_time)
        self._sequence += 1
        with self._lock:
            self._latest = packet
        return packet

    def read_next(self) -> CameraFrame | None:
        """Read the next recorded frame; intended for deterministic dry runs."""
        if not self.is_file:
            raise RuntimeError("read_next is only available for recorded files")
        if self.capture is None:
            self.start()
        assert self.capture is not None
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self._error = "end_of_recording_or_read_failure"
            return None
        source_time = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not np.isfinite(source_time) or source_time < 0:
            source_time = None
        return self._publish(frame, time.monotonic(), source_time)

    def latest(self, after_sequence: int = -1) -> CameraFrame | None:
        with self._lock:
            packet = self._latest
        return packet if packet is not None and packet.sequence > after_sequence else None

    def frame_age(self, now: float | None = None) -> float | None:
        packet = self.latest()
        if packet is None:
            return None
        return max(0.0, (time.monotonic() if now is None else now) - packet.capture_time)

    def is_stale(self, timeout: float, now: float | None = None) -> bool:
        age = self.frame_age(now)
        return age is None or age > timeout

    @property
    def frozen(self) -> bool:
        return self._same_frame_count >= 5

    @property
    def error(self) -> str | None:
        return self._error

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()
        self.capture = None
