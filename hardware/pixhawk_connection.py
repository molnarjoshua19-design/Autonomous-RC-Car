"""Read-only Pixhawk/MAVLink connection and telemetry helpers."""
from __future__ import annotations

import time
import threading
import math
from collections import defaultdict
from typing import Any, Iterable

from pymavlink import mavutil

PARAMETERS = (
    "RCMAP_ROLL", "RCMAP_THROTTLE", "RC1_MIN", "RC1_TRIM", "RC1_MAX", "RC1_REVERSED",
    "RC3_MIN", "RC3_TRIM", "RC3_MAX", "RC3_REVERSED", "SERVO1_FUNCTION", "SERVO1_MIN",
    "SERVO1_TRIM", "SERVO1_MAX", "SERVO1_REVERSED", "SERVO3_FUNCTION", "SERVO3_MIN",
    "SERVO3_TRIM", "SERVO3_MAX", "SERVO3_REVERSED", "RC5_OPTION", "RC_OVERRIDE_TIME",
    "RC_OPTIONS", "MAV_GCS_SYSID", "MAV_OPTIONS", "FS_THR_ENABLE", "FS_THR_VALUE",
    "FS_GCS_ENABLE", "FS_OPTIONS",
)


class PixhawkConnection:
    def __init__(self, device: str = "/dev/ttyUSB0", baud: int = 57600,
                 heartbeat_timeout: float = 5.0, connection: Any = None,
                 gcs_system_id: int = 255, target_component: int = 1) -> None:
        self.device, self.baud = device, int(baud)
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.gcs_system_id = int(gcs_system_id)
        self.default_target_component = int(target_component)
        self.master, self.heartbeat, self.connected = connection, None, False
        self.source_system_id: int | None = None
        self.source_component_id: int | None = None
        self.last_message_time: dict[str, float] = {}
        self.message_counts: defaultdict[str, int] = defaultdict(int)
        self.last_messages: dict[str, Any] = {}
        self.monitor_started = time.monotonic()
        self._telemetry_lock = threading.RLock()
        self._message_first_time: dict[str, float] = {}
        self._message_previous_time: dict[str, float] = {}
        self._message_max_interval: defaultdict[str, float] = defaultdict(float)
        self._message_sequence: dict[tuple[int | None, int | None], int] = {}
        self._sequence_gaps: defaultdict[str, int] = defaultdict(int)
        self.telemetry_events: list[dict[str, Any]] = []
        self.receive_loop_calls = 0
        self.receive_loop_last_start: float | None = None
        self.receive_loop_max_interval = 0.0
        self.receive_loop_max_duration = 0.0
        self.receive_errors: list[dict[str, Any]] = []
        # Requests are deliberately explicit and one-shot.  This is useful for
        # diagnostics and also makes it possible to audit what the autopilot
        # acknowledged without confusing a request with received telemetry.
        self.message_interval_requests: list[dict[str, Any]] = []

    @staticmethod
    def _source_ids(message: Any) -> tuple[int | None, int | None]:
        def get(name: str) -> int | None:
            value = getattr(message, name, None)
            try:
                return int(value() if callable(value) else value)
            except (TypeError, ValueError):
                return None
        return get("get_srcSystem"), get("get_srcComponent")

    def _record_message(self, message: Any) -> Any:
        if message is None:
            return None
        name = message.get_type() if hasattr(message, "get_type") else type(message).__name__
        now = time.monotonic()
        with self._telemetry_lock:
            previous = self._message_previous_time.get(name)
            if previous is not None:
                self._message_max_interval[name] = max(self._message_max_interval[name], now - previous)
            self._message_previous_time[name] = now
            self._message_first_time.setdefault(name, now)
            self.last_messages[name] = message
            self.last_message_time[name] = now
            self.message_counts[name] += 1
            source_system, source_component = self._source_ids(message)
            sequence = self._message_sequence_number(message)
            sequence_gap = 0
            if sequence is not None:
                source_key = (source_system, source_component)
                previous_sequence = self._message_sequence.get(source_key)
                if previous_sequence is not None:
                    sequence_gap = (sequence - previous_sequence) % 256
                    if sequence_gap > 1:
                        self._sequence_gaps[f"{source_system}:{source_component}"] += sequence_gap - 1
                self._message_sequence[source_key] = sequence
            if name in {"HEARTBEAT", "RC_CHANNELS", "SERVO_OUTPUT_RAW"}:
                self.telemetry_events.append({
                    "timestamp": time.time(), "monotonic": now, "message_type": name,
                    "source_system": source_system, "source_component": source_component,
                    "sequence": sequence, "interval": None if previous is None else now - previous,
                    "sequence_gap": sequence_gap,
                })
        if name == "HEARTBEAT":
            self.heartbeat = message
            system_id, component_id = self._source_ids(message)
            if system_id is not None:
                self.source_system_id = system_id
                self.master.target_system = system_id
            if component_id is not None:
                self.source_component_id = component_id
                self.master.target_component = component_id
        return message

    @staticmethod
    def _message_sequence_number(message: Any) -> int | None:
        getter = getattr(message, "get_seq", None)
        value = getter() if callable(getter) else getattr(getattr(message, "_header", None), "seq", None)
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def connect(self) -> dict[str, Any]:
        if self.master is None:
            self.master = mavutil.mavlink_connection(
                self.device, baud=self.baud, source_system=self.gcs_system_id)
        heartbeat = self.master.wait_heartbeat(timeout=self.heartbeat_timeout)
        if heartbeat is None:
            raise TimeoutError(f"No MAVLink heartbeat from {self.device}")
        self.connected = True
        self.heartbeat = heartbeat
        self._record_message(heartbeat) if hasattr(heartbeat, "get_type") else None
        if self.source_system_id is None:
            self.source_system_id, self.source_component_id = self._source_ids(heartbeat)
        if not getattr(self.master, "target_component", None):
            self.master.target_component = self.default_target_component
        info = self.status()
        if not info["is_ardurover"]:
            self.close()
            raise RuntimeError(f"Incompatible firmware/vehicle: {info}")
        return info

    def poll(self, timeout: float = 0.1) -> Any:
        if not self.master:
            return None
        message = self.master.recv_match(blocking=timeout > 0, timeout=timeout) if timeout else self.master.recv_match(blocking=False)
        return self._record_message(message)

    def poll_available(self, max_messages: int = 256, timeout: float = 0.0) -> int:
        """Process currently available MAVLink messages without starving input.

        A bounded drain prevents a busy serial stream from monopolizing the
        steering loop.  ``timeout`` is used only for the first receive, so the
        caller can wait briefly for telemetry and then drain the backlog
        without blocking keyboard handling or the watchdog.
        """
        if max_messages <= 0:
            raise ValueError('max_messages must be positive')
        started = time.monotonic()
        with self._telemetry_lock:
            if self.receive_loop_last_start is not None:
                self.receive_loop_max_interval = max(self.receive_loop_max_interval, started - self.receive_loop_last_start)
            self.receive_loop_last_start = started
            self.receive_loop_calls += 1
        try:
            count = 0
            first = self.poll(max(0.0, timeout))
            if first is not None:
                count = 1
            while count < max_messages:
                message = self.poll(0.0)
                if message is None:
                    break
                count += 1
            return count
        finally:
            with self._telemetry_lock:
                self.receive_loop_max_duration = max(self.receive_loop_max_duration, time.monotonic() - started)

    def request_message_interval(self, message_id: int, frequency_hz: float, ack_timeout: float = .75) -> dict[str, Any]:
        if not self.master or not self.connected:
            raise RuntimeError("not connected")
        if frequency_hz <= 0 or not math.isfinite(frequency_hz):
            raise ValueError("frequency_hz must be positive")
        interval_us = int(round(1_000_000.0 / float(frequency_hz)))
        if interval_us <= 0:
            raise ValueError("frequency_hz produces an invalid interval")
        system = self.source_system_id or getattr(self.master, "target_system", 0)
        component = self.source_component_id or getattr(self.master, "target_component", 0)
        command = getattr(mavutil.mavlink, "MAV_CMD_SET_MESSAGE_INTERVAL", 511)
        self.master.mav.command_long_send(system, component, command, 0, int(message_id), interval_us, 0, 0, 0, 0, 0)
        ack = self.master.recv_match(type="COMMAND_ACK", blocking=True, timeout=ack_timeout)
        if ack is not None and getattr(ack, "command", None) == command:
            result = getattr(ack, "result", None)
            accepted = result in {getattr(mavutil.mavlink, "MAV_RESULT_ACCEPTED", 0), getattr(mavutil.mavlink, "MAV_RESULT_IN_PROGRESS", 5)}
            response = {"requested": True, "message_id": int(message_id), "frequency_hz": float(frequency_hz), "interval_us": interval_us, "ack": True, "accepted": accepted, "result": result}
        else:
            # No legacy stream fallback: it can change unrelated streams and
            # does not prove that this message ID was configured.
            response = {"requested": True, "message_id": int(message_id), "frequency_hz": float(frequency_hz), "interval_us": interval_us, "ack": False, "accepted": None, "result": None}
        self.message_interval_requests.append(response)
        return response

    def request_telemetry_streams(self, heartbeat_hz: float | None = 1.0,
                                  rc_channels_hz: float | None = 5.0,
                                  servo_output_raw_hz: float | None = 5.0) -> dict[str, Any]:
        """Make one-shot SET_MESSAGE_INTERVAL requests for selected streams.

        Passing ``None`` leaves that stream untouched.  Callers must opt in;
        passive diagnostics never call this method.
        """
        ids = {"HEARTBEAT": getattr(mavutil.mavlink, "MAVLINK_MSG_ID_HEARTBEAT", 0),
               "RC_CHANNELS": getattr(mavutil.mavlink, "MAVLINK_MSG_ID_RC_CHANNELS", 65),
               "SERVO_OUTPUT_RAW": getattr(mavutil.mavlink, "MAVLINK_MSG_ID_SERVO_OUTPUT_RAW", 36)}
        rates = {"HEARTBEAT": heartbeat_hz, "RC_CHANNELS": rc_channels_hz, "SERVO_OUTPUT_RAW": servo_output_raw_hz}
        return {name: self.request_message_interval(ids[name], rate)
                for name, rate in rates.items() if rate is not None}

    def status(self) -> dict[str, Any]:
        if self.master is None:
            raise RuntimeError("not connected")
        hb = self.heartbeat
        autopilot, vehicle_type = getattr(hb, "autopilot", None), getattr(hb, "type", None)
        ardupilot = getattr(mavutil.mavlink, "MAV_AUTOPILOT_ARDUPILOTMEGA", 3)
        rover = getattr(mavutil.mavlink, "MAV_TYPE_GROUND_ROVER", 10)
        return {"connected": self.connected, "heartbeat": hb is not None, "system_id": self.source_system_id, "component_id": self.source_component_id, "gcs_system_id": getattr(self.master, "source_system", None), "target_system": getattr(self.master, "target_system", None), "target_component": getattr(self.master, "target_component", None), "autopilot": autopilot, "firmware": "ArduPilot" if autopilot == ardupilot else str(autopilot), "vehicle_type": vehicle_type, "mode": getattr(self.master, "flightmode", None), "armed": bool(getattr(self.master, "motors_armed", lambda: False)()), "is_ardurover": autopilot == ardupilot and vehicle_type == rover}

    def heartbeat_age(self) -> float | None:
        stamp = self.last_message_time.get("HEARTBEAT")
        return None if stamp is None else max(0., time.monotonic() - stamp)

    def message_rate(self, message_type: str) -> float:
        with self._telemetry_lock:
            first = self._message_first_time.get(message_type)
            count = self.message_counts[message_type]
        if first is None or count < 2:
            return 0.0
        return (count - 1) / max(1e-9, time.monotonic() - first)

    def message_max_interval(self, message_type: str) -> float:
        return self._message_max_interval[message_type]

    def telemetry_diagnostics(self) -> dict[str, Any]:
        with self._telemetry_lock:
            return {
                "message_counts": dict(self.message_counts),
                "message_rates_hz": {name: self.message_rate(name) for name in ("HEARTBEAT", "RC_CHANNELS", "SERVO_OUTPUT_RAW")},
                "message_max_intervals": {name: self._message_max_interval[name] for name in ("HEARTBEAT", "RC_CHANNELS", "SERVO_OUTPUT_RAW")},
                "sequence_gaps": dict(self._sequence_gaps),
                "receive_loop_calls": self.receive_loop_calls,
                "receive_loop_max_interval": self.receive_loop_max_interval,
                "receive_loop_max_duration": self.receive_loop_max_duration,
                "receive_errors": list(self.receive_errors),
                "message_interval_requests": list(self.message_interval_requests),
            }

    def record_receive_error(self, error: Exception | str) -> None:
        self.receive_errors.append({"timestamp": time.time(), "error": str(error)})

    def telemetry_age(self, message_type: str) -> float | None:
        stamp = self.last_message_time.get(message_type)
        return None if stamp is None else max(0., time.monotonic() - stamp)

    def read_rc_channels(self) -> Any:
        with self._telemetry_lock:
            return self.last_messages.get("RC_CHANNELS")

    @staticmethod
    def rc_channel_values(message: Any, maximum_channels: int = 18) -> list[int | None]:
        """Return RC PWM values in channel order, honoring ``chancount``.

        MAVLink RC_CHANNELS uses fields named ``chan1_raw`` through
        ``chan18_raw``.  A missing field or a channel beyond ``chancount`` is
        represented as ``None`` rather than as zero or a fabricated PWM.
        """
        if message is None:
            return [None] * maximum_channels
        try:
            count = max(0, min(maximum_channels, int(getattr(message, "chancount", maximum_channels))))
        except (TypeError, ValueError):
            count = maximum_channels
        values: list[int | None] = []
        for index in range(1, maximum_channels + 1):
            value = getattr(message, f"chan{index}_raw", None) if index <= count else None
            if value in (0, 65535):
                value = None
            values.append(value)
        return values

    def read_servo_output(self) -> Any:
        with self._telemetry_lock:
            return self.last_messages.get("SERVO_OUTPUT_RAW")

    def read_parameter(self, name: str, timeout: float = 2.) -> Any:
        if not self.master:
            raise RuntimeError("not connected")
        self.master.param_fetch_one(name)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            message = self.master.recv_match(type="PARAM_VALUE", blocking=True, timeout=min(.2, end - time.monotonic()))
            if message is not None and getattr(message, "param_id", "").rstrip("\x00") == name:
                return getattr(message, "param_value", None)
        return None

    def read_parameters(self, names: Iterable[str] = PARAMETERS, timeout: float = 2.) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name in names:
            try:
                values[name] = self.read_parameter(name, timeout)
            except Exception as exc:
                values[name], values[f"{name}__error"] = None, str(exc)
        return values

    def close(self) -> None:
        self.connected = False
        if self.master is not None and hasattr(self.master, "close"):
            self.master.close()
