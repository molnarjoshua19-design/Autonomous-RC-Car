"""Background MAVLink receive/watchdog/steering scheduler for live operation."""

from __future__ import annotations

import threading
import time
from typing import Any

from hardware.pixhawk_connection import PixhawkConnection
from hardware.pixhawk_steering import PixhawkSteering


class LiveSteeringSupervisor:
    """Keep MAVLink and steering watchdog work independent of inference."""

    def __init__(self, connection: PixhawkConnection, steering: PixhawkSteering,
                 transmit_rate_hz: float = 20.0, command_timeout: float = .25,
                 latch_perception_fault: bool = False,
                 require_authorization_transition: bool = False,
                 minimum_valid_perception_frames: int = 1) -> None:
        if transmit_rate_hz <= 0 or command_timeout <= 0:
            raise ValueError("transmit rate and command timeout must be positive")
        if minimum_valid_perception_frames <= 0:
            raise ValueError("minimum_valid_perception_frames must be positive")
        self.connection, self.steering = connection, steering
        self.period, self.command_timeout = 1.0 / transmit_rate_hz, float(command_timeout)
        self.latch_perception_fault = bool(latch_perception_fault)
        self.require_authorization_transition = bool(require_authorization_transition)
        self._lock = threading.RLock()
        self._latest_command: float | None = None
        self._latest_command_time: float | None = None
        self._invalid_reason: str | None = None
        self._has_received_command = False
        self._state = "IDLE"
        self._last_rejection_reason: str | None = None
        self._last_release_reason: str | None = None
        self._stop = threading.Event()
        self._telemetry_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self.events: list[dict[str, Any]] = []
        self.last_result: dict[str, Any] | None = None
        self._authorization_initialized = False
        self._authorization_previous_high = False
        self._authorization_low_seen = False
        self._authorization_state = "STARTUP"
        self._authorization_blocking_condition = "startup"
        self._last_authorization_diagnostic: tuple[Any, ...] | None = None
        self._latest_requested_pwm: int | None = None
        self._announced_first_transmission = False
        self.minimum_valid_perception_frames = int(minimum_valid_perception_frames)
        self._perception_blocked = False
        self._consecutive_invalid_frames = 0
        self._consecutive_valid_frames = 0

    def start(self) -> None:
        if self._telemetry_thread is not None:
            return
        self._telemetry_thread = threading.Thread(target=self._telemetry_loop, name="mavlink-receiver", daemon=True)
        self._control_thread = threading.Thread(target=self._control_loop, name="steering-watchdog", daemon=True)
        self._telemetry_thread.start()
        self._control_thread.start()

    def _telemetry_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.connection.poll_available(max_messages=256, timeout=.05)
            except Exception as exc:
                self._event("telemetry_error", str(exc))
                record_error = getattr(self.connection, "record_receive_error", None)
                if callable(record_error):
                    record_error(exc)
                self.steering.fault("mavlink_receive_error")
                return

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._control_step(time.monotonic())
            except Exception as exc:
                self.steering.fault("steering_scheduler_error")
                self._event("scheduler_error", str(exc))
            wait = max(0.0, self.period - (time.monotonic() - started))
            self._stop.wait(wait)

    def _control_step(self, now: float) -> None:
        """Run one watchdog/transmit decision; kept separate for deterministic tests."""
        safety_reason = self.steering.watchdog()
        if safety_reason:
            self._event("safety_fault", safety_reason)
            with self._lock:
                self._latest_command = None
                self._latest_command_time = None
            self._state = "FAULT_LATCHED"
            self._announce("OVERRIDE_RELEASED", safety_reason)
            return
        if self.require_authorization_transition and not self.steering.enabled:
            self._update_authorization_state()
        with self._lock:
            command, command_time, invalid = self._latest_command, self._latest_command_time, self._invalid_reason

        if self._perception_blocked and not self.latch_perception_fault:
            self._state = ("WAIT_AUTHORIZATION" if self._consecutive_valid_frames else
                           "PERCEPTION_INVALID" if self._has_received_command else "IDLE")
            self._last_rejection_reason = invalid or "perception_reauthorization_required"
            with self._lock:
                self._invalid_reason = None
            return

        # No perception has been accepted yet.  Authorization alone must not
        # cause an expiry event or an RC1 transmission.
        if not self._has_received_command and command is None and invalid is None:
            self._state = "IDLE"
            return

        if invalid is not None:
            if self._has_received_command and self.steering.enabled:
                if self.latch_perception_fault:
                    self.steering.fault(invalid)
                else:
                    self.steering.expire_command("perception_invalid")
                self._event("perception_fault", invalid)
                self._state = "PERCEPTION_INVALID"
                self._last_release_reason = invalid
                self._last_rejection_reason = "perception_invalid"
                self._announce("OVERRIDE_RELEASED", invalid)
            else:
                self._state = "PERCEPTION_INVALID" if self._has_received_command else "IDLE"
            with self._lock:
                self._invalid_reason = None
                self._latest_command = None
                self._latest_command_time = None
            return

        if not self.steering.enabled:
            self._state = "FAULT_LATCHED" if self.steering.safety_fault_latched else "WAIT_AUTHORIZATION"
            self._last_rejection_reason = "safety_fault_latched" if self.steering.safety_fault_latched else "reauthorization_required"
            return

        if command is None or command_time is None or now - command_time > self.command_timeout:
            if self._has_received_command and self.steering.enabled:
                if self.latch_perception_fault:
                    self.steering.fault("command_expired")
                else:
                    self.steering.expire_command()
                self._event("command_expired", "ai_command_stale")
                self._state = "EXPIRED"
                self._last_release_reason = "command_expired"
                self._last_rejection_reason = "reauthorization_required"
                self._announce("OVERRIDE_RELEASED", "command_expired")
                with self._lock:
                    self._latest_command = None
                    self._latest_command_time = None
            else:
                self._state = "IDLE"
            return

        if self.steering.enabled and not self.steering.safety_fault_latched:
            result = self.steering.update(command, now)
            self.last_result = result
            self._has_received_command = True
            if result.get("valid"):
                self._state = "ACTIVE"
                self._last_rejection_reason = None
                if result.get("transmitted") and not self._announced_first_transmission:
                    self._announced_first_transmission = True
                    self._announce("FIRST_RC1_TRANSMISSION", "transmitted_pwm=%s" % result.get("pwm"))
            else:
                self._last_rejection_reason = result.get("reason")
                self._event("command_rejected", result.get("reason"))
                with self._lock:
                    self._latest_command = None
                self._state = "COMMAND_REJECTED"

    @property
    def state(self) -> str:
        return self._state

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            timestamp = self._latest_command_time
        return {
            "supervisor_state": self._state,
            "command_age": None if timestamp is None else max(0.0, time.monotonic() - timestamp),
            "command_timeout": self.command_timeout,
            "hardware_authorized": bool(self.steering.enabled and not self.steering.safety_fault_latched),
            "active_fault": (getattr(self.steering, "last_release_reason", None) or self._state)
            if self.steering.safety_fault_latched else None,
            "last_rejection_reason": self._last_rejection_reason,
            "last_release_reason": self._last_release_reason or getattr(self.steering, "last_release_reason", None),
            "authorization_state": self._authorization_state,
            "rc6_pwm": self._authorization_snapshot().get("pwm"),
            "rc6_telemetry_age": self._authorization_snapshot().get("age"),
            "authorization_blocking_condition": self._authorization_blocking_condition,
            "requested_steering_pwm": self._latest_requested_pwm,
            "perception_state": "BLOCKED" if self._perception_blocked else "CLEAR",
            "consecutive_invalid_frames": self._consecutive_invalid_frames,
            "consecutive_valid_frames": self._consecutive_valid_frames,
            "perception_blocking_reason": self._invalid_reason if self._perception_blocked else None,
            "minimum_valid_perception_frames": self.minimum_valid_perception_frames,
        }

    def publish(self, command: float | None, timestamp: float | None = None) -> bool:
        """Store a current perception result without authorizing hardware transmission."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if command is None:
            self.invalidate("invalid_or_insufficient_perception")
            return False
        with self._lock:
            self._latest_command = float(command)
            self._latest_command_time = now
            self._invalid_reason = None
            self._has_received_command = True
            self._consecutive_valid_frames += 1
            self._consecutive_invalid_frames = 0
            mapper = getattr(self.steering, "mapper", None)
            if mapper is not None:
                self._latest_requested_pwm = mapper.to_pwm(float(command))
            if self.steering.safety_fault_latched:
                self._last_rejection_reason = "safety_fault_latched"
            elif not self.steering.enabled:
                self._last_rejection_reason = "reauthorization_required"
        return True

    def invalidate(self, reason: str) -> None:
        if not reason:
            raise ValueError("perception invalid reason must not be empty")
        with self._lock:
            self._invalid_reason = reason
            self._perception_blocked = True
            self._consecutive_invalid_frames += 1
            self._consecutive_valid_frames = 0
        # Perception loss is not a critical hardware fault, but it must release
        # RC1 immediately and must never leave the previous command refreshable.
        if (not self.latch_perception_fault and self._has_received_command and
                self.steering.enabled and not self.steering.safety_fault_latched):
            self.steering.expire_command("perception_invalid")
            self._last_release_reason = reason
            self._last_rejection_reason = "perception_invalid"
            self._event("perception_fault", reason)
            self._state = ("WAIT_AUTHORIZATION" if self._consecutive_valid_frames else
                           "PERCEPTION_INVALID" if self._has_received_command else "IDLE")

    def reauthorize(self, operator_confirmed: bool = False) -> bool:
        """Explicitly re-enable transmission after a normal command release."""
        if not operator_confirmed:
            raise PermissionError("operator confirmation required")
        with self._lock:
            command_time = self._latest_command_time
            perception_blocked = self._perception_blocked
            consecutive_valid = self._consecutive_valid_frames
        if perception_blocked and consecutive_valid < self.minimum_valid_perception_frames:
            raise RuntimeError("stable valid perception is required before reauthorization")
        if command_time is None or time.monotonic() - command_time > self.command_timeout:
            raise RuntimeError("fresh perception command is required")
        heartbeat_age = self.connection.heartbeat_age()
        rc_age = self.connection.telemetry_age("RC_CHANNELS")
        servo_age = self.connection.telemetry_age("SERVO_OUTPUT_RAW")
        if heartbeat_age is None or heartbeat_age > self.steering.heartbeat_stale_timeout:
            raise RuntimeError("heartbeat is not fresh")
        if rc_age is None or rc_age > self.steering.rc_telemetry_stale_timeout:
            raise RuntimeError("RC telemetry is not fresh")
        if servo_age is None or servo_age > self.steering.rc_telemetry_stale_timeout:
            raise RuntimeError("servo telemetry is not fresh")
        if self.steering.safety_fault_latched:
            self.steering.acknowledge_safety_fault(operator_confirmed=True)
        self.steering.enable(operator_confirmed=operator_confirmed)
        with self._lock:
            self._last_rejection_reason = None
            self._last_release_reason = None
            self._perception_blocked = False
            self._invalid_reason = None
        self._state = "WAIT_PERCEPTION"
        self._authorization_state = "AUTHORIZED"
        self._authorization_blocking_condition = "explicit_reauthorization"
        self._announce("AUTHORIZED", "explicit_reauthorization")
        return True

    def _event(self, event: str, reason: Any) -> None:
        self.events.append({"timestamp": time.time(), "event": event, "reason": reason})

    def _authorization_snapshot(self) -> dict[str, Any]:
        snapshot_fn = getattr(self.steering, "override_switch_snapshot", None)
        if callable(snapshot_fn):
            try:
                return dict(snapshot_fn())
            except Exception:
                pass
        return {"enabled": False, "reason": "authorization_unavailable", "pwm": None, "age": None}

    def _announce(self, state: str, blocking: str) -> None:
        snapshot = self._authorization_snapshot()
        # Do not include telemetry age in the de-duplication key: a healthy
        # age changes every poll and must not create per-frame terminal spam.
        key = (state, snapshot.get("pwm"), blocking,
               bool(self.steering.enabled), bool(self.steering.safety_fault_latched))
        if key == self._last_authorization_diagnostic:
            return
        self._last_authorization_diagnostic = key
        print(
            "Authorization: state=%s rc6=%s age=%s hardware_ready=%s block=%s fault_latched=%s requested_pwm=%s"
            % (state, snapshot.get("pwm"), snapshot.get("age"),
               bool(self.steering.enabled and not self.steering.safety_fault_latched),
               blocking, bool(self.steering.safety_fault_latched), self._latest_requested_pwm),
            flush=True)

    def _update_authorization_state(self) -> None:
        """Authorize only after observing a fresh low-to-high RC6 edge."""
        if self.steering.safety_fault_latched:
            self._authorization_state = "FAULT_LATCHED"
            self._authorization_blocking_condition = "fault_latched_reauthorization_required"
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        snapshot = self._authorization_snapshot()
        if snapshot.get("age") is None or snapshot.get("reason") in {
                "rc6_telemetry_stale", "rc6_telemetry_missing", "rc6_value_unavailable"}:
            self._authorization_state = "WAIT_RC6_TELEMETRY"
            self._authorization_blocking_condition = str(snapshot.get("reason"))
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        high = bool(snapshot.get("enabled"))
        if not self._authorization_initialized:
            self._authorization_initialized = True
            self._authorization_previous_high = high
            self._authorization_low_seen = not high
            self._authorization_state = "WAIT_RC6_LOW" if high else "WAIT_RC6_RISING_EDGE"
            self._authorization_blocking_condition = "deliberate_low_to_high_transition_required" if high else "awaiting_rc6_enable"
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        if not high:
            self._authorization_low_seen = True
            self._authorization_previous_high = False
            self._authorization_state = "WAIT_RC6_RISING_EDGE"
            self._authorization_blocking_condition = "awaiting_rc6_enable"
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        rising_edge = self._authorization_low_seen and not self._authorization_previous_high
        self._authorization_previous_high = True
        if not rising_edge:
            self._authorization_state = "WAIT_RC6_LOW"
            self._authorization_blocking_condition = "deliberate_low_to_high_transition_required"
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        try:
            self.steering.enable(operator_confirmed=True)
        except (PermissionError, RuntimeError) as exc:
            self._authorization_state = "WAIT_AUTHORIZATION"
            self._authorization_blocking_condition = str(exc)
            self._announce(self._authorization_state, self._authorization_blocking_condition)
            return
        self._authorization_state = "AUTHORIZED"
        self._authorization_blocking_condition = "none"
        self._announce(self._authorization_state, self._authorization_blocking_condition)

    def stop(self) -> None:
        self._stop.set()
        for thread in (self._telemetry_thread, self._control_thread):
            if thread is not None:
                thread.join(timeout=1.0)
        self.steering.shutdown()
