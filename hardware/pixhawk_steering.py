"""Explicitly enabled, dry-run-by-default RC steering override."""

from __future__ import annotations

import time
from typing import Any

from control.steering_rate_limiter import SteeringRateLimiter
from hardware.pwm_mapping import SteeringPWMMapper


class PixhawkSteering:
    def __init__(self, connection: Any, channel: int = 1, mapper: SteeringPWMMapper | None = None,
                 rate_limiter: SteeringRateLimiter | None = None, update_rate_hz: float = 10.0,
                 stale_timeout: float = .5, dry_run: bool = True, hardware_enabled: bool = False,
                 manual_takeover_channel: int | None = None, manual_takeover_threshold: int = 1800,
                 authorized_gcs_sysid: int | None = None,
                 override_enable_channel: int = 6, override_enable_threshold: int = 1800,
                 command_duration: float | None = None,
                 heartbeat_stale_timeout: float = 2.5,
                 rc_telemetry_stale_timeout: float = .75) -> None:
        if not 1 <= channel <= 18: raise ValueError("channel must be 1..18")
        if update_rate_hz <= 0 or stale_timeout <= 0 or heartbeat_stale_timeout <= 0 or rc_telemetry_stale_timeout <= 0: raise ValueError("timing parameters must be positive")
        self.connection=connection; self.channel=channel; self.mapper=mapper or SteeringPWMMapper(); self.rate_limiter=rate_limiter or SteeringRateLimiter(3.0)
        self.update_period=1.0/update_rate_hz; self.stale_timeout=float(stale_timeout); self.dry_run=bool(dry_run); self.hardware_enabled=bool(hardware_enabled)
        self.manual_takeover_channel=manual_takeover_channel; self.manual_takeover_threshold=manual_takeover_threshold; self.enabled=False; self.last_command_time=None; self.initial_mode=None; self.log=[]
        if not 1 <= override_enable_channel <= 18: raise ValueError("override enable channel must be 1..18")
        if command_duration is not None and command_duration <= 0: raise ValueError("command duration must be positive")
        self.authorized_gcs_sysid = authorized_gcs_sysid
        self.override_enable_channel = override_enable_channel
        self.override_enable_threshold = int(override_enable_threshold)
        self.command_duration = float(command_duration if command_duration is not None else stale_timeout)
        self.heartbeat_stale_timeout = float(heartbeat_stale_timeout)
        self.rc_telemetry_stale_timeout = float(rc_telemetry_stale_timeout)
        self._overridden_channels: set[int] = set()
        self.last_transmitted_pwm: int | None = None
        self.last_transmit_time: float | None = None
        self.first_transmit_time: float | None = None
        self.transmitted_count = 0
        self._safety_fault_latched = False
        self.idle_after_expiration = False
        self.command_expiration_time: float | None = None
        self.last_release_reason: str | None = None
        self.transmission_events: list[dict[str, Any]] = []
        self.last_override_snapshot: dict[str, Any] = {}

    def enable(self, operator_confirmed: bool = False) -> None:
        if self.dry_run or not self.hardware_enabled: raise PermissionError("hardware transmission requires dry_run=False and hardware_enabled=True")
        if not operator_confirmed: raise PermissionError("operator confirmation required")
        if self._safety_fault_latched: raise PermissionError("safety fault is latched; acknowledge it before re-enabling")
        info=self.connection.status()
        if not info.get("is_ardurover"): raise RuntimeError("ArduRover heartbeat required before steering")
        if self.authorized_gcs_sysid is not None:
            source_id = getattr(getattr(self.connection, "master", None), "source_system", info.get("gcs_system_id"))
            if source_id != self.authorized_gcs_sysid:
                raise PermissionError(f"GCS source system {source_id} does not match authorized GCS system {self.authorized_gcs_sysid}")
        enabled, reason = self._override_switch_enabled()
        if not enabled:
            raise PermissionError(reason)
        self.rate_limiter.reset()
        self.last_command_time = None
        self.command_expiration_time = None
        self.idle_after_expiration = False
        self.last_release_reason = None
        self.enabled=True; self.initial_mode=info.get("mode")

    def acknowledge_safety_fault(self, operator_confirmed: bool = False) -> None:
        if not operator_confirmed:
            raise PermissionError("operator confirmation required")
        if self.enabled:
            raise RuntimeError("release steering before acknowledging a safety fault")
        if not self._heartbeat_ok():
            raise RuntimeError("heartbeat is not fresh")
        enabled, reason = self._override_switch_enabled()
        if not enabled:
            raise RuntimeError(reason)
        self._safety_fault_latched = False
        self.idle_after_expiration = True

    @property
    def safety_fault_latched(self) -> bool:
        return self._safety_fault_latched

    def fault(self, reason: str) -> None:
        """Latch a named external safety fault and release steering."""
        if not reason:
            raise ValueError("fault reason must not be empty")
        self._fault(reason)

    def _override_switch_enabled(self) -> tuple[bool, str]:
        snapshot = self.override_switch_snapshot()
        return bool(snapshot["enabled"]), str(snapshot["reason"])

    def override_switch_snapshot(self) -> dict[str, Any]:
        """Return the fresh RC6 authorization observation used by safety gates."""
        def result(enabled: bool, reason: str, pwm: int | None, age: float | None) -> dict[str, Any]:
            snapshot = {"enabled": enabled, "reason": reason, "pwm": pwm, "age": age}
            self.last_override_snapshot = snapshot
            return snapshot

        age_fn = getattr(self.connection, "telemetry_age", None)
        age = None
        if callable(age_fn):
            age = age_fn("RC_CHANNELS")
            if age is None or age > self.rc_telemetry_stale_timeout:
                return result(False, "rc6_telemetry_stale", None, age)
        message = self.connection.read_rc_channels()
        if message is None:
            return result(False, "rc6_telemetry_missing", None, age)
        value = getattr(message, f"chan{self.override_enable_channel}_raw", None)
        if value is None:
            return result(False, "rc6_value_unavailable", None, age)
        if float(value) < self.override_enable_threshold:
            return result(False, "override_switch_disabled", int(value), age)
        return result(True, "override_switch_enabled", int(value), age)

    def _heartbeat_ok(self) -> bool:
        master = getattr(self.connection, "master", None)
        if master is None or not hasattr(master, "time_since"):
            return True
        try: return float(master.time_since("HEARTBEAT")) <= self.heartbeat_stale_timeout
        except Exception: return True

    def _manual_takeover(self) -> bool:
        if self.manual_takeover_channel is None: return False
        if self.manual_takeover_channel in self._overridden_channels: return False
        age_fn = getattr(self.connection, "telemetry_age", None)
        if callable(age_fn):
            age = age_fn("RC_CHANNELS")
            if age is None or age > self.rc_telemetry_stale_timeout: return False
        message=self.connection.read_rc_channels(); return bool(message and getattr(message, f"chan{self.manual_takeover_channel}_raw", 0) >= self.manual_takeover_threshold)

    def _diagnostics(self, pwm: int | None = None, transmitted_pwm: int | None = None) -> dict[str, Any]:
        status = self.connection.status() if hasattr(self.connection, "status") and getattr(self.connection, "master", None) is not None else {}
        rc = self.connection.read_rc_channels() if hasattr(self.connection, "read_rc_channels") else None
        servo = self.connection.read_servo_output() if hasattr(self.connection, "read_servo_output") else None
        return {
            "transmitted_pwm": transmitted_pwm,
            "last_transmitted_pwm": self.last_transmitted_pwm,
            "last_transmit_age": None if self.last_transmit_time is None else max(0., time.monotonic() - self.last_transmit_time),
            "transmitted_count": self.transmitted_count,
            "transmission_frequency_hz": self._transmission_frequency(),
            "mavlink_source_system_id": getattr(getattr(self.connection, "master", None), "source_system", getattr(self.connection, "source_system_id", None)),
            "target_system": status.get("target_system", getattr(getattr(self.connection, "master", None), "target_system", None)),
            "target_component": status.get("target_component", getattr(getattr(self.connection, "master", None), "target_component", None)),
            "heartbeat_age": getattr(self.connection, "heartbeat_age", lambda: None)(),
            "rc_telemetry_age": getattr(self.connection, "telemetry_age", lambda _name: None)("RC_CHANNELS"),
            "mode": status.get("mode"), "armed": status.get("armed"),
            "rc1_pwm": getattr(rc, "chan1_raw", None), "rc3_pwm": getattr(rc, "chan3_raw", None), "rc6_pwm": getattr(rc, "chan6_raw", None),
            "servo1_pwm": getattr(servo, "servo1_raw", None), "servo3_pwm": getattr(servo, "servo3_raw", None),
            "command_expiration_time": self.command_expiration_time,
            "command_duration": self.command_duration,
            "override_release_reason": self.last_release_reason,
            "last_override_snapshot": self.last_override_snapshot,
        }

    def _transmission_frequency(self) -> float:
        if self.transmitted_count < 2 or self.first_transmit_time is None or self.last_transmit_time is None:
            return 0.0
        elapsed = self.last_transmit_time - self.first_transmit_time
        return 0.0 if elapsed <= 0 else (self.transmitted_count - 1) / elapsed

    def _fault(self, reason: str) -> None:
        self._safety_fault_latched = True
        if self.enabled:
            self.release_override(reason)
        self.idle_after_expiration = False

    def watchdog(self) -> str | None:
        if not self.enabled:
            return None
        if not self._heartbeat_ok():
            self._fault("heartbeat_lost")
            return "heartbeat_lost"
        enabled, reason = self._override_switch_enabled()
        if not enabled:
            self._fault(reason)
            return reason
        return None

    def expire_command(self, reason: str = "command_expired") -> None:
        """Normal operator-command expiry; unlike a safety fault, this is recoverable."""
        if self.enabled:
            self.release_override(reason)
        self.last_command_time = None
        self.command_expiration_time = None
        self.rate_limiter.reset()
        self.idle_after_expiration = True

    def update(self, desired: object, timestamp: float | None = None,
               *, _refresh: bool = False) -> dict[str, Any]:
        now=time.monotonic() if timestamp is None else float(timestamp)
        command=self.rate_limiter.update(desired, now)
        requested = None
        try:
            requested = float(desired)
        except (TypeError, ValueError):
            pass
        if command is None:
            result={"valid":False,"requested":requested,"normalized":None,"pwm":None,"transmission_eligible":False,"transmitted":False,"rate_limited":False,"reason":"invalid_command",**self._diagnostics()}
            self.log.append(result)
            return result

        # Calculate the diagnostic PWM before safety gates.  A rejected
        # hardware command must still show the operator what would have been
        # sent; it must never actually be sent.
        pwm=self.mapper.to_pwm(command)
        telemetry_before = self._diagnostics(pwm)
        reason=None
        if not self.dry_run and self._safety_fault_latched:
            reason="safety_fault_latched"
        elif not self.dry_run and not self.enabled:
            reason="not_enabled"
        elif not self.dry_run and self.last_command_time is not None and now-self.last_command_time > self.stale_timeout:
            reason="stale_command"
        elif self.enabled and not self._heartbeat_ok():
            reason="heartbeat_lost"
        elif (self.enabled and self.initial_mode is not None and
              self.connection.status().get("mode") is not None and
              self.connection.status().get("mode") != self.initial_mode):
            reason="unexpected_mode_change"
        elif self._manual_takeover():
            reason="manual_takeover"

        if reason is not None:
            if reason in {"heartbeat_lost", "unexpected_mode_change", "manual_takeover", "rc6_telemetry_stale", "rc6_telemetry_missing", "rc6_value_unavailable", "override_switch_disabled"}:
                self._fault(reason)
            elif reason == "stale_command" and self.enabled:
                self.expire_command()
            result={"valid":False,"requested":requested,"normalized":command,"pwm":pwm,"transmission_eligible":False,"transmitted":False,"rate_limited":self.rate_limiter.last_was_limited,"reason":reason,"telemetry_before":telemetry_before,"telemetry_after":self._diagnostics(pwm)}
            self.log.append(result)
            return result

        transmission_eligible=not self.dry_run and self.hardware_enabled and self.enabled
        transmitted=False
        if transmission_eligible:
            self._send_pwm(pwm)
            transmitted=True
        self.last_command_time=now
        if transmission_eligible and not _refresh:
            self.command_expiration_time=now + self.command_duration
        telemetry_after = self._diagnostics(pwm, pwm if transmitted else None)
        result={"valid":True,"requested":requested,"normalized":command,"pwm":pwm,"transmission_eligible":transmission_eligible,"transmitted":transmitted,"rate_limited":self.rate_limiter.last_was_limited,"reason":"sent" if transmitted else "dry_run","telemetry_before":telemetry_before,"telemetry_after":telemetry_after,**telemetry_after}
        self.log.append(result)
        return result

    def refresh(self, desired: object, timestamp: float | None = None) -> dict[str, Any]:
        """Refresh an authorized command without extending its deadline."""
        if not self.enabled or self.command_expiration_time is None:
            now = time.monotonic() if timestamp is None else float(timestamp)
            return {"valid": False, "requested": desired, "normalized": None,
                    "pwm": None, "transmission_eligible": False,
                    "transmitted": False, "rate_limited": False,
                    "reason": "no_active_authorized_command", "timestamp": now}
        return self.update(desired, timestamp, _refresh=True)

    def _send_pwm(self, pwm: int) -> None:
        # This pymavlink dialect exposes RC_CHANNELS_OVERRIDE CH1..CH8.
        # 65535 means "ignore"; throttle (RC3) is never overridden here.
        if self.channel > 8:
            raise ValueError("RC_CHANNELS_OVERRIDE supports channels 1..8 in this dialect")
        master = self.connection.master
        values = [65535] * 8
        values[self.channel - 1] = int(pwm)
        timestamp = time.time()
        try:
            master.mav.rc_channels_override_send(
                master.target_system, getattr(master, "target_component", 1) or 1, *values)
        except Exception as exc:
            self.transmission_events.append({"timestamp": timestamp, "kind": "steering", "requested_pwm": int(pwm), "transmitted_pwm": None, "authorized": self.enabled, "outcome": "error", "error": str(exc)})
            raise
        self._overridden_channels.add(self.channel)
        now = time.monotonic()
        self.last_transmitted_pwm = int(pwm)
        self.first_transmit_time = self.first_transmit_time or now
        self.last_transmit_time = now
        self.transmitted_count += 1
        self.transmission_events.append({"timestamp": timestamp, "kind": "steering", "requested_pwm": int(pwm), "transmitted_pwm": int(pwm), "authorized": self.enabled, "outcome": "sent", "error": None})

    def release_override(self, reason: str = "operator_release") -> None:
        if getattr(self.connection, "master", None) is not None and not self.dry_run and self.hardware_enabled and self.enabled:
            if self.channel > 8:
                raise ValueError("RC_CHANNELS_OVERRIDE supports channels 1..8 in this dialect")
            values = [65535] * 8
            values[self.channel - 1] = 0
            master = self.connection.master
            timestamp = time.time()
            try:
                master.mav.rc_channels_override_send(
                    master.target_system, getattr(master, "target_component", 1) or 1, *values)
                self.transmission_events.append({"timestamp": timestamp, "kind": "release", "requested_pwm": None, "transmitted_pwm": 0, "authorized": self.enabled, "outcome": "released", "error": None})
            except Exception as exc:
                self.transmission_events.append({"timestamp": timestamp, "kind": "release", "requested_pwm": None, "transmitted_pwm": None, "authorized": self.enabled, "outcome": "error", "error": str(exc)})
        self._overridden_channels.clear(); self.enabled=False; self.command_expiration_time=None; self.rate_limiter.reset()
        self.last_release_reason = reason

    def shutdown(self) -> None:
        try: self.release_override()
        finally: self.connection.close()

