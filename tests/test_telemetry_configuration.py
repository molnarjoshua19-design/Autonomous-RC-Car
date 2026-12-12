from __future__ import annotations

from types import SimpleNamespace

from hardware.pixhawk_connection import PixhawkConnection
from tools.diagnose_pixhawk_telemetry import parse_args


class FakeMav:
    def __init__(self) -> None:
        self.command_calls: list[tuple] = []

    def command_long_send(self, *args) -> None:
        self.command_calls.append(args)


class FakeMaster:
    source_system = 255
    target_system = 42
    target_component = 1

    def __init__(self, ack_result: int | None) -> None:
        self.mav = FakeMav()
        self.ack_result = ack_result

    def recv_match(self, **kwargs):
        if self.ack_result is None:
            return None
        return SimpleNamespace(command=511, result=self.ack_result)


def connected_connection(ack_result: int | None) -> PixhawkConnection:
    connection = PixhawkConnection(connection=FakeMaster(ack_result))
    connection.connected = True
    connection.source_system_id = 42
    connection.source_component_id = 1
    return connection


def test_message_interval_uses_required_ids_and_microseconds() -> None:
    connection = connected_connection(0)
    results = connection.request_telemetry_streams(
        heartbeat_hz=1.0, rc_channels_hz=5.0, servo_output_raw_hz=5.0)

    calls = connection.master.mav.command_calls
    assert [call[4] for call in calls] == [0, 65, 36]
    assert [call[5] for call in calls] == [1_000_000, 200_000, 200_000]
    assert results["RC_CHANNELS"]["accepted"] is True
    assert connection.telemetry_diagnostics()["message_interval_requests"] == list(results.values())


def test_interval_rejection_and_missing_ack_are_recorded_without_fallback() -> None:
    rejected = connected_connection(3).request_message_interval(65, 5.0)
    assert rejected["ack"] is True
    assert rejected["accepted"] is False

    missing_connection = connected_connection(None)
    missing = missing_connection.request_message_interval(36, 5.0)
    assert missing["ack"] is False
    assert missing["accepted"] is None
    assert len(missing_connection.master.mav.command_calls) == 1


def test_diagnostic_interval_requests_are_opt_in() -> None:
    defaults = parse_args([]).request_intervals
    opted_in = parse_args(["--request-intervals", "--rc-frequency", "5", "--servo-frequency", "5"])
    assert defaults is False
    assert opted_in.request_intervals is True
    assert opted_in.rc_frequency == 5.0
    assert opted_in.servo_frequency == 5.0
