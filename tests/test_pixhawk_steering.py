"""Interactive steering bench utility; dry-run is the default."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import select
import sys
import threading
import tty
import termios
import time

from control.steering_rate_limiter import SteeringRateLimiter
from hardware.pixhawk_connection import PixhawkConnection
from hardware.pixhawk_steering import PixhawkSteering
from hardware.pwm_mapping import SteeringPWMMapper


def wait_for_startup_telemetry(connection, timeout: float = 10.0,
                               heartbeat_timeout: float = 2.5,
                               rc_timeout: float = .75,
                               servo_timeout: float = .75,
                               poll_interval: float = .1) -> bool:
    """Drain MAVLink until all startup safety telemetry is fresh.

    This deliberately does not enable steering.  It only establishes that the
    connection has current heartbeat, RC input, and servo output data.  The
    operator must still enter a new command while the enable switch is high.
    """
    if timeout <= 0 or heartbeat_timeout <= 0 or rc_timeout <= 0 or servo_timeout <= 0:
        raise ValueError('startup and telemetry timeouts must be positive')
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        poll_available = getattr(connection, 'poll_available', None)
        if callable(poll_available):
            poll_available(max_messages=256, timeout=min(poll_interval, remaining))
        else:
            connection.poll(min(poll_interval, remaining))
        heartbeat_age = connection.heartbeat_age()
        rc_age = connection.telemetry_age('RC_CHANNELS')
        servo_age = connection.telemetry_age('SERVO_OUTPUT_RAW')
        if (heartbeat_age is not None and heartbeat_age <= heartbeat_timeout and
                rc_age is not None and rc_age <= rc_timeout and
                servo_age is not None and servo_age <= servo_timeout):
            return True


def telemetry_snapshot(connection) -> str:
    status = connection.status()
    rc = connection.read_rc_channels()
    servo = connection.read_servo_output()
    values = connection.rc_channel_values(rc)
    return (
        'telemetry: RC1={rc1} RC3={rc3} RC6={rc6} SERVO1={servo1} '
        'SERVO3={servo3} mode={mode} armed={armed} ages(hb={hb}, rc={rcage}, servo={sage})'.format(
            rc1=values[0], rc3=values[2], rc6=values[5],
            servo1=getattr(servo, 'servo1_raw', None),
            servo3=getattr(servo, 'servo3_raw', None),
            mode=status.get('mode'), armed=status.get('armed'),
            hb=connection.heartbeat_age(), rcage=connection.telemetry_age('RC_CHANNELS'),
            sage=connection.telemetry_age('SERVO_OUTPUT_RAW'))
        + ' rates(hb={hb_rate:.2f}/s, rc={rc_rate:.2f}/s, servo={servo_rate:.2f}/s)'.format(
            hb_rate=connection.message_rate('HEARTBEAT'),
            rc_rate=connection.message_rate('RC_CHANNELS'),
            servo_rate=connection.message_rate('SERVO_OUTPUT_RAW'))
    )


def print_telemetry_status(connection) -> None:
    print(telemetry_snapshot(connection), flush=True)


def write_bench_csv(rows: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'bench_measurements.csv'
    fields = [
        'timestamp_utc', 'monotonic_time', 'event', 'requested_steering',
        'rate_limited_steering', 'transmitted_rc1_pwm', 'reported_rc1_pwm',
        'measured_servo1_pwm', 'measured_servo3_pwm', 'command_duration',
        'command_expiration_time', 'heartbeat_age', 'rc_telemetry_age',
        'mode', 'armed', 'transmission_eligible', 'transmitted', 'reason',
        'override_release_reason',
    ]
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return path


def measurement_row(result: dict, event: str, now: float) -> dict:
    telemetry = result.get('telemetry_after', result)
    return {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'monotonic_time': now,
        'event': event,
        'requested_steering': result.get('requested'),
        'rate_limited_steering': result.get('normalized'),
        'transmitted_rc1_pwm': result.get('transmitted_pwm', telemetry.get('transmitted_pwm')),
        'reported_rc1_pwm': telemetry.get('rc1_pwm'),
        'measured_servo1_pwm': telemetry.get('servo1_pwm'),
        'measured_servo3_pwm': telemetry.get('servo3_pwm'),
        'command_duration': telemetry.get('command_duration'),
        'command_expiration_time': telemetry.get('command_expiration_time'),
        'heartbeat_age': telemetry.get('heartbeat_age'),
        'rc_telemetry_age': telemetry.get('rc_telemetry_age'),
        'mode': telemetry.get('mode'),
        'armed': telemetry.get('armed'),
        'transmission_eligible': result.get('transmission_eligible'),
        'transmitted': result.get('transmitted'),
        'reason': result.get('reason'),
        'override_release_reason': telemetry.get('override_release_reason'),
    }


class InteractiveConsole:
    """Small synchronized line editor for telemetry-safe terminal output."""

    def __init__(self, prompt: str = 'steering> ') -> None:
        self.prompt = prompt
        self.fd = sys.stdin.fileno()
        self.raw = os.isatty(self.fd)
        self.lock = threading.RLock()
        self.buffer = ''
        self.pending: list[str] = []
        self._settings = None

    def __enter__(self):
        if self.raw:
            self._settings = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)
            self._redraw()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.raw and self._settings is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._settings)
            sys.stdout.write('\n')
            sys.stdout.flush()

    def _redraw(self) -> None:
        if self.raw:
            sys.stdout.write('\r\x1b[2K' + self.prompt + self.buffer)
            sys.stdout.flush()

    def write(self, message: str) -> None:
        with self.lock:
            if self.raw:
                sys.stdout.write('\r\x1b[2K' + message + '\n')
                self._redraw()
            else:
                print(message, flush=True)

    def read_line(self, timeout: float) -> str | None:
        with self.lock:
            if self.pending:
                return self.pending.pop(0)
            ready, _, _ = select.select([self.fd], [], [], timeout)
            if not ready:
                return None
            if not self.raw:
                line = sys.stdin.readline()
                return line.strip().lower() if line else 'q'
            data = os.read(self.fd, 256).decode(errors='ignore')
            for char in data:
                if char in ('\r', '\n'):
                    line = self.buffer.strip().lower()
                    self.buffer = ''
                    sys.stdout.write('\r\n' + self.prompt)
                    sys.stdout.flush()
                    if line:
                        self.pending.append(line)
                elif char in ('\x03', '\x04'):
                    raise KeyboardInterrupt
                elif char in ('\x7f', '\b'):
                    if self.buffer:
                        self.buffer = self.buffer[:-1]
                        sys.stdout.write('\b \b')
                        sys.stdout.flush()
                elif char.isprintable():
                    self.buffer += char
                    sys.stdout.write(char)
                    sys.stdout.flush()
            return self.pending.pop(0) if self.pending else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=57600)
    parser.add_argument('--channel', type=int, default=1)
    parser.add_argument('--rate', type=float, default=1.5,
                        help='normalized steering slew rate (default: 1.5 units/s)')
    parser.add_argument('--stale-timeout', type=float, default=.5)
    parser.add_argument('--heartbeat-stale-timeout', type=float, default=2.5)
    parser.add_argument('--rc-telemetry-stale-timeout', type=float, default=.75)
    parser.add_argument('--servo-telemetry-timeout', type=float, default=.75)
    parser.add_argument('--startup-timeout', type=float, default=10.0,
                        help='seconds to wait for fresh heartbeat, RC and servo telemetry')
    parser.add_argument('--verbose-telemetry', action='store_true',
                        help='print a telemetry snapshot approximately once per second')
    parser.add_argument('--command-duration', '--authorized-duration', dest='command_duration', type=float, default=2.0,
                        help='maximum authorized hardware command lifetime, 0..3 seconds')
    parser.add_argument('--export', action='store_true',
                        help='export timestamped bench measurements to CSV')
    parser.add_argument('--output-dir', default='results/steering/bench',
                        help='base directory for exported bench measurements')
    parser.add_argument('--override-enable-channel', type=int, default=6)
    parser.add_argument('--override-enable-threshold', type=int, default=1800)
    parser.add_argument('--calibration', choices=('vehicle', 'partner'), default='vehicle',
                        help='vehicle=1000/1500/2000; partner=1300/1500/1700')
    parser.add_argument('--rc1-min', type=int, default=1000)
    parser.add_argument('--rc1-trim', type=int, default=1500)
    parser.add_argument('--rc1-max', type=int, default=2000)
    parser.add_argument('--rc1-reversed', action='store_true')
    parser.add_argument('--max-steering', type=float, default=1.0)
    parser.add_argument('--gcs-sysid', type=int, default=255)
    parser.add_argument('--hardware-enable', action='store_true')
    parser.add_argument('--confirm-secured', action='store_true')
    args = parser.parse_args()
    if args.command_duration <= 0:
        raise SystemExit('--command-duration must be positive')
    if args.command_duration > 3.0:
        raise SystemExit('--command-duration cannot exceed 3 seconds for stationary bench testing')
    dry = not args.hardware_enable
    if not dry and not args.confirm_secured:
        raise SystemExit('Refusing hardware mode: add --confirm-secured after disconnecting motor power and securing the vehicle.')

    if args.calibration == 'partner':
        mapper = SteeringPWMMapper.from_profile(
            'partner', reversed=args.rc1_reversed,
            max_normalized_magnitude=args.max_steering)
    else:
        mapper = SteeringPWMMapper(args.rc1_min, args.rc1_trim, args.rc1_max,
                                   reversed=args.rc1_reversed,
                                   max_normalized_magnitude=args.max_steering)
    connection = PixhawkConnection(args.device, args.baud, gcs_system_id=args.gcs_sysid)
    steering = PixhawkSteering(connection, args.channel, mapper,
                                SteeringRateLimiter(args.rate),
                                update_rate_hz=20.0,
                                stale_timeout=args.stale_timeout,
                                dry_run=dry,
                                hardware_enabled=args.hardware_enable,
                                authorized_gcs_sysid=args.gcs_sysid,
                                override_enable_channel=args.override_enable_channel,
                                override_enable_threshold=args.override_enable_threshold,
                                command_duration=args.command_duration,
                                heartbeat_stale_timeout=args.heartbeat_stale_timeout,
                                rc_telemetry_stale_timeout=args.rc_telemetry_stale_timeout)
    last_status_time = 0.0
    last_safety_reason: str | None = None
    last_switch_state: bool | None = None
    active_desired: float | None = None
    next_refresh_time = 0.0
    measurements: list[dict] = []
    export_dir = None
    if args.export:
        export_dir = Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')

    def record(result: dict, event: str, timestamp: float) -> None:
        if args.export:
            measurements.append(measurement_row(result, event, timestamp))

    def record_release(event: str, reason: str, timestamp: float) -> None:
        diagnostics = steering._diagnostics()
        diagnostics.update({'reason': reason, 'requested': active_desired,
                            'normalized': None, 'transmitted': False,
                            'transmission_eligible': False})
        record(diagnostics, event, timestamp)
    try:
        if dry:
            print('DRY RUN: no MAVLink steering commands will be transmitted.')
        else:
            connection.connect()
            print('Telemetry requests:', connection.request_telemetry_streams())
            ready = wait_for_startup_telemetry(
                connection, timeout=args.startup_timeout,
                heartbeat_timeout=args.heartbeat_stale_timeout,
                rc_timeout=args.rc_telemetry_stale_timeout,
                servo_timeout=args.servo_telemetry_timeout)
            print_telemetry_status(connection)
            if ready:
                print('Startup telemetry ready; steering is IDLE with overrides released. '
                      'A new command plus the enabled SWB position is required.')
            else:
                print('Startup telemetry incomplete; steering remains IDLE and cannot transmit '
                      'until fresh telemetry is received.', flush=True)
        with InteractiveConsole() as console:
            console.write('Enter -0.20, -0.10, 0.00, +0.10, +0.20; '
                          's=status; r=release; a=acknowledge; q=quit.')
            while True:
                now = time.monotonic()
                text = None
                if not dry:
                    # One short receive followed by a bounded nonblocking drain
                    # keeps telemetry current without monopolizing the terminal.
                    connection.poll_available(max_messages=256, timeout=0.0)
                    safety_reason = steering.watchdog()
                    if safety_reason != last_safety_reason and safety_reason is not None:
                        record_release('safety_fault', safety_reason, now)
                        console.write(f'safety fault latched: {safety_reason}; use a to acknowledge after correcting it')
                    last_safety_reason = safety_reason
                    if safety_reason is not None and not steering.enabled:
                        active_desired = None

                    rc = connection.read_rc_channels()
                    rc_values = connection.rc_channel_values(rc)
                    current_switch_state = None
                    if (connection.telemetry_age('RC_CHANNELS') is not None and
                            connection.telemetry_age('RC_CHANNELS') <= args.rc_telemetry_stale_timeout and
                            rc_values[args.override_enable_channel - 1] is not None):
                        current_switch_state = rc_values[args.override_enable_channel - 1] >= args.override_enable_threshold
                    if (last_switch_state is not None and current_switch_state is not None and
                            current_switch_state != last_switch_state):
                        console.write('SWB changed: ' + ('computer-enabled' if current_switch_state else 'manual control'))
                    if current_switch_state is not None:
                        last_switch_state = current_switch_state

                    if (active_desired is not None and steering.enabled and
                            steering.command_expiration_time is not None and
                            now >= steering.command_expiration_time):
                        steering.expire_command()
                        record_release('command_expiration', 'command_expired', now)
                        active_desired = None
                        console.write('command expired: override released')
                    elif (active_desired is not None and steering.enabled and
                          steering.command_expiration_time is not None and
                          now >= next_refresh_time):
                        refresh_result = steering.refresh(active_desired, now)
                        record(refresh_result, 'authorized_refresh', now)
                        next_refresh_time = now + steering.update_period
                        if not refresh_result.get('valid'):
                            active_desired = None
                            console.write(f'authorized refresh stopped: {refresh_result.get("reason")}')
                    if args.verbose_telemetry and now - last_status_time >= 1.0:
                        console.write(telemetry_snapshot(connection))
                        last_status_time = now

                text = console.read_line(min(0.05, steering.update_period))
                if text is None:
                    continue
                if text in ('q', 'quit'):
                    break
                if text in ('s', 'status'):
                    if dry:
                        console.write('telemetry unavailable in dry-run mode')
                    else:
                        console.write(telemetry_snapshot(connection))
                    continue
                if text in ('r', 'release'):
                    steering.release_override('operator_release')
                    record_release('operator_release', 'operator_release', now)
                    active_desired = None
                    console.write('override released')
                    continue
                if text in ('a', 'ack', 'acknowledge'):
                    try:
                        steering.acknowledge_safety_fault(operator_confirmed=True)
                        console.write('safety fault cleared; enter a new command while SWB is enabled to resume')
                        last_safety_reason = None
                    except Exception as exc:
                        console.write(f'acknowledge rejected: {exc}')
                    continue
                try:
                    desired = float(text)
                except ValueError:
                    console.write('rejected: steering command must be finite numeric text')
                    continue
                if not -1.0 <= desired <= 1.0:
                    console.write('rejected: normalized steering must be between -1.0 and +1.0')
                    continue
                if not dry and not steering.enabled:
                    try:
                        steering.enable(operator_confirmed=True)
                    except (PermissionError, RuntimeError) as exc:
                        console.write(f'rejected: steering remains idle: {exc}')
                        continue
                result = steering.update(desired, now)
                record(result, 'operator_command', now)
                if result['valid']:
                    if not dry and result.get('transmitted'):
                        active_desired = desired
                        next_refresh_time = now + steering.update_period
                console.write('requested={requested} rate_limited={normalized} pwm={pwm} '
                              'eligible={transmission_eligible} transmitted={transmitted} '
                              'reason={reason}'.format(**result))
    except (KeyboardInterrupt, EOFError):
        print('\nStopping safely.')
    finally:
        steering.shutdown()
        if args.export and export_dir is not None:
            if steering.last_release_reason is not None:
                record_release('shutdown', steering.last_release_reason, time.monotonic())
            path = write_bench_csv(measurements, export_dir)
            print(f'bench measurements exported: {path}', flush=True)


if __name__ == '__main__':
    main()
