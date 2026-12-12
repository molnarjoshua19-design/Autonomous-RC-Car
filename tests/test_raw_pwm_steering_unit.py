from __future__ import annotations

import unittest

from tests.test_raw_pwm_steering import (
    IGNORE, rc1_values, release_values, send_rc1, transmit_fixed_pwm,
)


class RawPWMUnitTests(unittest.TestCase):
    def test_eight_channel_payload_only_overrides_rc1(self):
        values = rc1_values(1600)
        self.assertEqual(values, (1600, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE))
        self.assertEqual(len(values), 8)
        self.assertEqual(release_values(), (0, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE))

    def test_send_uses_target_ids_and_never_sets_rc3(self):
        master = FakeMaster()
        send_rc1(master, 1550)
        self.assertEqual(master.call, (42, 1, 1550, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE))

    def test_fixed_pwm_is_not_normalized_or_rate_limited(self):
        sent = []
        clock = FakeClock()
        result = transmit_fixed_pwm(sent.append, 1300, duration=2., frequency_hz=20., clock=clock.now, sleep=clock.sleep)
        self.assertEqual(result["count"], 40)
        self.assertEqual(set(sent), {1300})

    def test_supported_values_and_range(self):
        self.assertEqual(rc1_values(1000)[0], 1000)
        self.assertEqual(rc1_values(2000)[0], 2000)
        with self.assertRaises(ValueError):
            rc1_values(999)
        with self.assertRaises(ValueError):
            rc1_values(2001)

    def test_transmission_exception_is_reported(self):
        def fail(_pwm):
            raise RuntimeError("serial failed")
        clock = FakeClock()
        result = transmit_fixed_pwm(fail, 1500, duration=2., frequency_hz=20., clock=clock.now, sleep=clock.sleep)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["errors"], ["serial failed"])


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class FakeMaster:
    target_system = 42
    target_component = 1

    def __init__(self):
        self.call = None
        self.mav = self

    def rc_channels_override_send(self, *args):
        self.call = args


if __name__ == "__main__":
    unittest.main()
