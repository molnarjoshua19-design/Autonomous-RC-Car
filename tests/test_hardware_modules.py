from __future__ import annotations
import unittest
import time
from types import SimpleNamespace
from control.steering_rate_limiter import SteeringRateLimiter
from hardware.pwm_mapping import SteeringPWMMapper
from hardware.pixhawk_steering import PixhawkSteering
from hardware.pixhawk_connection import PixhawkConnection

class FakeMav:
 def __init__(self):self.calls=[]
 def rc_channels_override_send(self,*args):self.calls.append(args)
class FakeConnection:
 def __init__(self):self.target_system=1;self.target_component=1;self.mav=FakeMav()
 def wait_heartbeat(self,timeout): return SimpleNamespace(autopilot=3,type=10)
 def motors_armed(self): return False
 def close(self): pass
 def recv_match(self,*args,**kwargs): return None
class FakeStatus:
 master=None
 def status(self):return {'is_ardurover':True}
 def read_rc_channels(self):return None
 def close(self):pass

class HardwareTests(unittest.TestCase):
 def test_dry_run_repeated_commands_always_calculate_pwm(self):
  mapper=SteeringPWMMapper(1000,1500,2000,max_normalized_magnitude=.2)
  s=PixhawkSteering(FakeStatus(),mapper=mapper,rate_limiter=SteeringRateLimiter(None),dry_run=True)
  results=[s.update(value,index*.1) for index,value in enumerate((0.,.1,.2,0.,-.1,-.2,0.))]
  self.assertEqual([r['pwm'] for r in results],[1500,1550,1600,1500,1450,1400,1500])
  self.assertTrue(all(not r['transmitted'] and r['reason']=='dry_run' for r in results))

 def test_hardware_stale_command_keeps_diagnostic_pwm_and_releases(self):
  s=PixhawkSteering(FakeStatus(),mapper=SteeringPWMMapper(1000,1500,2000,max_normalized_magnitude=.2),dry_run=False,hardware_enabled=True,stale_timeout=.5)
  s.connection.master=FakeConnection()
  s.enabled=True
  s.update(0.,0.)
  result=s.update(.1,1.)
  self.assertEqual(result['reason'],'stale_command')
  self.assertEqual(result['pwm'],1550)
  self.assertFalse(s.enabled)

 def test_expiration_allows_explicit_second_command(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   source_system_id=1
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000,chan1_raw=1500,chan3_raw=1500)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False,'target_system':1,'target_component':1}
  connection=Gated()
  s=PixhawkSteering(connection,dry_run=False,hardware_enabled=True,stale_timeout=.5)
  s.enable(operator_confirmed=True)
  self.assertTrue(s.update(0.,0.)['transmitted'])
  s.expire_command()
  self.assertTrue(s.idle_after_expiration)
  s.enable(operator_confirmed=True)
  self.assertTrue(s.update(.1,1.)['transmitted'])

 def test_ch6_disable_latches_fault_and_releases(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   def __init__(self): self.ch6=2000
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=self.ch6,chan1_raw=1500,chan3_raw=1500)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False,'target_system':1,'target_component':1}
  connection=Gated()
  s=PixhawkSteering(connection,dry_run=False,hardware_enabled=True)
  s.enable(operator_confirmed=True)
  s.update(0.,0.)
  connection.ch6=1000
  self.assertEqual(s.watchdog(),'override_switch_disabled')
  self.assertFalse(s.enabled)
  with self.assertRaises(PermissionError): s.enable(operator_confirmed=True)

 def test_heartbeat_expiration_rejects_without_hiding_pwm(self):
  class Expired(FakeStatus):
   class Master:
    def time_since(self,name): return 10.
    target_system=1
    target_component=1
    mav=FakeMav()
   master=Master()
   heartbeat_timeout=5.
  s=PixhawkSteering(Expired(),mapper=SteeringPWMMapper(1000,1500,2000,max_normalized_magnitude=.2),dry_run=False,hardware_enabled=True)
  s.update(0.,0.)
  s.enabled=True
  result=s.update(.1,.1)
  self.assertEqual(result['reason'],'heartbeat_lost')
  self.assertEqual(result['pwm'],1550)

 def test_stale_rc_telemetry_does_not_trigger_takeover(self):
  class StaleRC(FakeStatus):
   def telemetry_age(self,name): return 2.
   def read_rc_channels(self): return SimpleNamespace(chan5_raw=2000)
  s=PixhawkSteering(StaleRC(),manual_takeover_channel=5,stale_timeout=.5)
  result=s.update(.1,0.)
  self.assertEqual(result['reason'],'dry_run')

 def test_rc_channels_use_raw_fields_and_chancount(self):
  message=SimpleNamespace(chancount=8,chan1_raw=1500,chan2_raw=1500,chan3_raw=1431,chan4_raw=1501,chan5_raw=1000,chan6_raw=2000,chan7_raw=1500,chan8_raw=1500,chan9_raw=1900)
  values=PixhawkConnection.rc_channel_values(message)
  self.assertEqual(values[:8],[1500,1500,1431,1501,1000,2000,1500,1500])
  self.assertEqual(values[8:], [None]*10)
  message.chan8_raw=0
  self.assertIsNone(PixhawkConnection.rc_channel_values(message)[7])
  self.assertEqual(PixhawkConnection.rc_channel_values(None), [None]*18)

 def test_mapping_and_reversal(self):
  m=SteeringPWMMapper(1100,1500,1800,max_normalized_magnitude=.2);self.assertEqual(m.to_pwm(0),1500);self.assertEqual(m.to_pwm(.2),1560);self.assertAlmostEqual(m.from_pwm(1500),0)
  self.assertEqual(SteeringPWMMapper(reversed=True).to_pwm(.1),SteeringPWMMapper().to_pwm(-.1))
 def test_rate_limiter(self):
  r=SteeringRateLimiter(2);self.assertEqual(r.update(0,0),0);self.assertAlmostEqual(r.update(1,.1),.2)
 def test_override_channel_and_dry_run(self):
  c=FakeConnection();s=PixhawkSteering(FakeStatus(),channel=3,dry_run=True);s.connection.master=c;s.connection.connected=True
  x=s.update(.1,0);self.assertFalse(x['transmitted']);self.assertFalse(c.mav.calls)
  s.dry_run=False;s.hardware_enabled=True;s.enabled=True;s.update(.1,.1);self.assertEqual(c.mav.calls[-1][4],s.mapper.to_pwm(.1));self.assertEqual(c.mav.calls[-1][2],65535)

 def test_override_uses_eight_channels_and_ignores_throttle(self):
  c=FakeConnection();s=PixhawkSteering(FakeStatus(),channel=1,dry_run=False,hardware_enabled=True)
  s.connection.master=c;s.enabled=True
  s.update(.25, 0.)
  call=c.mav.calls[-1]
  self.assertEqual(len(call), 10)  # target ids plus CH1..CH8
  self.assertEqual(call[2], s.mapper.to_pwm(.25))
  self.assertEqual(call[4], 65535)  # RC3 is ignored, never throttle

 def test_transmission_events_distinguish_steering_and_release(self):
  c=FakeConnection();s=PixhawkSteering(FakeStatus(),channel=1,dry_run=False,hardware_enabled=True)
  s.connection.master=c;s.enabled=True
  s.update(.2, 0.)
  s.release_override("perception_invalid")
  self.assertEqual(s.transmitted_count, 1)
  self.assertEqual([event["kind"] for event in s.transmission_events], ["steering", "release"])
  self.assertEqual(s.transmission_events[0]["outcome"], "sent")
  self.assertEqual(s.transmission_events[1]["outcome"], "released")

 def test_telemetry_stats_track_intervals_and_sequence_gaps(self):
  c=PixhawkConnection(connection=SimpleNamespace(target_system=1,target_component=1))
  def message(name, sequence):
   return SimpleNamespace(get_type=lambda: name, get_seq=lambda: sequence,
                          get_srcSystem=lambda: 42, get_srcComponent=lambda: 1)
  c._record_message(message("RC_CHANNELS", 10))
  time.sleep(.001)
  c._record_message(message("RC_CHANNELS", 12))
  diagnostics=c.telemetry_diagnostics()
  self.assertEqual(diagnostics["message_counts"]["RC_CHANNELS"], 2)
  self.assertEqual(diagnostics["sequence_gaps"]["42:1"], 1)
  self.assertGreater(diagnostics["message_max_intervals"]["RC_CHANNELS"], 0.)

 def test_partner_calibration_is_continuous(self):
  mapper=SteeringPWMMapper.from_profile('partner')
  self.assertEqual([mapper.to_pwm(v) for v in (-1., -.75, -.5, -.25, 0., .25, .5, .75, 1.)],
                   [1300, 1350, 1400, 1450, 1500, 1550, 1600, 1650, 1700])

 def test_vehicle_calibration_maps_full_normalized_range(self):
  mapper=SteeringPWMMapper.from_profile('original')
  self.assertEqual([mapper.to_pwm(v) for v in (-1., -.5, 0., .5, 1.)],
                   [1000, 1250, 1500, 1750, 2000])

 def test_rate_limiter_progresses_across_transmissions(self):
  mapper=SteeringPWMMapper.from_profile('original')
  limiter=SteeringRateLimiter(1.5)
  s=PixhawkSteering(FakeStatus(), mapper=mapper, rate_limiter=limiter, dry_run=True)
  values=[s.update(desired, timestamp)["normalized"] for desired, timestamp in ((0., 0.), (1., .05), (1., .10), (1., .15))]
  self.assertAlmostEqual(values[0], 0.)
  self.assertAlmostEqual(values[1], .075)
  self.assertAlmostEqual(values[2], .15)
  self.assertAlmostEqual(values[3], .225)

 def test_original_calibration_profile_remains_available(self):
  mapper=SteeringPWMMapper.from_profile('original')
  self.assertEqual((mapper.minimum_pwm, mapper.trim_pwm, mapper.maximum_pwm), (1000, 1500, 2000))
 def test_release(self):
  c=FakeConnection();s=PixhawkSteering(FakeStatus(),channel=2,dry_run=False,hardware_enabled=True);s.connection.master=c;s.enabled=True;s.release_override();self.assertEqual(c.mav.calls[-1][3],0);self.assertEqual(c.mav.calls[-1][2],65535)
 def test_connection_and_heartbeat_timeout(self):
  c=FakeConnection(); info=PixhawkConnection(connection=c).connect(); self.assertTrue(info['is_ardurover'])
  with self.assertRaises(TimeoutError): PixhawkConnection(connection=SimpleNamespace(wait_heartbeat=lambda timeout: None)).connect()
 def test_manual_takeover(self):
  class Manual(FakeStatus):
   def read_rc_channels(self): return SimpleNamespace(chan5_raw=1900)
  c=FakeConnection();s=PixhawkSteering(Manual(),channel=1,manual_takeover_channel=5);s.connection.master=c;self.assertEqual(s.update(.1,0)['reason'],'manual_takeover')
 def test_stale_command_is_rejected(self):
  c=FakeConnection();s=PixhawkSteering(FakeStatus(),channel=1,stale_timeout=.1,dry_run=False,hardware_enabled=True);s.connection.master=c;s.enabled=True;s.update(.1,0);self.assertEqual(s.update(.2,.2)['reason'],'stale_command')

 def test_rc_freshness_is_independent_from_command_freshness(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   def telemetry_age(self,name): return 0.6 if name == 'RC_CHANNELS' else 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  with self.assertRaises(PermissionError) as ctx:
   PixhawkSteering(Gated(), stale_timeout=.1, rc_telemetry_stale_timeout=.5,
                   dry_run=False, hardware_enabled=True).enable(operator_confirmed=True)
  self.assertEqual(str(ctx.exception), 'rc6_telemetry_stale')

 def test_fresh_rc6_allows_enable_with_heartbeat_threshold(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   heartbeat_timeout=0.2
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  connection=Gated()
  s=PixhawkSteering(connection, heartbeat_stale_timeout=2.5,
                    rc_telemetry_stale_timeout=.75, dry_run=False,
                    hardware_enabled=True)
  s.enable(operator_confirmed=True)
  self.assertTrue(s.enabled)

 def test_poll_available_drains_without_blocking(self):
  class Receiver:
   def __init__(self):
    self.messages=[SimpleNamespace(get_type=lambda:'RC_CHANNELS'), SimpleNamespace(get_type=lambda:'SERVO_OUTPUT_RAW')]
   def recv_match(self, **kwargs):
    return self.messages.pop(0) if self.messages else None
  receiver=Receiver()
  connection=PixhawkConnection(connection=receiver)
  self.assertEqual(connection.poll_available(max_messages=8), 2)
  self.assertEqual(connection.message_counts['RC_CHANNELS'], 1)
  self.assertEqual(connection.message_counts['SERVO_OUTPUT_RAW'], 1)

 def test_authorized_refresh_preserves_absolute_deadline(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  s=PixhawkSteering(Gated(), dry_run=False, hardware_enabled=True,
                    stale_timeout=.5, command_duration=3.)
  s.enable(operator_confirmed=True)
  first=s.update(.2, 0.)
  deadline=s.command_expiration_time
  second=s.refresh(.2, .1)
  self.assertTrue(first['transmitted'])
  self.assertTrue(second['transmitted'])
  self.assertEqual(s.command_expiration_time, deadline)
  self.assertEqual(len(s.connection.master.mav.calls), 2)

 def test_refresh_stale_watchdog_releases_override(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  s=PixhawkSteering(Gated(), dry_run=False, hardware_enabled=True,
                    stale_timeout=.5, command_duration=3.)
  s.enable(operator_confirmed=True)
  s.update(.1, 0.)
  self.assertTrue(s.refresh(.1, .1)['transmitted'])
  result=s.refresh(.1, .7)
  self.assertEqual(result['reason'], 'stale_command')
  self.assertFalse(s.enabled)
  self.assertEqual(s.last_release_reason, 'command_expired')

 def test_refresh_manual_takeover_releases_override(self):
  class Gated(FakeStatus):
   master=FakeConnection()
   def __init__(self): self.manual=1000
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan5_raw=self.manual, chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  connection=Gated()
  s=PixhawkSteering(connection, manual_takeover_channel=5, dry_run=False,
                    hardware_enabled=True, command_duration=3.)
  s.enable(operator_confirmed=True)
  s.update(.1, 0.)
  connection.manual=1900
  result=s.refresh(.1, .1)
  self.assertEqual(result['reason'], 'manual_takeover')
  self.assertFalse(s.enabled)

 def test_refresh_heartbeat_loss_releases_override(self):
  class Gated(FakeStatus):
   class Master(FakeConnection):
    def time_since(self,name): return 0.
   master=Master()
   def telemetry_age(self,name): return 0.
   def read_rc_channels(self): return SimpleNamespace(chan6_raw=2000)
   def status(self): return {'is_ardurover':True,'mode':'MANUAL','armed':False}
  connection=Gated()
  s=PixhawkSteering(connection, dry_run=False, hardware_enabled=True,
                    command_duration=3.)
  s.enable(operator_confirmed=True)
  s.update(.1, 0.)
  connection.master.time_since=lambda name: 10.
  result=s.refresh(.1, .1)
  self.assertEqual(result['reason'], 'heartbeat_lost')
  self.assertFalse(s.enabled)

 def test_release_reason_is_recorded(self):
  c=FakeConnection(); s=PixhawkSteering(FakeStatus(), dry_run=False, hardware_enabled=True)
  s.connection.master=c; s.enabled=True
  s.release_override('operator_release')
  self.assertEqual(s.last_release_reason, 'operator_release')
if __name__=='__main__':unittest.main()

