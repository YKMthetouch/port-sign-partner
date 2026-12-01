"""Offline locomotion tests: fake clock/SDK/pipes, no subprocess or network."""
from copy import deepcopy
import io
import math
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from arm_clock import CLOCK_ID
from locomotion_worker import (LocomotionWorker, MockLocoTransport, LiveLocoTransport,
    InputMailbox, motion_plan, REMOTE_LEASE_SECONDS, MAX_DURATION_SECONDS)
from locomotion_client import LocomotionClient


class Clock:
    def __init__(self):self.t=100.
    def __call__(self):return self.t
    def advance(self,dt):self.t+=dt


class SDK:
    source='fake_sdk'
    def __init__(self,clock):
        self.clock=clock;self.calls=[];self.fsm=(0,501);self.codes=[]
        self.fsm_hook=None;self.velocity_hook=None
    def GetFsmId(self):
        self.calls.append(('fsm',self.clock()))
        if self.fsm_hook:self.fsm_hook()
        return self.fsm
    def SetVelocity(self,*values):
        self.calls.append(('velocity',self.clock(),values))
        if self.velocity_hook:self.velocity_hook(values)
        return self.codes.pop(0) if self.codes else 0
    def velocities(self):return [row for row in self.calls if row[0]=='velocity']


class WorkerTests(unittest.TestCase):
    def make(self,**options):
        clock=Clock();sdk=SDK(clock);acks=[]
        worker=LocomotionWorker(sdk,clock=clock,emit=acks.append,**options)
        return worker,sdk,clock,acks
    def request(self,clock,operation='move',identity='move-one',**fields):
        result={'version':1,'operation':operation,'request_id':identity,'session_id':'session-one','expires_at':clock()+.5}
        if operation=='move':result.update(direction='forward',source='text')
        result.update(fields);return result
    def heartbeat(self,worker,clock):
        worker.handle(self.request(clock,'heartbeat',expires_at=clock()+.3))

    def test_six_fixed_directions_are_bounded_nominal_and_finish_with_one_zero(self):
        expected={'forward':(.1,0.,0.),'backward':(-.1,0.,0.),'left':(0.,.1,0.),
                  'right':(0.,-.1,0.),'turn_left':(0.,0.,.15),'turn_right':(0.,0.,-.15)}
        for direction,velocity in expected.items():
            with self.subTest(direction=direction):
                w,s,c,a=self.make();fields={'angle_degrees':30} if 'turn_' in direction else {'distance_m':.30}
                w.handle(self.request(c,direction=direction,**fields));start=c()
                while w.active:
                    self.heartbeat(w,c);w.step();c.advance(.05)
                    self.assertLess(c()-start,MAX_DURATION_SECONDS+.2)
                calls=s.velocities();self.assertTrue(calls)
                self.assertTrue(all(row[2][:3]==velocity for row in calls[:-1]))
                self.assertEqual(calls[-1][2][:3],(0.,0.,0.))
                self.assertTrue(all(0<row[2][3]<=REMOTE_LEASE_SECONDS for row in calls))
                self.assertEqual(a[0]['status'],'accepted');self.assertEqual(a[-1]['status'],'finished_unverified')
                self.assertFalse(w.snapshot()['physical_motion_completed']);self.assertFalse(w.snapshot()['odometry_available'])
                self.assertEqual(len([x for x in s.calls if x[0]=='fsm']),1)
                self.assertGreaterEqual(min(b[1]-a[1] for a,b in zip(calls[:-2],calls[1:-1])),.099)

    def test_bad_parameters_camera_and_arbitrary_velocity_never_call_sdk(self):
        for fields in ({'direction':'dance'},{'distance_m':.31},{'distance_m':0},{'distance_m':.02},{'distance_m':float('nan')},
                       {'distance_m':True},{'direction':'turn_left','angle_degrees':31},
                       {'direction':'turn_left','angle_degrees':2},
                       {'direction':'turn_left','distance_m':.1},{'source':'camera'},{'vx':1.}):
            w,s,c,a=self.make();w.handle(self.request(c,**fields))
            self.assertEqual(s.calls,[]);self.assertEqual(a[-1]['status'],'rejected')

    def test_live_enable_and_fsm_gate_precede_every_velocity_send(self):
        w,s,c,a=self.make(mode='live');w.handle(self.request(c));self.assertEqual(s.calls,[])
        for fsm in ((0,500),(3104,None),(True,501),(0,'501')):
            w,s,c,a=self.make();s.fsm=fsm;w.handle(self.request(c));w.step()
            self.assertEqual(s.velocities(),[]);self.assertEqual(w.phase,'error')
        with patch('builtins.__import__',side_effect=AssertionError('No SDK import permitted')):
            with self.assertRaises(ValueError):LiveLocoTransport('192.168.123.99','unused',enable_locomotion_output=False)

    def test_owner_freeze_stops_once_and_expired_heartbeat_does_not_revive(self):
        w,s,c,a=self.make();w.handle(self.request(c));w.step();c.advance(.31);w.step()
        self.assertEqual(w.reason,'owner_lease_expired');self.assertEqual(len(s.velocities()),2)
        w.handle(self.request(c,'heartbeat',expires_at=c()-.1));w.step()
        self.assertEqual(len(s.velocities()),2);self.assertFalse(w.snapshot()['busy'])

    def test_cancel_during_fsm_prevents_first_nonzero_and_during_rpc_sends_zero(self):
        w,s,c,a=self.make();s.fsm_hook=w.cancel.set;w.handle(self.request(c));w.step()
        self.assertEqual(s.velocities(),[])
        w,s,c,a=self.make();w.handle(self.request(c))
        s.velocity_hook=lambda values:w.cancel.set() if any(values[:3]) else None
        w.step();self.assertEqual([x[2][:3] for x in s.velocities()],[(.1,0.,0.),(0.,0.,0.)])
        self.assertEqual(w.phase,'stopped_unverified')

    def test_failure_never_retries_nonzero_and_uncertain_transport_latches(self):
        for codes in ([3104,0],[0,3104]):
            w,s,c,a=self.make();s.codes=list(codes);w.handle(self.request(c));w.step()
            if w.active:w.cancel.set();w.step()
            self.assertTrue(w.requires_operator_check)
            count=len(s.velocities());w.cancel.clear()
            w.handle(self.request(c,identity='move-two'));w.step()
            self.assertEqual(len(s.velocities()),count);self.assertEqual(a[-1]['status'],'rejected')
            self.assertEqual(len([x for x in s.velocities() if any(x[2][:3])]),1)

    def test_expiry_and_delayed_fsm_cannot_start_late(self):
        w,s,c,a=self.make();w.handle(self.request(c,expires_at=c()-.1));self.assertEqual(s.calls,[])
        w,s,c,a=self.make();s.fsm_hook=lambda:c.advance(.4)
        w.handle(self.request(c));w.step();self.assertEqual(s.velocities(),[])

    def test_stop_dedup_eof_and_invalid_input_never_leave_nonzero_active(self):
        for ending in ('stop','eof','invalid'):
            w,s,c,a=self.make();request=self.request(c);w.handle(request);w.step()
            if ending=='stop':
                stop=self.request(c,'stop','stop-one');w.handle(stop);count=len(s.velocities());w.handle(stop)
                self.assertEqual(len(s.velocities()),count)
            elif ending=='eof':w.close()
            else:w.handle({'unexpected':'value'})
            self.assertFalse(w.active);self.assertEqual(s.velocities()[-1][2][:3],(0.,0.,0.))
            count=len(s.velocities());w.step();self.assertEqual(len(s.velocities()),count)

    def test_duplicate_move_and_busy_new_command_do_not_queue_or_restart(self):
        w,s,c,a=self.make();request=self.request(c);w.handle(request);w.step()
        w.handle(deepcopy(request));self.assertTrue(a[-1]['duplicate'])
        w.handle(self.request(c,identity='second'));self.assertEqual(a[-1]['reason'],'motion_busy_or_cancelled')
        w.close();count=len(s.velocities());w.handle(request);self.assertEqual(len(s.velocities()),count)

    def test_stop_uses_real_direct_velocity_code_and_does_not_change_fsm(self):
        sdk=SimpleNamespace(SetVelocity=lambda *args:7400,StopMove=lambda: self.fail('Wrapper masks return code'))
        transport=LiveLocoTransport.__new__(LiveLocoTransport);transport.client=sdk
        self.assertEqual(transport.SetVelocity(0,0,0,.35),7400)
        w,s,c,a=self.make();s.codes=[7400];w.handle(self.request(c,'stop','stop-one'))
        self.assertEqual(a[-1]['code'],7400);self.assertTrue(w.requires_operator_check)
        self.assertEqual([x[0] for x in s.calls],['velocity'])

    def test_mailbox_eof_parse_error_and_stop_cancel_without_sdk_access(self):
        for text in ('','{bad json}\n','x'*4097):
            event=threading.Event();inbox=InputMailbox(event);inbox.read(io.StringIO(text))
            self.assertTrue(event.is_set());self.assertTrue(inbox.closed)
        event=threading.Event();inbox=InputMailbox(event)
        inbox.read(io.StringIO('{"operation":"move"}\n{"operation":"stop"}\n'))
        self.assertEqual([x['operation'] for x in inbox.take()],['stop'])


class ClientTests(unittest.TestCase):
    def make(self):
        c=LocomotionClient('unused-python')
        c.process=SimpleNamespace(poll=lambda:None)
        c._ready_details={'ready':True}
        return c

    def test_construction_and_disabled_live_start_never_spawn_or_import_sdk(self):
        with patch('locomotion_client.subprocess.Popen',side_effect=AssertionError('No process starts')):
            LocomotionClient('unused-python')
            c=LocomotionClient('unused-python',mode='live',interface_address='192.168.123.99')
            with self.assertRaises(ValueError):c.start()

    def test_only_owner_tick_refreshes_and_stop_clears_unsent_move(self):
        c=self.make()
        with patch('locomotion_client.monotonic',return_value=10.):
            identity=c.move('forward','session-one')
            move=c._next_write();self.assertEqual(move['operation'],'move')
            heartbeat=c._next_write();self.assertEqual(heartbeat['expires_at'],10.3)
            self.assertIsNone(c._next_write())
        with patch('locomotion_client.monotonic',return_value=10.1):
            self.assertIsNone(c._next_write());c.tick();self.assertEqual(c._next_write()['expires_at'],10.4)
            stop=c.stop('session-one');c.tick()
            self.assertEqual(c._next_write()['operation'],'stop');self.assertIsNone(c._next_write())
            self.assertEqual(c.stop('session-one'),stop)
        self.assertTrue(c.snapshot()['busy']);self.assertIsNotNone(identity)

    def test_client_language_gate_busy_guard_and_ack_identity(self):
        c=self.make()
        with self.assertRaises(ValueError):c.move('forward','session-one',source='camera')
        identity=c.move('turn_left','session-one',angle_degrees=15,source='voice')
        with self.assertRaises(RuntimeError):c.move('right','session-one')
        ack={'type':'ack','version':1,'mode':'mock','operation':'move','session_id':'session-one',
             'request_id':'other','status':'finished_unverified','physical_motion_completed':False}
        c._accept_response(ack);self.assertEqual(c._move_request,identity)
        ack['request_id']=identity;c._accept_response(ack)
        self.assertIsNone(c._move_request);self.assertEqual(len(c.poll()),1)

    def test_status_clock_and_staleness_stop_owner_permission(self):
        c=self.make();c.move('forward','session-one')
        with patch('locomotion_client.monotonic',return_value=10.):
            status={'type':'status','version':1,'mode':'mock','at':10.,'phase':'moving','busy':True,
                    'physical_motion_completed':False}
            c._accept_response(status)
            with self.assertRaises(ValueError):c._accept_response(status)
        with patch('locomotion_client.monotonic',return_value=10.6):
            c.tick();self.assertIsNone(c._heartbeat)
            self.assertEqual(c.snapshot()['error'],'Locomotion status lost')
            self.assertTrue(c.snapshot()['requires_operator_check'])
            self.assertIsNone(c._next_write())

    def test_stop_pending_is_explicit_and_cancellation_discards_unsent_move(self):
        c=self.make();c.move('forward','session-one');move=c._next_write()
        self.assertTrue(c._still_current(move));c.stop('session-one')
        self.assertFalse(c._still_current(move))
        self.assertTrue(c.snapshot()['stop_pending'])
        self.assertEqual(c._next_write()['operation'],'stop')
        self.assertIsNone(c._next_write())


if __name__=='__main__':unittest.main()
