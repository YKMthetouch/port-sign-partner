"""Fault injection against the real Worker/controller, with no SDK or sockets.

Synthetic registry/telemetry are explicit fixtures, not trained artifacts or
physical evidence. Tests target publication and timing failures hidden by an
instantaneous successful transport.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import learned_arm_worker as worker_module
from learned_arm_worker import Worker, MockTransport, AsyncEmitter
from test_learned_arm_backend import fixture
from learned_arm_backend import FADE_SECONDS


class FakeRegistry:
    def __init__(self,*args,**kwargs):
        self.artifact=fixture()
        self.binding={'intent':'HOIST_UP','artifact_sha256':'a'*64,'test_fixture_only':True}
    def load(self,*args,**kwargs):return deepcopy(self.binding),deepcopy(self.artifact)
    def resolve(self,*args,**kwargs):return deepcopy(self.binding)


class FaultTransport(MockTransport):
    def __init__(self,clock):
        super().__init__('g1_29_arms14')
        self.clock=clock;self.initialization_delay=0.;self.output_prepared=False
        self.history=[];self.failed=[];self.fail=lambda packet:False
        self.freeze_state=False;self.changed_mode=False
    def prepare_output(self):
        self.clock[0]+=self.initialization_delay
        self.output_prepared=True
    def poll(self,now):
        if self.freeze_state:return list(self.samples)
        values=super().poll(now)
        if self.changed_mode and values:values[-1][0]['mode_machine']=4
        return values
    def publish(self,packet):
        if not self.output_prepared:raise AssertionError('Output not prepared')
        if self.fail(packet):
            self.failed.append(deepcopy(packet))
            raise OSError('synthetic publication failure')
        self.history.append(deepcopy(packet))
        return super().publish(packet)


class WorkerFaultTests(unittest.TestCase):
    def test_measured_state_keeps_freshness_separate_after_terminal_release(self):
        self.start();self.request('cancel');self.advance(self.release_cycles)
        state=self.worker.status(self.now[0])
        self.assertEqual(state['controller']['phase'],'cancelled_unverified')
        self.assertTrue(state['measured_arm']['fresh'])
        self.assertEqual(state['measured_arm']['source'],'mock_fixture')
        self.assertEqual(len(state['measured_arm']['q']),14)
        self.assertFalse(self.worker.status(self.now[0]+.2)['measured_arm']['fresh'])

    def test_changed_source_requires_new_worker_before_preparation(self):
        with patch.object(worker_module.Path,'read_bytes',return_value=b'changed source'):
            with self.assertRaisesRegex(ValueError,'Arm runtime code changed'):
                self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)
        self.assertEqual(self.transport.packet_count,0)

    def setUp(self):
        self.now=[100.]
        self.clock_patch=patch.object(worker_module,'monotonic',lambda:self.now[0])
        self.clock_patch.start();self.addCleanup(self.clock_patch.stop)
        self.registry_patch=patch.object(worker_module,'LearnedArmRegistry',FakeRegistry)
        self.registry_patch.start();self.addCleanup(self.registry_patch.stop)
        self.emit_patch=patch.object(worker_module,'emit')
        self.emit_patch.start();self.addCleanup(self.emit_patch.stop)
        self.transport=FaultTransport(self.now)
        args=SimpleNamespace(mode='mock',profile='g1_29_arms14',manifest=None,labels=None,enable_arm_output=False)
        self.worker=Worker(args,transport=self.transport)
        self.request_index=0
        self.release_cycles=math.ceil(FADE_SECONDS/.02)+12
        for _ in range(12):self.advance()
        self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)

    def request(self,operation,**fields):
        self.request_index+=1
        value={'version':1,'operation':operation,'session_id':'fixture-session','expires_at':self.now[0]+4,**fields}
        if operation!='heartbeat':value['request_id']='fixture-'+str(self.request_index)
        self.worker.handle(value,self.now[0])

    def advance(self,count=1,heartbeat=True):
        for _ in range(count):
            self.now[0]+=.02
            if heartbeat and self.worker.controller:self.worker.controller.heartbeat(self.now[0])
            self.worker.step(self.now[0])

    def start(self):self.request('start',artifact_sha256='a'*64)

    def test_sdk_initialization_delay_precedes_timed_start(self):
        self.assertFalse(self.transport.output_prepared)
        self.assertEqual(self.transport.packet_count,0)
        before=self.now[0];self.transport.initialization_delay=.2
        self.start()
        self.assertAlmostEqual(self.worker.controller._start_at,before+.2)
        self.advance()
        self.assertEqual(self.worker.controller.phase,'acquiring')
        self.assertIsNone(self.worker.controller.reason)
        self.assertGreater(self.transport.history[-1]['motor_cmd'][29]['q'],0)

    def test_live_enabled_prepare_prewarms_without_publishing_then_start_rechecks(self):
        self.worker.args.mode='live';self.worker.args.enable_arm_output=True
        self.worker.registry.binding['rest_mode_machine']=3
        self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)
        self.assertTrue(self.transport.output_prepared)
        self.assertEqual(self.transport.packet_count,0)
        self.assertEqual(self.transport.history,[])
        with patch.object(self.transport,'condition',return_value={'verified':False}):
            with self.assertRaisesRegex(ValueError,'condition must be verified'):
                self.start()
        self.assertEqual(self.transport.packet_count,0)
        self.assertEqual(self.worker.controller.phase,'idle')

    def test_live_readonly_or_failed_prepare_never_prewarms_writer(self):
        self.worker.args.mode='live';self.worker.args.enable_arm_output=False
        self.worker.registry.binding['rest_mode_machine']=3
        self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)
        self.assertFalse(self.transport.output_prepared)
        self.worker.args.enable_arm_output=True
        with patch.object(self.transport,'condition',return_value={'verified':False}):
            with self.assertRaisesRegex(ValueError,'condition not ready'):
                self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)
        self.assertFalse(self.transport.output_prepared)
        self.assertEqual(self.transport.packet_count,0)

    def test_start_expiry_rechecked_after_output_preparation(self):
        self.transport.initialization_delay=4.1
        with self.assertRaisesRegex(ValueError,'expired during output preparation'):self.start()
        self.assertEqual(self.transport.packet_count,0)
        self.assertEqual(self.worker.controller.phase,'idle')

    def test_mid_motion_publication_failure_releases_last_accepted_target(self):
        self.start();self.advance(85)
        accepted=deepcopy(self.transport.history[-1])
        pending_failure=[True]
        def fail_once(packet):
            if pending_failure[0]:pending_failure[0]=False;return True
            return False
        self.transport.fail=fail_once
        boundary=len(self.transport.history)
        self.advance()
        self.assertTrue(self.worker.output_fault)
        self.assertEqual(self.worker.controller.phase,'releasing')
        self.advance(self.release_cycles)
        self.assertEqual(self.worker.controller.phase,'cancelled_unverified')
        for packet in self.transport.history[boundary:]:
            for joint in self.worker.controller.profile.sdk_indices:
                self.assertEqual(packet['motor_cmd'][joint],accepted['motor_cmd'][joint])
        self.assertEqual(self.transport.history[-1]['motor_cmd'][29]['q'],0)
        with self.assertRaisesRegex(ValueError,'new onsite session'):
            self.request('prepare',intent='HOIST_UP',artifact_sha256='a'*64)

    def test_failed_last_zero_cannot_report_completed(self):
        self.start()
        once=[True]
        def fail_final(packet):
            if (once[0] and self.worker.controller.phase=='releasing'
                    and packet['motor_cmd'][29]['q']==0 and self.worker.controller._terminal_zero_count==2):
                once[0]=False;return True
            return False
        self.transport.fail=fail_final
        self.advance(220+self.release_cycles)
        self.assertEqual(len(self.transport.failed),1)
        self.assertEqual(self.worker.controller.phase,'cancelled_unverified')
        self.assertTrue(self.worker.output_fault)
        self.assertFalse(self.worker.status(self.now[0])['physical_motion_completed'])

    def test_all_release_zero_writes_failing_end_failed_bounded(self):
        self.start()
        self.transport.fail=lambda p:self.worker.controller.phase=='releasing' and p['motor_cmd'][29]['q']==0
        self.advance(320+self.release_cycles)
        self.assertGreater(len(self.transport.failed),3)
        self.assertEqual(self.worker.controller.phase,'failed_unverified')
        self.assertFalse(self.worker.active())
        self.assertTrue(self.worker.output_fault)

    def test_expired_parent_lease_releases_despite_new_telemetry(self):
        self.start();self.advance(85)
        self.advance(self.release_cycles+20,heartbeat=False)
        self.assertEqual(self.worker.controller.phase,'cancelled_unverified')
        self.assertIn('lease expired',self.worker.controller.reason)
        self.assertEqual(self.transport.history[-1]['motor_cmd'][29]['q'],0)

    def test_stale_telemetry_and_changed_mode_both_prevent_continuation(self):
        self.start();self.advance(85)
        before=self.worker.controller.snapshot()['frame']
        self.transport.freeze_state=True
        self.advance(self.release_cycles+10)
        self.assertEqual(self.worker.controller.phase,'cancelled_unverified')
        self.assertLessEqual(self.worker.controller.snapshot()['frame'],before+5)

    def test_changed_mode_invalidates_session_and_releases(self):
        self.start();self.advance(85)
        self.transport.changed_mode=True
        self.advance(self.release_cycles+10)
        self.assertTrue(self.worker.controller.guard.invalidated)
        self.assertEqual(self.worker.controller.phase,'cancelled_unverified')
        self.assertEqual(self.transport.history[-1]['motor_cmd'][29]['q'],0)


class EmitterFaultTests(unittest.TestCase):
    def test_worker_main_releases_on_broken_or_blocked_status_writer(self):
        # Actual child runs main, command reader, emitter, worker and lease loop.
        # Its transport/registry are explicitly synthetic and sockets are denied
        # by main's existing mock audit hook. Only test-result files are written.
        bootstrap=r'''
import sys,time,json,os
from pathlib import Path
from copy import deepcopy
root,output,kind=sys.argv[1:4]
sys.path[:0]=[root,str(Path(root)/'tests')]
import learned_arm_worker as m
from test_learned_arm_backend import fixture
fault=[False]
report=Path(output)
class Registry:
    def __init__(self,*a,**k):self.artifact=fixture();self.binding={'intent':'HOIST_UP','artifact_sha256':'a'*64,'test_fixture_only':True}
    def load(self,*a,**k):return deepcopy(self.binding),deepcopy(self.artifact)
    def resolve(self,*a,**k):return deepcopy(self.binding)
original=m.MockTransport
class Transport(original):
    def __init__(self,*a):
        super().__init__(*a);self.last_weight=None;self.positive=False;self.first_output_error=None
        report.with_suffix('.ready').write_text('explicit test fixture')
    def poll(self,now):
        self.first_output_error=self.first_output_error or m.EMITTER.failure(now)
        return super().poll(now)
    def publish(self,p):
        result=super().publish(p);self.last_weight=p['motor_cmd'][29]['q']
        if self.last_weight>.1:self.positive=True;fault[0]=True
        return result
    def close(self):
        report.write_text(json.dumps({'test_fixture_only':True,'last_weight':self.last_weight,
            'positive_weight_seen':self.positive,'packets':self.packet_count,
            'output_error':m.EMITTER.failure(m.monotonic()),'first_output_error':self.first_output_error,
            'physical_completed':False}))
original_write=os.write
def injected_write(fd,data):
    if fault[0]:
        if kind=='stall':time.sleep(.85)
        raise BrokenPipeError('synthetic test parent output failure')
    return original_write(fd,data)
m.LearnedArmRegistry=Registry;m.MockTransport=Transport;m.os.write=injected_write
sys.argv=['fault-main','--mode','mock','--profile','g1_29_arms14']
m.main()
'''
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('broken','stall'):
                with self.subTest(kind=kind):
                    report=Path(folder)/(kind+'.json')
                    root=Path(__file__).resolve().parents[1]
                    process=subprocess.Popen([sys.executable,'-u','-c',bootstrap,str(root),str(report),kind],
                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    # Consume normal output so the injected failure, rather
                    # than an accidentally full Windows pipe, is exercised.
                    drain=threading.Thread(target=lambda:process.stdout.read(),daemon=True)
                    drain.start()
                    try:
                        deadline=time.monotonic()+3
                        while time.monotonic()<deadline and not report.with_suffix('.ready').exists():time.sleep(.01)
                        self.assertTrue(report.with_suffix('.ready').exists())
                        time.sleep(.35)
                        for operation in ('prepare','start'):
                            request={'version':1,'operation':operation,'request_id':operation,
                                'session_id':'fixture-only','expires_at':worker_module.monotonic()+4,'artifact_sha256':'a'*64}
                            if operation=='prepare':request['intent']='HOIST_UP'
                            process.stdin.write((json.dumps(request)+'\n').encode());process.stdin.flush()
                            if operation=='prepare':time.sleep(.1)
                        # Do not close stdin: output failure itself must trigger release.
                        code=process.wait(timeout=5)
                        result=json.loads(report.read_text())
                        self.assertTrue(result['test_fixture_only'])
                        self.assertTrue(result['positive_weight_seen'])
                        self.assertEqual(result['last_weight'],0)
                        self.assertGreater(result['packets'],10)
                        self.assertTrue(result['output_error'])
                        self.assertIn('BrokenPipeError' if kind=='broken' else 'stalled',result['first_output_error'])
                        self.assertFalse(result['physical_completed'])
                        diagnostics=process.stderr.read().decode('utf8',errors='replace')
                        self.assertEqual(code,0,{'result':result,'stderr':diagnostics})
                    finally:
                        if process.poll() is None:process.kill();process.wait(timeout=2)
                        drain.join(timeout=1)
                        for pipe in (process.stdin,process.stdout,process.stderr):pipe.close()

    def test_broken_parent_pipe_is_detected_without_raising_in_submit(self):
        with patch.object(worker_module.os,'write',side_effect=BrokenPipeError('synthetic parent exit')):
            emitter=AsyncEmitter(-1)
            emitter.submit({'type':'status','at':worker_module.monotonic()})
            emitter.thread.join(timeout=1)
            self.assertFalse(emitter.thread.is_alive())
            self.assertIn('BrokenPipeError',emitter.failure(worker_module.monotonic()))

    def test_pipe_stall_does_not_block_submit_or_keep_unbounded_status_queue(self):
        entered=threading.Event();release=threading.Event()
        def stall(fd,data):
            entered.set();release.wait(timeout=2)
            raise BrokenPipeError('end synthetic blocked pipe')
        with patch.object(worker_module.os,'write',stall):
            emitter=AsyncEmitter(-1)
            try:
                emitter.submit({'type':'status','at':worker_module.monotonic()})
                self.assertTrue(entered.wait(timeout=1))
                start=time.monotonic()
                for sequence in range(1000):emitter.submit({'type':'status','sequence':sequence})
                self.assertLess(time.monotonic()-start,.2)
                self.assertEqual(emitter.latest['sequence'],999)
                self.assertEqual(emitter.acks.qsize(),0)
                self.assertEqual(emitter.failure(emitter.busy_since+.51),'Arm output pipe stalled')
            finally:release.set();emitter.thread.join(timeout=1)
        self.assertFalse(emitter.thread.is_alive())


if __name__=='__main__':unittest.main()
