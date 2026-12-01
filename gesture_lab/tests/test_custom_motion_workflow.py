"""Real registry hashes and in-memory RPCs only; no device/network imports."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from custom_motion_registry import CustomMotionRegistry, RegistryError, FLAGS, unset_binding
from custom_motion_workflow import CustomMotionWorkflow
from intent_commands import INTENTS


class Clock:
    def __init__(self):self.value=0.0
    def __call__(self):return self.value
    def advance(self,n):self.value+=n


class Bridge:
    def __init__(self):self.requests=[];self.responses=[];self.busy=False;self.ready=True;self.polls=0
    def snapshot(self):return {'ready':self.ready,'busy':self.busy,'mode':'mock','source':'mock_sdk'}
    def submit(self,request):
        if self.busy:raise AssertionError('multiple inflight requests')
        self.requests.append(deepcopy(request));self.busy=True
    def reply(self,**fields):
        request=self.requests[-1]
        response={k:request[k] for k in ('version','session_id','proposal_id','request_id','operation')}
        response.update(status='ok',code=0,source='mock_sdk',api_called=False,physical_motion_completed=False)
        response.update(fields);self.responses.append(response)
    def poll(self):
        self.polls+=1
        values,self.responses=self.responses,[]
        if values:self.busy=False
        return values


class Fixture(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.motion=self.root/'motion';self.motion.mkdir()
        self.runs=self.root/'runs';(self.runs/'trained_run').mkdir(parents=True)
        self.source=self.motion/'capture.zip';self.source.write_bytes(b'captured source fixture')
        self.checkpoint=self.runs/'trained_run/policy.json';self.checkpoint.write_bytes(b'trained checkpoint fixture')
        self.trained=self.runs/'trained_run/learned-motion.json';self.trained.write_bytes(b'trained motion fixture')
        self.binding=unset_binding()
        self.binding.update({key:True for key in FLAGS})
        self.binding.update(capsule_id='capture',archive_sha256=self.sha(self.source),robot_action_name='fixture_move_left',
            duration_seconds=2.0,confirmed_by='fixture reviewer',training_run_id='trained_run',
            checkpoint_path='trained_run/policy.json',checkpoint_sha256=self.sha(self.checkpoint),
            trained_motion_path='trained_run/learned-motion.json',trained_motion_sha256=self.sha(self.trained))
        self.config=self.root/'registry.json'
        self.write()
        self.registry=CustomMotionRegistry(self.config,self.motion,self.runs)
        self.clock=Clock();self.bridge=Bridge()
        self.flow=CustomMotionWorkflow(self.bridge,self.registry,clock=self.clock)
    @staticmethod
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    def write(self):
        bindings={intent:unset_binding() for intent in INTENTS};bindings['MOVE_LEFT']=self.binding
        self.config.write_text(json.dumps({'version':1,'bindings':bindings}),encoding='utf-8')
    def start(self,source='text',identity='request1'):
        return self.flow.start('MOVE_LEFT',source,identity,'session1')
    def inventory(self):
        self.bridge.reply(custom_actions=[{'name':'fixture_move_left','duration_seconds':2.0}]);self.flow.tick()
    def audio(self):
        self.bridge.reply(audio_duration_seconds=1.5);self.flow.tick()


class RegistryTests(Fixture):
    def test_all_review_flags_and_training_artifact_hashes_are_required(self):
        self.assertEqual(self.registry.resolve('MOVE_LEFT')['training_run_id'],'trained_run')
        for flag in FLAGS:
            with self.subTest(flag=flag):
                self.binding[flag]=False;self.write()
                with self.assertRaisesRegex(RegistryError,'trained_motion_not_verified'):self.registry.resolve('MOVE_LEFT')
                self.binding[flag]=True
        self.write()
        for path in (self.source,self.checkpoint,self.trained):
            with self.subTest(path=path.name):
                original=path.read_bytes();path.write_bytes(original+b'changed')
                with self.assertRaisesRegex(RegistryError,'artifact_hash_mismatch'):self.registry.resolve('MOVE_LEFT')
                path.write_bytes(original)
    def test_unbound_and_invalid_paths_never_resolve(self):
        with self.assertRaisesRegex(RegistryError,'motion_unbound'):self.registry.resolve('HOIST_UP')
        self.binding['trained_motion_path']='../outside.json';self.write()
        with self.assertRaisesRegex(RegistryError,'artifact_path_invalid'):self.registry.resolve('MOVE_LEFT')
        self.config.write_text('{"version":1,"version":1}',encoding='utf-8')
        self.assertFalse(any(item['available'] for item in self.registry.snapshot()['bindings']))
    def test_production_defaults_are_all_unbound(self):
        entries=CustomMotionRegistry().snapshot()['bindings']
        self.assertEqual(len(entries),7)
        self.assertTrue(all(not item['available'] and item['reason']=='motion_unbound' for item in entries))


class WorkflowTests(Fixture):
    def test_all_sources_list_echo_wait_execute_duration_and_no_repeat(self):
        for source in ('text','voice','camera'):
            with self.subTest(source=source):
                self.clock=Clock();self.bridge=Bridge();self.flow=CustomMotionWorkflow(self.bridge,self.registry,clock=self.clock)
                self.start(source);self.assertEqual(self.bridge.requests[-1]['operation'],'custom_list')
                self.inventory();self.assertEqual(self.bridge.requests[-1]['operation'],'play_audio')
                self.audio();self.clock.advance(1.49);self.flow.tick();self.assertEqual(len(self.bridge.requests),2)
                self.clock.advance(.02);self.flow.tick();self.assertEqual(self.bridge.requests[-1]['operation'],'custom_execute')
                self.assertEqual(self.bridge.requests[-1]['payload'],{'name':'fixture_move_left'})
                self.bridge.reply();self.flow.tick();self.clock.advance(2.01);state=self.flow.tick()
                self.assertEqual(state['phase'],'finished_unverified');self.assertFalse(state['physical_motion_completed'])
                self.start(source);self.flow.tick();self.assertEqual(len(self.bridge.requests),3)
    def test_source_change_between_audio_and_motion_blocks_execution(self):
        self.start();self.inventory();self.audio();self.trained.write_bytes(b'changed learned artifact')
        self.clock.advance(2);state=self.flow.tick()
        self.assertEqual(state['reason'],'artifact_hash_mismatch')
        self.assertEqual([r['operation'] for r in self.bridge.requests],['custom_list','play_audio'])
    def test_missing_registration_or_wrong_duration_never_reaches_audio(self):
        for actions in ([],[{'name':'fixture_move_left','duration_seconds':99}],
                        [{'name':'fixture_move_left','duration_seconds':2}]*2):
            self.bridge=Bridge();self.flow=CustomMotionWorkflow(self.bridge,self.registry,clock=self.clock)
            self.start();self.bridge.reply(custom_actions=actions);state=self.flow.tick()
            self.assertEqual(state['phase'],'unavailable');self.assertEqual(len(self.bridge.requests),1)
    def test_stop_during_inflight_audio_has_priority_and_never_executes(self):
        self.start();self.inventory();state=self.flow.stop('view_disconnected')
        self.assertEqual(state['phase'],'stop_waiting_for_inflight');self.assertEqual(len(self.bridge.requests),2)
        self.bridge.reply(audio_duration_seconds=1);self.flow.tick()
        self.assertEqual(self.bridge.requests[-1]['operation'],'custom_stop')
        self.bridge.reply();state=self.flow.tick()
        self.assertEqual(state['phase'],'stopped_unverified');self.assertFalse(state['robot_emergency_stop_executed'])
        self.clock.advance(10);self.flow.tick();self.assertNotIn('custom_execute',[r['operation'] for r in self.bridge.requests])
    def test_stop_intents_never_resolve_or_execute_a_stop_gesture(self):
        for intent in ('STOP','EMERGENCY_STOP'):
            self.bridge=Bridge();self.flow=CustomMotionWorkflow(self.bridge,self.registry,clock=self.clock)
            self.flow.start(intent,'camera','stop1','session1')
            self.assertEqual([r['operation'] for r in self.bridge.requests],['custom_stop'])
    def test_stop_after_execute_submission_waits_for_ack_then_sends_only_stop(self):
        self.start();self.inventory();self.audio();self.clock.advance(2);self.flow.tick()
        self.assertEqual(self.bridge.requests[-1]['operation'],'custom_execute')
        self.flow.stop('source_changed');self.assertEqual(len(self.bridge.requests),3)
        self.bridge.reply();self.flow.tick()
        self.assertEqual(self.bridge.requests[-1]['operation'],'custom_stop')
        self.bridge.reply();self.flow.tick();self.clock.advance(10);self.flow.tick()
        self.assertEqual(len(self.bridge.requests),4)
        self.assertFalse(self.flow.snapshot()['physical_motion_completed'])
    def test_busy_commands_are_rejected_without_any_deferred_queue(self):
        self.start()
        result=self.flow.start('MOVE_LEFT','voice','request2','session1')
        self.assertEqual(result['start_rejected'],'workflow_busy_or_stopped')
        self.assertEqual(result['command_queue_length'],0);self.assertEqual(len(self.bridge.requests),1)
    def test_timeout_late_success_cannot_advance_to_audio_or_execute(self):
        self.start();self.clock.advance(6);self.assertEqual(self.flow.tick()['reason'],'rpc_timeout')
        self.bridge.reply(custom_actions=[{'name':'fixture_move_left','duration_seconds':2}]);self.flow.tick()
        self.assertEqual(len(self.bridge.requests),1)
    def test_audit_failure_and_unbound_motion_have_zero_rpc(self):
        def broken(event):raise OSError('fixture audit failure')
        self.flow=CustomMotionWorkflow(self.bridge,self.registry,event_sink=broken,clock=self.clock)
        self.assertEqual(self.start()['reason'],'audit_unavailable');self.assertEqual(self.bridge.requests,[])
        self.flow=CustomMotionWorkflow(self.bridge,self.registry,clock=self.clock)
        self.assertEqual(self.flow.start('HOIST_UP','text','u2','session1')['reason'],'motion_unbound')
        self.assertEqual(self.bridge.requests,[])
    def test_idle_tick_does_not_consume_legacy_bridge_responses(self):
        self.flow.tick();self.assertEqual(self.bridge.polls,0)
    def test_audio_cue_is_correlated_and_only_after_valid_ack(self):
        events=[]
        self.flow=CustomMotionWorkflow(self.bridge,self.registry,event_sink=events.append,clock=self.clock)
        self.start();self.inventory();audio_request=self.bridge.requests[-1]
        self.assertFalse(any(e['kind']=='custom_motion_audio_acknowledged' for e in events))
        self.audio()
        cue=next(e for e in events if e['kind']=='custom_motion_audio_acknowledged')
        self.assertEqual(cue['request_id'],audio_request['request_id'])
        self.assertEqual(cue['proposal_id'],'request1');self.assertEqual(cue['source'],'mock_sdk')
        self.assertEqual(cue['clip'],audio_request['payload']['clip'])
    def test_malformed_response_and_conflicting_identity_fail_closed(self):
        self.start()
        with self.assertRaises(ValueError):self.flow.start('HOIST_UP','text','request1','session1')
        self.bridge.reply(custom_actions=[],physical_motion_completed=True)
        self.assertEqual(self.flow.tick()['reason'],'rpc_failed_or_malformed')
        self.assertEqual(len(self.bridge.requests),1)


if __name__=='__main__':unittest.main()
