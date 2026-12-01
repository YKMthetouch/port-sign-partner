"""Memory-only complete builtin RPC lifecycle; no SDK/process/device use."""
from copy import deepcopy
import unittest

from builtin_crane import BuiltinCraneRegistry,BuiltinCraneWorkflow
from command_audio import command_clip,announcement_text
from custom_motion_registry import RegistryError
from intent_commands import COMMAND_CATALOG


class Bridge:
    def __init__(self):self.requests=[];self.responses=[];self.busy=False
    def snapshot(self):return {'ready':True,'busy':self.busy,'mode':'mock','source':'mock_sdk'}
    def submit(self,request):
        if self.busy:raise AssertionError('parallel RPC')
        self.requests.append(deepcopy(request));self.busy=True
    def reply(self,**fields):
        request=self.requests[-1]
        row={k:request[k] for k in ('version','session_id','proposal_id','request_id','operation')}
        row.update(status='ok',code=0,source='mock_sdk',api_called=False,physical_motion_completed=False)
        row.update(fields);self.responses.append(row);self.busy=False
    def poll(self):rows=self.responses;self.responses=[];return rows


class BuiltinTests(unittest.TestCase):
    def setUp(self):
        self.now=[100.];self.bridge=Bridge();self.events=[]
        self.flow=BuiltinCraneWorkflow(self.bridge,event_sink=self.events.append,clock=lambda:self.now[0])
    def advance(self,seconds):self.now[0]+=seconds;return self.flow.tick()
    def start(self,intent='MOVE_LEFT',source='text',**kwargs):
        return self.flow.start(intent,source,'command1','session1',**kwargs)
    def reach_gesture(self,intent='MOVE_LEFT'):
        self.start(intent);self.bridge.reply(audio_duration_seconds=.5);self.flow.tick()

    def test_all_seven_intents_and_modalities_announce_gesture_release_once(self):
        for intent in COMMAND_CATALOG:
            for source in ('text','voice','camera'):
                with self.subTest(intent=intent,source=source):
                    self.setUp();state=self.start(intent,source,persona='kansai',voice='zundamon',rate='fast')
                    self.assertTrue(state['builtin_substitution'])
                    self.assertEqual(self.bridge.requests[-1]['payload']['clip'],command_clip(intent,'kansai','zundamon','fast'))
                    self.assertEqual(state['context']['echo_text'],announcement_text(intent,'kansai'))
                    self.bridge.reply(audio_duration_seconds=8.);self.flow.tick()
                    self.assertEqual(len(self.bridge.requests),2)
                    self.assertEqual(self.now[0],100.)
                    binding=BuiltinCraneRegistry().resolve(intent)
                    self.assertEqual(self.bridge.requests[-1]['payload'],{'name':binding['robot_action_name']})
                    self.bridge.reply();self.flow.tick();self.advance(1.99)
                    self.assertEqual(len(self.bridge.requests),2)
                    self.advance(.02);self.assertEqual(self.bridge.requests[-1]['operation'],'release')
                    self.bridge.reply();done=self.flow.tick();self.advance(10.)
                    self.assertEqual([r['operation'] for r in self.bridge.requests],['play_audio','gesture','release'])
                    self.assertEqual(done['phase'],'finished_unverified')
                    self.assertFalse(done['physical_motion_completed']);self.assertFalse(done['owns_bridge'])
                    self.assertEqual(sum(e['kind']=='custom_motion_audio_acknowledged' for e in self.events),1)

    def test_camera_stop_words_keep_emergency_action_and_other_sources_unchanged(self):
        state=self.start('EMERGENCY_STOP','camera',announcement_intent='STOP')
        self.assertEqual(state['context']['intent'],'EMERGENCY_STOP')
        self.assertEqual(state['context']['announcement_intent'],'STOP')
        self.assertEqual(state['context']['clip'],command_clip('STOP'))
        self.assertEqual(state['registered_action_id'],22)
        self.setUp();self.assertEqual(self.start('EMERGENCY_STOP')['context']['clip'],command_clip('EMERGENCY_STOP'))
        self.setUp()
        with self.assertRaises(ValueError):self.start('EMERGENCY_STOP','voice',announcement_intent='STOP')
        self.assertEqual(self.bridge.requests,[])

    def test_stop_during_audio_never_sends_gesture_and_releases_once(self):
        self.start();self.flow.stop();self.flow.stop()
        self.bridge.reply(audio_duration_seconds=.5);self.flow.tick()
        self.assertEqual([r['operation'] for r in self.bridge.requests],['play_audio','release'])
        self.bridge.reply();self.flow.tick();self.advance(10.)
        self.assertEqual(len(self.bridge.requests),2)
        self.assertIn('start_rejected',self.flow.start('HOIST_UP','text','next','session1'))

    def test_stop_intent_interrupts_active_motion_without_second_gesture(self):
        self.reach_gesture();self.bridge.reply();self.flow.tick()
        self.flow.start('STOP','text','stop-command','session1')
        self.assertEqual(self.bridge.requests[-1]['operation'],'release')
        self.bridge.reply();self.flow.tick();self.advance(5.)
        self.assertEqual(sum(r['operation']=='gesture' for r in self.bridge.requests),1)
        self.assertEqual(sum(r['operation']=='release' for r in self.bridge.requests),1)

    def test_failed_gesture_ack_is_uncertain_and_attempts_one_release(self):
        self.reach_gesture();self.bridge.reply(code=3104,status='error');state=self.flow.tick()
        self.assertTrue(state['requires_operator_check'])
        self.assertEqual(self.bridge.requests[-1]['operation'],'release')
        self.bridge.reply();self.flow.tick();self.advance(10.)
        self.assertEqual(self.flow.snapshot()['phase'],'failed')
        self.assertEqual(sum(r['operation']=='release' for r in self.bridge.requests),1)

    def test_identity_mismatch_is_ignored_and_expired_ack_cannot_dispatch_motion(self):
        self.start();self.bridge.reply(request_id='old-command',audio_duration_seconds=.5)
        self.flow.tick();self.assertEqual(len(self.bridge.requests),1)
        self.advance(12.1)
        self.bridge.reply(audio_duration_seconds=.5);self.flow.tick();self.advance(2.)
        self.assertEqual(len(self.bridge.requests),1)
        self.assertEqual(self.flow.snapshot()['phase'],'failed')

    def test_matching_malformed_gesture_reply_and_failed_release_never_retry(self):
        self.reach_gesture();self.bridge.reply(operation='play_audio');self.flow.tick()
        self.assertEqual(self.bridge.requests[-1]['operation'],'release')
        self.bridge.reply(code=1,status='error');self.flow.tick();self.advance(20.)
        self.assertTrue(self.flow.snapshot()['requires_operator_check'])
        self.assertEqual(len(self.bridge.requests),3)

    def test_audit_keeps_gesture_failure_before_release_overwrites_last_response(self):
        self.reach_gesture()
        self.bridge.reply(code=7400,status='error',message='SDK API error 7400',execution_uncertain=True,
                          raw_audio=b'not for audit',debug_payload={'private':'not for audit'})
        self.flow.tick()
        self.bridge.reply(code=7400,status='error',message='release error '+('x'*500),execution_uncertain=True)
        self.flow.tick()
        responses=[e for e in self.events if e['kind']=='builtin_motion_rpc_response']
        self.assertEqual([e['operation'] for e in responses],['play_audio','gesture','release'])
        gesture=responses[1]
        self.assertEqual(gesture['code'],7400)
        self.assertEqual(gesture['message'],'SDK API error 7400')
        self.assertTrue(gesture['execution_uncertain'])
        self.assertFalse(gesture['api_called'])
        self.assertNotIn('raw_audio',gesture);self.assertNotIn('debug_payload',gesture)
        self.assertEqual(len(responses[2]['message']),400)
        self.assertEqual(self.flow.snapshot()['last_response']['operation'],'release')
        self.assertEqual(gesture['operation'],'gesture')

    def test_delayed_builtin_ack_stays_pending_until_twelve_second_deadline(self):
        self.reach_gesture()
        gesture=self.bridge.requests[-1]
        self.assertAlmostEqual(gesture['expires_at']-self.now[0],12.)
        self.advance(8.5)
        self.assertEqual(self.flow.snapshot()['phase'],'gesture_pending')
        self.assertEqual(len(self.bridge.requests),2)
        self.bridge.reply(arm_rpc_elapsed_ms=8500.,arm_rpc_timeout_seconds=10.)
        self.flow.tick();self.advance(2.01)
        self.assertEqual(self.bridge.requests[-1]['operation'],'release')
        self.advance(8.5);self.bridge.reply();state=self.flow.tick()
        self.assertEqual(state['phase'],'finished_unverified')
        self.assertEqual(len(self.bridge.requests),3)
        audits=[e for e in self.events if e['kind']=='builtin_motion_rpc_response' and e['operation']=='gesture']
        self.assertEqual(audits[0]['arm_rpc_elapsed_ms'],8500.)
        self.assertEqual(audits[0]['arm_rpc_timeout_seconds'],10.)

    def test_registry_fixed_actions_unknown_commands_and_duplicate_requests(self):
        registry=BuiltinCraneRegistry();state=registry.snapshot()
        self.assertEqual(len(state['bindings']),7)
        expected={'MOVE_LEFT':('x-ray',24),'MOVE_RIGHT':('right hand up',23),
            'HOIST_UP':('high wave',26),'HOIST_DOWN':('clap',17),'STOP':('hands up',15),
            'EMERGENCY_STOP':('reject',22),'WORK_COMPLETE':('high five',18)}
        self.assertEqual({intent:(registry.resolve(intent)['robot_action_name'],registry.resolve(intent)['robot_action_id'])
                          for intent in COMMAND_CATALOG},expected)
        self.assertEqual(len({row['binding']['robot_action_id'] for row in state['bindings']}),7)
        self.assertEqual(len({row['binding']['robot_action_name'] for row in state['bindings']}),7)
        with self.assertRaises(RegistryError):registry.resolve('walk')
        with self.assertRaises(RegistryError):self.start('walk')
        self.start();self.start();self.assertEqual(len(self.bridge.requests),1)
        with self.assertRaises(ValueError):self.flow.start('MOVE_RIGHT','text','command1','session1')


if __name__=='__main__':unittest.main()
