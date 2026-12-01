"""Actual DeskRuntime routing with memory bridges/camera/audio only."""
import base64
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from desk_runtime import DeskRuntime
from builtin_crane import BuiltinCraneRegistry
from command_audio import command_clip
from signal_catalog import DEFAULT_VOICE
from intent_commands import COMMAND_CATALOG
from test_desk_runtime import FakeBridge,FakeAnnouncements
from test_multimodal_runtime import FakeSpeech,CraneCamera
from static_crane_vision import StaticCraneRecognizer
from test_static_crane_vision import feed


class BuiltinRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',FakeBridge).start()
        patch('desk_runtime.LocalSpeechInput',FakeSpeech).start()
        patch('desk_runtime.AnnouncementPlayer',FakeAnnouncements).start()
        learned=patch('desk_runtime.LearnedArmClient',side_effect=AssertionError('No learned worker in builtin mode')).start()
        announcements=patch('announcement_player.AnnouncementPlayer.__init__',side_effect=AssertionError('No real audio transport')).start()
        self.addCleanup(learned.assert_not_called)
        self.addCleanup(announcements.assert_not_called)

    def make(self,**kwargs):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        runtime=DeskRuntime(run_dir=temporary.name,camera_factory=CraneCamera,
                            confirmation_mode='handsign',motion_backend='builtin',**kwargs)
        runtime._quit.set();runtime._thread.join(1)
        self.addCleanup(runtime.close)
        self.now=time.monotonic();runtime._custom_motion.clock=lambda:self.now
        return runtime

    def action(self,runtime,action,**values):
        return runtime.action({'action':action,'session_id':runtime.snapshot()['session_id'],**values})

    def command(self,runtime,intent,source='text',identity='one'):
        return self.action(runtime,'command_submit',text=COMMAND_CATALOG[intent]['example_utterance'],
                           source=source,utterance_id=identity)

    def complete(self,runtime):
        flow=runtime._custom_motion
        flow.tick();self.now+=.31;flow.tick();flow.tick()
        self.now+=2.01;flow.tick();flow.tick()
        return runtime.snapshot()['desk']['custom_motion']['workflow']

    def test_all_seven_text_intents_route_audio_fixed_gesture_and_release(self):
        for intent in COMMAND_CATALOG:
            with self.subTest(intent=intent):
                runtime=self.make();self.command(runtime,intent)
                state=self.complete(runtime);requests=runtime._bridge.requests
                self.assertEqual([r['operation'] for r in requests],['play_audio','gesture','release'])
                self.assertEqual(requests[0]['payload']['clip'],command_clip(intent, voice=DEFAULT_VOICE))
                self.assertEqual(requests[1]['payload'],{'name':BuiltinCraneRegistry().resolve(intent)['robot_action_name']})
                self.assertEqual(state['phase'],'finished_unverified')
                self.assertTrue(state['builtin_substitution'])
                self.assertFalse(state['physical_motion_completed'])
                self.assertIsNone(runtime._arm_client)
                self.assertTrue(runtime._bridge.options['require_builtin_actions'])
                runtime.close()

    def test_voice_requires_server_transcript_then_routes_same_flow(self):
        runtime=self.make()
        with self.assertRaises(ValueError):self.command(runtime,'HOIST_UP','voice','voice-one')
        self.assertEqual(runtime._bridge.requests,[])
        result=runtime.transcribe({'session_id':runtime.snapshot()['session_id'],'utterance_id':'voice-one',
            'sample_rate':16000,'pcm_base64':base64.b64encode(b'\0\1'*3200).decode('ascii')})
        self.assertEqual(result['text'],'巻き上げ')
        self.command(runtime,'HOIST_UP','voice','voice-one');state=self.complete(runtime)
        self.assertEqual(state['context']['source'],'voice')
        self.assertEqual(state['registered_action_id'],26)

    def test_static_camera_emergency_keeps_action_and_uses_stop_announcement(self):
        runtime=self.make()
        self.action(runtime,'camera_start',recognition_scheme='crane')
        runtime._camera.push('DONE',.99)
        runtime._camera.value['recognition_profile']='camera_static_poses_v1'
        runtime._camera.value['crane_result']={'recognizer_run_id':str(uuid.uuid4()),'event_valid':True,
            'latest_event':{'sequence':1,'intent':'EMERGENCY_STOP','observed_at':time.monotonic(),'confidence':.99}}
        runtime._step()
        state=self.complete(runtime)
        self.assertEqual(state['context']['intent'],'EMERGENCY_STOP')
        self.assertEqual(state['context']['announcement_intent'],'STOP')
        self.assertEqual(runtime._bridge.requests[0]['payload']['clip'],command_clip('STOP', voice=DEFAULT_VOICE))
        self.assertEqual(state['registered_action_id'],22)
        self.assertEqual(runtime.snapshot()['desk']['camera_notice']['intent'],'EMERGENCY_STOP')

    def test_actual_static_first_pose_without_neutral_reaches_builtin_dispatch(self):
        runtime=self.make()
        self.action(runtime,'camera_start',recognition_scheme='crane')
        recognizer=StaticCraneRecognizer()
        samples=feed(recognizer,'right',time.monotonic()-.45,.4)
        event=next(sample for sample in samples if sample['candidate_event'])
        runtime._camera.push('UNKNOWN',.98)
        runtime._camera.value['recognition_profile']='camera_static_poses_v1'
        runtime._camera.value['crane_result']=event
        runtime._step()
        self.assertEqual([r['operation'] for r in runtime._bridge.requests],['play_audio','gesture'])
        self.assertEqual(runtime._bridge.requests[-1]['payload'],{'name':'right hand up'})
        state=self.complete(runtime)
        self.assertEqual(state['phase'],'finished_unverified')
        self.assertEqual(state['context']['source'],'camera')

    def test_fake_live_readonly_blocks_motion_and_explicit_enabled_uses_fixed_builtin(self):
        readonly=self.make(mode='live',interface_address='192.168.123.99',enable_arm_output=False)
        state=self.command(readonly,'HOIST_UP')
        self.assertTrue(readonly._bridge.options['audio_only'])
        self.assertEqual(readonly._bridge.requests,[])
        self.assertEqual(state['desk']['command']['state'],'blocked_motion_unavailable')
        readonly.close()
        enabled=self.make(mode='live',interface_address='192.168.123.99',enable_arm_output=True)
        self.assertFalse(enabled._bridge.options['audio_only'])
        self.command(enabled,'WORK_COMPLETE');state=self.complete(enabled)
        self.assertEqual([r['operation'] for r in enabled._bridge.requests],['play_audio','gesture','release'])
        self.assertEqual(state['registered_action_id'],18)
        self.assertFalse(state['physical_motion_completed'])

    def test_stop_interrupt_and_view_disconnect_prevent_late_gesture(self):
        for stop in ('command','disconnect'):
            with self.subTest(stop=stop):
                runtime=self.make();self.command(runtime,'MOVE_LEFT')
                # Cancel before processing the audio ACK; a valid ACK now
                # starts the gesture without waiting for playback to finish.
                if stop=='command':self.command(runtime,'STOP',identity='stop-now')
                else:runtime._view_at=time.monotonic()-10
                self.now+=1.;runtime._step();runtime._step();runtime._step()
                self.assertFalse(any(r['operation']=='gesture' for r in runtime._bridge.requests))
                self.assertLessEqual(sum(r['operation']=='release' for r in runtime._bridge.requests),1)
                if stop=='command':self.assertTrue(runtime._bridge.closed)
                else:
                    self.assertTrue(runtime._view_disconnected)
                    self.assertTrue(runtime._custom_motion.snapshot()['stop_requested'])
                    self.assertFalse(runtime._custom_motion.snapshot()['owns_bridge'])
                runtime.close()


if __name__=='__main__':unittest.main()
