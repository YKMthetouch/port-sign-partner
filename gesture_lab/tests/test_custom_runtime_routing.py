"""Three app inputs converge on one custom flow; RPCs remain memory fixtures."""
from copy import deepcopy
import base64
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch
from desk_runtime import DeskRuntime
from custom_motion_registry import RegistryError
from test_desk_runtime import FakeBridge,FakeCamera
from test_multimodal_runtime import FakeSpeech,CraneCamera

class RegistryFixture:
    def resolve(self,intent):
        if intent!='HOIST_UP':raise RegistryError('motion_unbound')
        return {'robot_action_name':'fixture_hoist_up','duration_seconds':2.,'training_run_id':'explicit_test_fixture'}
    def snapshot(self):return {'format':'custom_motion_registry/v1','bindings':[]}

class CustomBridge(FakeBridge):
    def respond(self):
        super().respond()
        if self.requests[-1]['operation']=='custom_list':
            self.responses[-1]['custom_actions']=[{'name':'fixture_hoist_up','duration_seconds':2.}]

class RoutingTests(unittest.TestCase):
    def make(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',CustomBridge).start()
        patch('desk_runtime.LocalSpeechInput',FakeSpeech).start()
        patch('desk_runtime.CustomMotionRegistry',RegistryFixture).start()
        runtime=DeskRuntime(run_dir=temporary.name,camera_factory=CraneCamera,confirmation_mode='handsign')
        runtime._quit.set();runtime._thread.join(1)
        self.addCleanup(runtime.close)
        self.now=time.monotonic();runtime._custom_motion.clock=lambda:self.now
        return runtime

    def action(self,runtime,action,**fields):
        return runtime.action({'action':action,'session_id':runtime.snapshot()['session_id'],**fields})

    def send_source(self,runtime,source):
        if source=='voice':
            runtime.transcribe({'session_id':runtime.snapshot()['session_id'],'utterance_id':'voice-1',
                'sample_rate':16000,'pcm_base64':base64.b64encode(b'\0\1'*3200).decode('ascii')})
        if source in ('text','voice'):
            return self.action(runtime,'command_submit',text='巻き上げ',source=source,utterance_id='voice-1' if source=='voice' else 'text-1')
        self.action(runtime,'camera_start',recognition_scheme='crane')
        runtime._camera.push('CALL',.99)
        runtime._camera.value['crane_result']={'recognizer_run_id':str(uuid.uuid4()),'event_valid':True,
            'latest_event':{'sequence':1,'intent':'HOIST_UP','observed_at':time.monotonic(),'confidence':.99}}
        runtime._step()
        return runtime.snapshot()

    def test_text_voice_camera_same_announcement_and_custom_motion(self):
        for source in ('text','voice','camera'):
            with self.subTest(source=source):
                runtime=self.make();self.send_source(runtime,source)
                worker=runtime._bridge
                self.assertEqual(worker.requests[0]['operation'],'custom_list')
                # An idle legacy poll cannot steal the custom-list reply.
                runtime._session.tick()
                if worker.requests[-1]['operation']=='custom_list':runtime._custom_motion.tick()
                self.assertEqual(worker.requests[-1]['operation'],'play_audio')
                self.assertIn('hoist_up',worker.requests[-1]['payload']['clip'])
                runtime._custom_motion.tick();self.now+=.31;runtime._custom_motion.tick()
                self.assertEqual(worker.requests[-1]['operation'],'custom_execute')
                self.assertEqual(worker.requests[-1]['payload'],{'name':'fixture_hoist_up'})
                self.assertFalse(any(r['operation']=='gesture' for r in worker.requests))
                runtime._custom_motion.tick();self.now+=2.01;runtime._custom_motion.tick()
                self.assertEqual(runtime.snapshot()['desk']['custom_motion']['workflow']['phase'],'finished_unverified')
                self.assertFalse(runtime.snapshot()['desk']['custom_motion']['workflow']['physical_motion_completed'])
                runtime.close()

    def test_stop_during_echo_prevents_execute_and_waits_for_stop_rpc(self):
        runtime=self.make();self.send_source(runtime,'text')
        runtime._custom_motion.tick();runtime._custom_motion.tick()
        self.action(runtime,'command_submit',text='急停止',source='text',utterance_id='stop-1')
        self.assertTrue(runtime._deferred_custom_close)
        self.assertEqual(runtime._bridge.requests[-1]['operation'],'custom_stop')
        runtime._step()
        self.assertTrue(runtime._bridge.closed)
        self.assertFalse(any(r['operation'] in ('custom_execute','gesture') for r in runtime._bridge.requests))

    def test_view_disconnect_stops_custom_and_never_starts_a_late_motion(self):
        runtime=self.make();self.send_source(runtime,'text')
        runtime._custom_motion.tick();runtime._custom_motion.tick()
        runtime._view_at=time.monotonic()-10
        self.now+=1
        runtime._step()
        self.assertFalse(any(r['operation']=='custom_execute' for r in runtime._bridge.requests))

if __name__=='__main__':unittest.main()
