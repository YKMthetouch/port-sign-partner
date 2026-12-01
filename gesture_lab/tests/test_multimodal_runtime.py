"""Input provenance and source isolation; no SDK, camera, microphone or ASR model."""
import base64
from copy import deepcopy
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch

from desk_runtime import DeskRuntime
from test_desk_runtime import FakeBridge, FakeCamera, fast_session

class FakeSpeech:
    def status(self):return {'available':True,'engine':'test','local_only':True,'max_seconds':10}
    def transcribe(self,pcm):return {'text':'巻き上げ','confidence':.9,'local_only':True}

class CraneCamera(FakeCamera):
    def start(self,**kwargs):
        super().start(**kwargs)
        self.value['recognition_scheme']=kwargs.get('recognition_scheme','demo')

class MultimodalRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',FakeBridge).start()
        patch('desk_runtime.Session',fast_session).start()
        patch('desk_runtime.LocalSpeechInput',FakeSpeech).start()
        FakeBridge.instances=[]
        self.runtime=DeskRuntime(run_dir=self.temp.name,camera_factory=CraneCamera,confirmation_mode='handsign')
        self.addCleanup(self.runtime.close)

    def action(self,action,**fields):
        return self.runtime.action({'action':action,'session_id':self.runtime.snapshot()['session_id'],**fields})

    def audio_request(self,identity='voice-one'):
        return {'session_id':self.runtime.snapshot()['session_id'],'utterance_id':identity,'sample_rate':16000,
                'pcm_base64':base64.b64encode(b'\x00\x01'*3200).decode('ascii')}

    def test_text_echo_has_no_fake_motion_or_later_queue(self):
        state=self.action('command_submit',text='右へ移動',source='text',utterance_id='one')
        command=state['desk']['command']
        self.assertEqual(command['intent'],'MOVE_RIGHT')
        self.assertEqual(command['state'],'blocked_motion_unavailable')
        self.assertFalse(command['motion_dispatched'])
        self.assertFalse(command['queued_for_later_execution'])
        self.assertEqual(command['audio']['source'],'pc')
        duplicate=self.action('command_submit',text='右へ移動',source='text',utterance_id='one')
        self.assertEqual(duplicate['desk']['command']['command_id'],command['command_id'])
        self.assertEqual(FakeBridge.instances[0].requests,[])

    def test_stop_closes_dispatch_without_arm_or_hardware_estop(self):
        state=self.action('command_submit',text='ロボット停止',source='text',utterance_id='stop')
        self.assertEqual(state['phase'],'stopped')
        self.assertTrue(FakeBridge.instances[0].closed)
        command=state['desk']['command']
        self.assertEqual(command['state'],'app_stop_requested')
        self.assertFalse(command['robot_emergency_stop_executed'])
        self.assertEqual(FakeBridge.instances[0].requests,[])

    def test_voice_requires_fresh_matching_server_transcript(self):
        with self.assertRaises(ValueError):
            self.action('command_submit',text='巻き上げ',source='voice',utterance_id='voice-one')
        self.runtime.transcribe(self.audio_request())
        state=self.action('command_submit',text='巻き上げ',source='voice',utterance_id='voice-one')
        self.assertEqual(state['desk']['command']['intent'],'HOIST_UP')
        self.runtime.transcribe(self.audio_request('voice-two'))
        self.action('stop')
        with self.assertRaises(ValueError):
            self.action('command_submit',text='巻き上げ',source='voice',utterance_id='voice-two')

    def test_inflight_transcription_is_discarded_after_stop(self):
        began=threading.Event();release=threading.Event();errors=[]
        def blocked(pcm):
            began.set();release.wait(2);return {'text':'巻き上げ','confidence':.9}
        self.runtime._speech.transcribe=blocked
        payload=self.audio_request()
        def run():
            try:self.runtime.transcribe(payload)
            except ValueError as error:errors.append(error)
        thread=threading.Thread(target=run);thread.start();self.assertTrue(began.wait(1))
        self.action('stop');release.set();thread.join(2)
        self.assertEqual(len(errors),1)
        self.assertEqual(len(self.runtime._voice_transcripts),0)

    def test_crane_candidates_cannot_enter_demo_arm_workflow(self):
        self.action('camera_start',recognition_scheme='crane')
        camera=self.runtime._camera
        run=str(uuid.uuid4())
        for _ in range(5):
            camera.push('CALL',.95)
            camera.value['crane_result']={'recognizer_run_id':run,'event_valid':True,
                'latest_event':{'sequence':1,'intent':'MOVE_RIGHT','observed_at':time.monotonic(),'confidence':.95}}
            time.sleep(.04)
        state=self.runtime.snapshot()
        self.assertEqual(state['desk']['camera_notice']['intent'],'MOVE_RIGHT')
        self.assertEqual(state['desk']['camera_notice']['state'],'blocked_motion_unavailable')
        self.assertEqual(state['desk']['custom_motion']['workflow']['reason'],'motion_unbound')
        self.assertIsNone(state['proposal'])
        self.assertEqual(FakeBridge.instances[0].requests,[])

    def test_idle_stop_is_a_crane_signal_and_explicit_robot_stop_aborts(self):
        state=self.action('command_submit',text='急停止',source='text',utterance_id='crane-stop')
        self.assertFalse(state['stopped'])
        self.assertEqual(state['desk']['command']['intent'],'EMERGENCY_STOP')
        self.assertEqual(state['desk']['command']['state'],'blocked_motion_unavailable')
        stopped=self.action('command_submit',text='ロボットを止めて',source='text',utterance_id='abort')
        self.assertTrue(stopped['stopped'])

    def test_mock_runtime_rejects_live_sensor_start(self):
        with self.assertRaises(ValueError):self.action('sensor_start',mode='live')
        self.assertFalse(self.runtime.sensor_snapshot()['running'])

if __name__=='__main__':unittest.main()
