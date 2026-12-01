"""Learned/readonly routing cannot enter the legacy canned-motion path."""
import tempfile
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from test_desk_runtime import FakeBridge
from test_multimodal_runtime import FakeSpeech,CraneCamera
from test_sensor_announcement_routing import FakeAnnouncements


class IdleArm:
    def __init__(self,*args,**kwargs):
        self.mode=kwargs['mode'];self.commands=[]
    def start(self):return {'ready':True}
    def close(self):pass
    def poll(self):return []
    def snapshot(self):return {'ready':True,'status':None}
    def heartbeat(self,*args):pass
    def submit(self,*args,**kwargs):
        self.commands.append((args,kwargs));raise AssertionError('Unexpected arm command')


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',FakeBridge).start()
        patch('desk_runtime.LocalSpeechInput',FakeSpeech).start()
        patch('desk_runtime.LearnedArmClient',IdleArm).start()
        patch('desk_runtime.AnnouncementPlayer',FakeAnnouncements).start()
        self.runtime=DeskRuntime(mode='live',interface_address='192.168.123.99',
            motion_backend='learned_arm',arm_profile='g1_29_arms14',enable_arm_output=False,
            camera_factory=CraneCamera,run_dir=self.temp.name)
        self.runtime._quit.set();self.runtime._thread.join(1)
        self.addCleanup(self.runtime.close)

    def action(self,action,**fields):
        return self.runtime.action({'action':action,'session_id':self.runtime.snapshot()['session_id'],**fields})

    def test_canned_routes_rejected_before_camera_or_sdk(self):
        for action,fields in (('demo',{'label':'CALL'}),('camera_start',{'recognition_scheme':'demo'})):
            with self.subTest(action=action),self.assertRaises(ValueError):self.action(action,**fields)
        self.assertIsNone(self.runtime._camera)
        self.assertTrue(self.runtime._bridge.options['audio_only'])
        self.assertEqual(self.runtime._bridge.requests,[])
        self.assertEqual(self.runtime._arm_client.commands,[])
        self.assertFalse(self.runtime.snapshot()['desk']['arm_output_enabled'])

    def test_default_camera_crane_but_wrong_result_fails_closed(self):
        self.action('camera_start')
        camera=self.runtime._camera
        self.assertEqual(camera.options['recognition_scheme'],'crane')
        camera.push('CALL')
        camera.value.pop('recognition_scheme',None)
        self.runtime._step()
        self.assertTrue(camera.stopped)
        self.assertEqual(self.runtime._bridge.requests,[])
        self.assertEqual(self.runtime._arm_client.commands,[])

    def test_real_factory_receives_same_reference_labels(self):
        self.runtime._camera_factory=None
        self.runtime.reference_labels='specific-label-mapping.json'
        camera=CraneCamera()
        with patch('camera_source.CameraSource',return_value=camera) as factory:
            self.action('camera_start')
            factory.assert_called_once_with(reference_labels_path='specific-label-mapping.json')


if __name__=='__main__':unittest.main()
