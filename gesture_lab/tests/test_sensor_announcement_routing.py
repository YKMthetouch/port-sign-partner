"""Runtime-level sensor/audio isolation with fake transports and fake workers.

Even cases labelled mode='live' replace every device/transport boundary before
constructing the runtime. They open no SDK, camera, sensor or audio device.
"""
from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch

from command_audio import command_clip
from desk_runtime import DeskRuntime
from test_desk_runtime import FakeBridge, FakeCamera, fast_session


class FakeSpeech:
    def status(self):return {"available":False,"engine":"test-no-microphone"}


class FakeAnnouncements:
    instances=[]
    lifecycle=[]
    def __init__(self,*args,**kwargs):
        self.mode=kwargs['mode'];self.calls=[];self.pending=[];self.stop_calls=0;self.stopped=False;self.stuck=False
        self.instances.append(self)
    def submit(self,clip,event_id):
        if self.stopped:return False
        self.calls.append((clip,event_id));self.pending.append((clip,event_id));return True
    def warmup(self):pass
    def stop(self,timeout=2):
        self.lifecycle.append(('announcement_stop',self))
        self.stop_calls+=1;self.stopped=True;self.pending.clear();return self.snapshot()
    def snapshot(self):
        return {'thread_alive':self.stuck,'pending_count':len(self.pending),
                'state':'stopped' if self.stopped else 'pending' if self.pending else 'idle',
                'motion_commands_sent':False,'audio_playback_completed':False}


class FakeSensorSource:
    instances=[]
    def __init__(self,*,mode,**kwargs):
        self.mode=mode;self.running=False;self.instances.append(self)
    def snapshot(self):return {'running':self.running,'thread_alive':False,'worker_alive':False}


class FakeMonitor:
    instances=[]
    def __init__(self,source):
        self.source=source;self.stop_calls=0
        self.value={'mode':source.mode,'running':False,'thread_alive':False,
            'camera':{'people_count':0,'stale':False,'state':'mock'},
            'lidar':{'stale':False,'state':'mock','points':[]},
            'warning':{'level':'unknown','alarm_sequence':0,'person_distance_m':None,
                       'coverage_complete':False,'observations_complete':False}}
        self.instances.append(self)
    def start(self):self.value.update(running=True);self.source.running=True
    def stop(self,timeout=2):
        self.stop_calls+=1;self.value.update(running=False);self.source.running=False
        self.value['warning']['level']='unknown'
        return self.snapshot()
    def snapshot(self):return deepcopy(self.value)
    def frame(self):return None
    def person_warning(self,sequence=1,count=1):
        self.value['camera']['people_count']=count
        self.value['warning'].update(level='notice',alarm_sequence=sequence,person_in_view=True,
            message='人物候補。距離は未確認です。',advisory_only=True)


class LifecycleCamera(FakeCamera):
    def start(self,**kwargs):
        FakeAnnouncements.lifecycle.append(('camera_start',kwargs.get('recognition_scheme','demo')))
        super().start(**kwargs)
        self.value['recognition_scheme']=kwargs.get('recognition_scheme','demo')


class SensorAnnouncementRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient',FakeBridge).start()
        patch('desk_runtime.AnnouncementPlayer',FakeAnnouncements).start()
        patch('desk_runtime.Session',fast_session).start()
        patch('desk_runtime.LocalSpeechInput',FakeSpeech).start()
        patch('sensor_source.G1SensorSource',FakeSensorSource).start()
        patch('surroundings_monitor.SurroundingsMonitor',FakeMonitor).start()
        # A missing seam must fail instead of accidentally launching any transport.
        patch('bridge_client.subprocess.Popen',side_effect=AssertionError('No process/device permitted in routing tests')).start()
        FakeBridge.instances=[];FakeAnnouncements.instances=[];FakeAnnouncements.lifecycle=[]
        FakeSensorSource.instances=[];FakeMonitor.instances=[]
        self.runtime=None

    def make(self,mode='mock',**kwargs):
        self.runtime=DeskRuntime(mode=mode,interface='TEST-NO-NETWORK' if mode=='live' else None,
            run_dir=self.temp.name,camera_factory=LifecycleCamera,confirmation_mode='handsign',**kwargs)
        self.addCleanup(self.runtime.close)
        # Deterministic orchestration steps; the production _step itself is tested.
        self.runtime._quit.set();self.runtime._thread.join(1)
        self.assertFalse(self.runtime._thread.is_alive())
        return self.runtime

    def action(self,action,**fields):
        return self.runtime.action({'action':action,'session_id':self.runtime.snapshot()['session_id'],**fields})

    def step(self):
        with self.runtime._lock:self.runtime._step()
        return self.runtime.snapshot()

    def warning_events(self):
        records=[json.loads(line) for line in self.runtime.log_file.read_text(encoding='utf-8').splitlines()]
        return [record for record in records if record.get('kind')=='surroundings_warning']

    def command(self,identity='command-one'):
        return self.action('command_submit',text='右へ移動',source='text',utterance_id=identity)['desk']['command']

    def assert_no_sdk_requests(self):
        self.assertTrue(all(not bridge.requests for bridge in FakeBridge.instances))

    def test_mock_person_warning_has_stable_event_identity_pc_audio_and_deduplicated_log(self):
        self.make(enable_surroundings_audio=True);self.action('sensor_start',mode='mock')
        monitor=FakeMonitor.instances[-1];monitor.person_warning(sequence=1,count=2)
        first=self.step()['desk']['sensors']['warning']
        self.assertEqual(first['event_id'],self.runtime._sensor_epoch+':1')
        self.assertEqual(first['audio']['source'],'pc')
        self.assertEqual(first['audio']['clip'],command_clip('NOTICE_PERSON'))
        self.assertTrue(first['audio']['available'])
        for _ in range(4):
            repeated=self.step()['desk']['sensors']['warning']
            self.assertEqual(repeated['event_id'],first['event_id'])
            self.assertEqual(repeated['audio'],first['audio'])
        self.assertEqual(len(self.warning_events()),1)
        self.assertFalse(any(player.calls for player in FakeAnnouncements.instances))
        monitor.person_warning(sequence=2)
        second=self.step()['desk']['sensors']['warning']
        self.assertNotEqual(second['event_id'],first['event_id'])
        self.assertEqual(len(self.warning_events()),2)
        self.assert_no_sdk_requests()

    def test_mock_monitor_never_uses_g1_announcements_even_in_live_labelled_runtime(self):
        self.make('live',enable_surroundings_audio=True);self.action('sensor_start',mode='mock')
        FakeMonitor.instances[-1].person_warning()
        warning=self.step()['desk']['sensors']['warning']
        self.assertEqual(warning['audio']['source'],'pc')
        self.assertFalse(any(player.calls for player in FakeAnnouncements.instances))
        self.assert_no_sdk_requests()

    def test_sensor_stop_discards_old_pending_announcement_and_replaces_worker(self):
        self.make('live');self.action('sensor_start',mode='mock')
        old_monitor=FakeMonitor.instances[-1]
        self.assertEqual(self.command()['audio']['source'],'g1')
        old_player=self.runtime._announcements
        self.assertEqual(len(old_player.pending),1)
        self.action('sensor_stop')
        self.assertEqual(old_monitor.stop_calls,1)
        self.assertTrue(old_player.stopped)
        self.assertEqual(old_player.pending,[])
        self.assertIsNot(self.runtime._announcements,old_player)
        self.assertEqual(self.runtime._announcements.calls,[])
        self.assert_no_sdk_requests()

    def test_default_sensor_display_keeps_warning_data_without_audio_assets_or_rpc(self):
        self.make('live');self.action('sensor_start',mode='live')
        monitor=FakeMonitor.instances[-1];monitor.person_warning(sequence=1,count=2)
        monitor.value['lidar']['points']=[[1.,2.,.3]]
        with patch.object(self.runtime,'_announcement_meta',side_effect=AssertionError('Display-only sensors cannot prepare audio')):
            first=self.step()
            for _ in range(3):self.step()
        self.assertIs(first['desk']['surroundings_audio_enabled'],False)
        sensor=first['desk']['sensors'];warning=sensor['warning']
        self.assertEqual(sensor['camera']['people_count'],2)
        self.assertEqual(sensor['lidar']['points'],[[1.,2.,.3]])
        self.assertEqual(warning['message'],'人物候補。距離は未確認です。')
        self.assertIs(warning['audio_enabled'],False)
        self.assertIsNone(warning['audio'])
        self.assertEqual(len(self.warning_events()),1)
        self.assertFalse(any(player.calls for player in FakeAnnouncements.instances))
        self.assert_no_sdk_requests()

    def test_explicit_surroundings_audio_enable_routes_live_warning_once(self):
        self.make('live',enable_surroundings_audio=True);self.action('sensor_start',mode='live')
        FakeMonitor.instances[-1].person_warning()
        first=self.step();self.step()
        self.assertIs(first['desk']['surroundings_audio_enabled'],True)
        self.assertEqual(first['desk']['sensors']['warning']['audio']['source'],'g1')
        self.assertEqual(len(self.runtime._announcements.calls),1)
        self.assert_no_sdk_requests()

    def test_surroundings_audio_flag_requires_explicit_boolean(self):
        for value in (1,0,'true','false',None):
            with self.assertRaises(ValueError):DeskRuntime(enable_surroundings_audio=value)
        self.assertEqual(FakeBridge.instances,[])

    def test_restarted_sensor_epoch_makes_sequence_one_a_new_event(self):
        self.make();self.action('sensor_start',mode='mock')
        FakeMonitor.instances[-1].person_warning()
        first=self.step()['desk']['sensors']['warning']['event_id']
        self.action('sensor_stop');self.action('sensor_start',mode='mock')
        FakeMonitor.instances[-1].person_warning()
        second=self.step()['desk']['sensors']['warning']['event_id']
        self.assertNotEqual(first,second)
        self.assertEqual(len(self.warning_events()),2)
        self.assert_no_sdk_requests()

    def test_live_labelled_legacy_camera_switch_stops_old_audio_before_start_and_routes_to_pc(self):
        self.make('live')
        self.assertEqual(self.command()['audio']['source'],'g1')
        old_player=self.runtime._announcements
        self.action('camera_start',recognition_scheme='demo')
        self.assertEqual(self.runtime.snapshot()['desk']['input_source'],'camera')
        self.assertTrue(old_player.stopped)
        self.assertEqual(old_player.pending,[])
        stop_index=FakeAnnouncements.lifecycle.index(('announcement_stop',old_player))
        start_index=FakeAnnouncements.lifecycle.index(('camera_start','demo'))
        self.assertLess(stop_index,start_index)
        self.assertEqual(self.command('legacy-command')['audio']['source'],'pc')
        self.assertEqual(self.runtime._announcements.calls,[])
        self.assert_no_sdk_requests()

    def test_demo_source_has_pc_notifications_and_live_demo_entry_is_rejected(self):
        self.make();old_player=self.runtime._announcements
        self.action('demo',label='UNKNOWN')
        self.assertTrue(old_player.stopped)
        self.assertEqual(self.command()['audio']['source'],'pc')
        self.assertEqual(self.runtime._announcements.calls,[])
        # Exercise the public-mode guard without constructing a real live transport.
        self.runtime.mode='live'
        with self.assertRaises(ValueError):self.action('demo',label='CALL')
        # Even an existing demo source cannot gain G1 audio eligibility after a mode change.
        self.assertEqual(self.command('retained-demo')['audio']['source'],'pc')
        self.assertEqual(self.runtime._announcements.calls,[])
        self.assert_no_sdk_requests()

    def test_stuck_announcement_worker_blocks_source_switch_before_camera_creation(self):
        self.make('live')
        old_player=self.runtime._announcements;old_player.stuck=True
        self.addCleanup(setattr,old_player,'stuck',False)
        with self.assertRaises(RuntimeError):self.action('camera_start',recognition_scheme='demo')
        self.assertIsNone(self.runtime._camera)
        self.assertFalse(any(event[0]=='camera_start' for event in FakeAnnouncements.lifecycle))
        self.assertEqual(len(FakeAnnouncements.instances),1)
        self.assert_no_sdk_requests()


if __name__=='__main__':unittest.main()
