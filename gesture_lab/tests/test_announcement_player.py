import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from announcement_player import AnnouncementPlayer
from command_audio import command_clip
from test_desk_runtime import FakeBridge

class AnnouncementTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances=[]
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)

    def make(self,factory=FakeBridge):
        player=AnnouncementPlayer('unused',run_dir=self.temp.name,bridge_factory=factory)
        self.addCleanup(player.stop)
        return player

    def wait(self,condition):
        until=time.monotonic()+2
        while time.monotonic()<until:
            if condition():return
            time.sleep(.01)
        self.fail('Announcement condition did not arrive')

    def test_only_allowlisted_audio_once_no_arm(self):
        player=self.make();clip=command_clip('MOVE_LEFT')
        self.assertTrue(player.submit(clip,'event-one'))
        self.wait(lambda:player.snapshot()['last_response'] is not None)
        self.assertFalse(player.submit(clip,'event-one'))
        requests=FakeBridge.instances[0].requests
        self.assertEqual([r['operation'] for r in requests],['play_audio'])
        self.assertFalse(player.snapshot()['audio_playback_completed'])
        with self.assertRaises(ValueError):player.submit('../../outside','bad')

    def test_stop_during_worker_start_prevents_late_audio(self):
        began=threading.Event();release=threading.Event()
        class SlowBridge(FakeBridge):
            def start(self,timeout=None):
                began.set();release.wait(2);return super().start(timeout)
        player=self.make(SlowBridge);player.submit(command_clip('HOIST_UP'),'one')
        self.assertTrue(began.wait(1));player.stop(timeout=0);release.set()
        self.wait(lambda:not player.snapshot()['thread_alive'])
        self.assertEqual(FakeBridge.instances[0].requests,[])
        self.assertTrue(FakeBridge.instances[0].closed)

    def test_delayed_dispatch_keeps_original_pending_deadline(self):
        began=threading.Event();release=threading.Event();clock={'now':100.}
        class SlowBridge(FakeBridge):
            def start(self,timeout=None):
                began.set();release.wait(2);return super().start(timeout)
        with patch('announcement_player.time',SimpleNamespace(monotonic=lambda:clock['now'])):
            player=self.make(SlowBridge)
            try:
                player.submit(command_clip('HOIST_UP'),'near-expiry')
                self.assertTrue(began.wait(1))
                clock['now']=114.9;release.set()
                self.wait(lambda:player.snapshot()['last_response'] is not None)
                requests=FakeBridge.instances[0].requests
                self.assertEqual(len(requests),1)
                self.assertEqual(requests[0]['expires_at'],115.)
                self.assertLess(requests[0]['expires_at'],clock['now']+3)
            finally:
                release.set();player.stop()

    def test_expiry_while_persisting_intent_prevents_bridge_dispatch(self):
        clock={'now':100.};events=[]
        with patch('announcement_player.time',SimpleNamespace(monotonic=lambda:clock['now'])):
            player=self.make()
            def record(event):
                events.append(event)
                if event['kind']=='audio_requested':clock['now']=115.
            player._record=record
            try:
                player.submit(command_clip('HOIST_DOWN'),'expires-during-log')
                self.wait(lambda:any(e['kind']=='expired_before_dispatch' for e in events))
                self.assertEqual(FakeBridge.instances[0].requests,[])
            finally:player.stop()

    def test_ack_after_original_deadline_is_not_accepted_or_retried(self):
        began=threading.Event();release=threading.Event();clock={'now':100.}
        class LateBridge(FakeBridge):
            def start(self,timeout=None):
                began.set();release.wait(2);return super().start(timeout)
            def poll(self):
                result=super().poll()
                if result:clock['now']=115.01
                return result
        with patch('announcement_player.time',SimpleNamespace(monotonic=lambda:clock['now'])):
            player=self.make(LateBridge)
            try:
                player.submit(command_clip('HOIST_UP'),'late-ack')
                self.assertTrue(began.wait(1))
                clock['now']=114.9;release.set()
                self.wait(lambda:player.snapshot()['state']=='error' and not player.snapshot()['thread_alive'])
                self.assertEqual(len(FakeBridge.instances[0].requests),1)
                self.assertIsNone(player.snapshot()['last_response'])
                self.assertTrue(FakeBridge.instances[0].closed)
            finally:
                release.set();player.stop()

if __name__=='__main__':unittest.main()
