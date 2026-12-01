"""Completed builtin motions survive source/view changes; entirely offline.

Real workflow/runtime, memory transports, fake camera and speech. No SDK,
microphone, browser, sensor source, or robot connection is started.
"""
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from builtin_crane import BuiltinCraneWorkflow
from desk_runtime import DeskRuntime
from test_builtin_crane import Bridge
from test_desk_runtime import FakeBridge, FakeAnnouncements
from test_multimodal_runtime import CraneCamera, FakeSpeech


class CompletedBuiltinWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.bridge = Bridge()
        self.flow = BuiltinCraneWorkflow(self.bridge, clock=lambda: self.now)

    def through_release_request(self, *, gesture_error=False):
        self.flow.start('MOVE_RIGHT', 'text', 'first', 'session')
        self.bridge.reply(audio_duration_seconds=.1)
        self.flow.tick()
        self.bridge.reply(**({'status': 'error', 'code': 7400} if gesture_error else {}))
        self.flow.tick()
        self.now += 2.01
        self.flow.tick()
        self.assertEqual(self.bridge.requests[-1]['operation'], 'release')

    def test_finished_release_ack_is_not_relatched_by_source_or_view_stop(self):
        for reason in ('source_changed', 'ui_disconnected'):
            with self.subTest(reason=reason):
                self.setUp()
                self.through_release_request()
                self.bridge.reply()
                completed = self.flow.tick()
                self.assertEqual(completed['phase'], 'finished_unverified')
                self.assertTrue(completed['motion_dispatched'])  # Historical fact.
                self.assertFalse(completed['owns_bridge'])
                self.assertFalse(completed['requires_operator_check'])
                self.assertEqual(completed['last_response']['code'], 0)
                stopped = self.flow.stop(reason)
                self.assertEqual(stopped['phase'], 'finished_unverified')
                self.assertFalse(stopped['stop_requested'])
                self.assertEqual(len(self.bridge.requests), 3)
                # No replay, but a fresh request remains usable in this session.
                self.flow.start('MOVE_RIGHT', 'text', 'first', 'session')
                self.assertEqual(len(self.bridge.requests), 3)
                next_state = self.flow.start('HOIST_DOWN', 'camera', 'fresh', 'session')
                self.assertNotIn('start_rejected', next_state)
                self.assertEqual(self.bridge.requests[-1]['operation'], 'play_audio')

    def test_pending_release_is_still_stopped_and_cannot_resume_from_new_input(self):
        self.through_release_request()
        self.assertTrue(self.flow.snapshot()['owns_bridge'])
        self.flow.stop('ui_disconnected')
        self.bridge.reply()
        stopped = self.flow.tick()
        self.assertEqual(stopped['phase'], 'stopped_unverified')
        self.assertTrue(stopped['stop_requested'])
        self.assertIn('start_rejected', self.flow.start('HOIST_DOWN', 'camera', 'fresh', 'session'))
        self.assertEqual([r['operation'] for r in self.bridge.requests], ['play_audio', 'gesture', 'release'])

    def test_gesture_error_is_not_cleared_by_successful_cleanup_release(self):
        self.through_release_request(gesture_error=True)
        self.bridge.reply()
        state = self.flow.tick()
        self.assertEqual(state['last_response']['code'], 0)
        self.assertTrue(state['requires_operator_check'])
        self.flow.stop('source_changed')
        self.assertTrue(self.flow.snapshot()['stop_requested'])
        self.assertIn('start_rejected', self.flow.start('HOIST_DOWN', 'camera', 'fresh', 'session'))
        self.assertEqual(len(self.bridge.requests), 3)


class CompletedBuiltinRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient', FakeBridge).start()
        patch('desk_runtime.AnnouncementPlayer', FakeAnnouncements).start()
        patch('desk_runtime.LocalSpeechInput', FakeSpeech).start()
        for target in ('desk_runtime.LearnedArmClient', 'desk_runtime.LocomotionClient',
                       'announcement_player.AnnouncementPlayer.__init__'):
            guard = patch(target, side_effect=AssertionError('Real transport in offline regression')).start()
            self.addCleanup(guard.assert_not_called)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runtime = DeskRuntime(run_dir=temporary.name, camera_factory=CraneCamera,
                                   confirmation_mode='handsign', motion_backend='builtin')
        self.runtime._quit.set()
        self.runtime._thread.join(1)
        self.assertFalse(self.runtime._thread.is_alive())
        self.addCleanup(self.runtime.close)
        self.now = time.monotonic()
        self.runtime._custom_motion.clock = lambda: self.now

    def action(self, action, **fields):
        return self.runtime.action({'action': action, 'session_id': self.runtime.snapshot()['session_id'], **fields})

    def first_command(self):
        self.action('command_submit', text='右へ移動', source='text', utterance_id='first')

    def complete(self):
        flow = self.runtime._custom_motion
        flow.tick()
        flow.tick()
        self.now += 2.01
        flow.tick()
        flow.tick()
        self.assertEqual(flow.snapshot()['phase'], 'finished_unverified')

    def camera_event(self):
        self.runtime._camera.push('UNKNOWN', .99)
        self.runtime._camera.value['recognition_profile'] = 'camera_static_poses_v1'
        self.runtime._camera.value['crane_result'] = {
            'recognizer_run_id': str(uuid.uuid4()), 'event_valid': True,
            'latest_event': {'sequence': 1, 'intent': 'HOIST_DOWN',
                             'observed_at': time.monotonic(), 'confidence': .99}}
        self.runtime._step()

    def assert_second_motion(self):
        self.assertEqual(self.runtime._bridge.requests[-1]['operation'], 'gesture')
        self.assertEqual(self.runtime._bridge.requests[-1]['payload'], {'name': 'clap'})
        self.complete()
        self.assertEqual([r['operation'] for r in self.runtime._bridge.requests],
                         ['play_audio', 'gesture', 'release'] * 2)

    def test_text_completion_then_camera_source_switch_accepts_fresh_sign(self):
        self.first_command()
        self.complete()
        self.action('camera_start', recognition_scheme='crane')
        state = self.runtime._custom_motion.snapshot()
        self.assertEqual(state['phase'], 'finished_unverified')
        self.assertFalse(state['stop_requested'])
        self.assertEqual(len(self.runtime._bridge.requests), 3)
        self.camera_event()
        self.assert_second_motion()

    def test_finished_view_timeout_reconnect_does_not_replay_and_allows_fresh_sign(self):
        self.first_command()
        self.complete()
        self.runtime._view_at = time.monotonic() - self.runtime.view_timeout - 1
        self.runtime._step()
        self.assertTrue(self.runtime._view_disconnected)
        self.assertEqual(self.runtime._custom_motion.snapshot()['phase'], 'finished_unverified')
        self.assertFalse(self.runtime._custom_motion.snapshot()['stop_requested'])
        self.runtime.view_heartbeat()
        self.runtime._step()
        self.assertFalse(self.runtime._view_disconnected)
        self.assertEqual(len(self.runtime._bridge.requests), 3)
        self.action('camera_start', recognition_scheme='crane')
        self.assertEqual(len(self.runtime._bridge.requests), 3)
        self.camera_event()
        self.assert_second_motion()

    def test_active_view_timeout_still_cancels_before_audio_ack_and_never_replays(self):
        self.first_command()
        self.runtime._view_at = time.monotonic() - self.runtime.view_timeout - 1
        self.runtime._step()
        self.runtime._step()
        self.runtime._step()
        self.assertTrue(self.runtime._custom_motion.snapshot()['stop_requested'])
        self.assertFalse(any(r['operation'] == 'gesture' for r in self.runtime._bridge.requests))
        count = len(self.runtime._bridge.requests)
        self.runtime.view_heartbeat()
        self.runtime._step()
        self.assertEqual(len(self.runtime._bridge.requests), count)
        self.assertTrue(self.runtime._custom_motion.snapshot()['stop_requested'])


if __name__ == '__main__':
    unittest.main()
