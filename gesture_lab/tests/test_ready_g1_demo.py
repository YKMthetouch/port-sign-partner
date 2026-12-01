import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import start_ready_g1_demo as demo


class ReadyDemoTests(unittest.TestCase):
    def test_check_does_not_open_browser_or_contact_robot(self):
        with patch.object(demo, 'request', side_effect=[{'desk': {'mode': 'live'}}, {'running': False}]) as req, patch.object(demo.webbrowser, 'open') as browser, patch.object(demo.socket, 'create_connection') as network:
            result = demo.run(False)
            self.assertTrue(result['ready'])
            self.assertFalse(result['sensor_start_requested'])
            browser.assert_not_called()
            network.assert_not_called()
            self.assertTrue(all(len(c.args) == 1 for c in req.call_args_list))

    def test_start_posts_only_sensor_start_with_current_session(self):
        state = {'desk': {'mode': 'live'}, 'session_id': 'current', 'stopped': True, 'voice': 'metan'}
        responses = [state, {'running': False}, '<meta name="desk-token" content="test-token">', state, {}, state,
                     {'camera': {'state': 'live', 'freshness_verified': True, 'stale': False}, 'lidar': {'state': 'live'}}]
        with patch.object(demo, 'request', side_effect=responses) as req, patch.object(demo.webbrowser, 'open', return_value=True), patch.object(demo.socket, 'create_connection', return_value=MagicMock()):
            result = demo.run(True)
            self.assertTrue(result['camera_live'])
            posts = [c for c in req.call_args_list if len(c.args) > 1]
            self.assertEqual(len(posts), 1)
            self.assertEqual(posts[0].args[1], {'action': 'sensor_start', 'session_id': 'current', 'mode': 'live'})

    def test_rejects_mock_dashboard(self):
        with patch.object(demo, 'request', return_value={'desk': {'mode': 'mock'}}), patch.object(demo.socket, 'create_connection') as network:
            with self.assertRaises(RuntimeError):
                demo.run(True)
            network.assert_not_called()

    def test_applies_default_voice_on_cue_and_preserves_stopped_state(self):
        old = {'desk': {'mode': 'live', 'input_source': 'idle'}, 'session_id': 'old', 'stopped': True, 'voice': 'haruka', 'persona': 'kansai', 'speech_rate': 'slow'}
        new = {**old, 'session_id': 'new', 'voice': 'metan'}
        responses = [old, {'running': False}, '<meta name="desk-token" content="test-token">', old,
                     new, new, {'running': False}, {}, new,
                     {'camera': {'state': 'live', 'freshness_verified': True, 'stale': False}}]
        with patch.object(demo, 'request', side_effect=responses) as req, patch.object(demo.webbrowser, 'open', return_value=True), patch.object(demo.socket, 'create_connection', return_value=MagicMock()):
            result = demo.run(True)
            posts = [c.args[1] for c in req.call_args_list if len(c.args) > 1]
            self.assertEqual([p['action'] for p in posts], ['restart', 'stop', 'sensor_start'])
            self.assertEqual(posts[0]['voice'], 'metan')
            self.assertEqual(posts[0]['persona'], 'kansai')
            self.assertEqual(posts[0]['speech_rate'], 'slow')
            self.assertEqual(posts[1]['session_id'], 'new')
            self.assertTrue(result['voice_updated'])


if __name__ == '__main__':
    unittest.main()
