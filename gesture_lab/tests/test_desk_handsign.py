"""Direct hand-sign mode through the desk boundary, using no robot transport."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from test_desk_runtime import FakeBridge, FakeCamera, fast_session


class HandsignDeskTests(unittest.TestCase):
    def setUp(self):
        FakeBridge.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch('desk_runtime.BridgeClient', FakeBridge).start()
        patch('desk_runtime.Session', fast_session).start()
        self.runtime = DeskRuntime(run_dir=self.temp.name, confirmation_mode='handsign', camera_factory=FakeCamera)
        self.addCleanup(self.runtime.close)

    def act(self, action, **fields):
        return self.runtime.action({'action': action, 'session_id': self.runtime.snapshot()['session_id'], **fields})

    def wait(self, condition, timeout=2):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            state = self.runtime.snapshot()
            if condition(state):
                return state
            time.sleep(.01)
        self.fail('Expected state did not arrive: ' + self.runtime.snapshot()['phase'])

    def test_full_sequence_needs_no_confirmation_and_never_claims_human_review(self):
        self.act('demo', label='CALL')
        time.sleep(.12)
        self.assertEqual(FakeBridge.instances[0].requests, [], 'initial held sign cannot dispatch')
        self.act('demo', label='UNKNOWN')
        self.wait(lambda s: not s['needs_neutral_after_review'])
        self.act('demo', label='CALL')
        state = self.wait(lambda s: s['phase'] == 'completed')
        self.assertEqual([r['operation'] for r in FakeBridge.instances[0].requests],
                         ['play_audio', 'play_audio', 'gesture', 'release'])
        self.assertFalse(state['can_confirm'])
        self.assertFalse(state['proposal']['human_confirmed'])
        self.assertFalse(state['requires_result_review'])
        self.assertFalse(state['physical_motion_completed'])
        self.assertEqual(state['desk']['result_review']['status'], 'unverified')
        self.assertFalse(state['desk']['result_review']['human_reported_motion_completed'])
        time.sleep(.15)
        self.assertEqual(len(FakeBridge.instances[0].requests), 4, 'held sign cannot repeat')
        self.act('demo', label='UNKNOWN')
        self.wait(lambda s: not s['needs_neutral_after_review'])
        self.act('demo', label='DONE')
        self.wait(lambda s: s['phase'] == 'completed' and s['proposal']['signal'] == 'DONE')
        self.assertEqual(len(FakeBridge.instances[0].requests), 8)
        rows = [json.loads(line) for line in Path(state['desk']['log_file']).read_text(encoding='utf-8').splitlines()]
        self.assertFalse(any(r['kind'] in ('human_confirmation', 'human_result_review') for r in rows))

    def test_restart_keeps_mode_and_requires_fresh_neutral(self):
        state = self.act('restart', persona='kansai', voice='haruka', speech_rate='normal')
        self.assertEqual(state['confirmation_mode'], 'handsign')
        self.assertTrue(state['needs_neutral_after_review'])
        self.assertEqual(state['desk']['input_source'], 'idle')
        self.assertEqual(state['persona'], 'kansai')
        public = DimosAdapter(self.runtime).call_tool('get_handsign_state', {})
        self.assertEqual(public['confirmation_mode'], 'handsign')
        self.assertEqual(public['confirmation_authority'], 'observed_handsign')
        self.assertFalse(public['agent_can_send_motion'])
        self.assertFalse(public['agent_can_confirm'])
        events = DimosAdapter(self.runtime).call_tool('get_handsign_events', {})
        self.assertEqual(events['confirmation_mode'], 'handsign')
        self.assertEqual(events['confirmation_authority'], 'observed_handsign')

    def test_task_description_matches_direct_mode(self):
        state = self.runtime.snapshot()
        plan = self.runtime.propose_port_task(session_id=state['session_id'], instruction='hand-sign demonstration')
        self.assertIn('確認ボタンの操作は不要', ''.join(plan['steps']))
        self.assertNotIn('人が動作の結果を確認する', plan['steps'])


if __name__ == '__main__':
    unittest.main()
