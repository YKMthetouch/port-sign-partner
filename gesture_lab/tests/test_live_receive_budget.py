"""Live callback rate/freshness tests using plain data; no SDK or transport."""
from collections import deque
from copy import deepcopy
import threading
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import learned_arm_worker as worker
from learned_arm_contract import get_profile, LowStateGuard, ContractError


class ReceiveBudgetTests(unittest.TestCase):
    def setUp(self):
        # Bypass the transport constructor entirely: no SDK imports or DDS.
        self.transport = worker.LiveTransport.__new__(worker.LiveTransport)
        transport = self.transport
        transport.profile = get_profile('g1_29_arms14')
        transport.supported_test = False
        transport.lock = threading.RLock()
        transport.samples = deque(maxlen=512)
        transport.body = deque(maxlen=512)
        transport.rest_samples = deque(maxlen=512)
        transport._last_received_processed = None
        transport.error = None
        transport.crc = SimpleNamespace(Crc=Mock(return_value=123))
        transport.fsm_code = 0
        transport.fsm = 501
        transport.fsm_at = 100.
        self.message = SimpleNamespace(
            tick=1, mode_machine=3, mode_pr=0, crc=123,
            motor_state=[SimpleNamespace(q=0., dq=0., tau_est=0.) for _ in range(35)],
            imu_state=SimpleNamespace(rpy=[0., 0., 0.], gyroscope=[0., 0., 0.]))

    def receive(self, at, message=None):
        with patch.object(worker, 'monotonic', return_value=at):
            self.transport._receive(message or self.message)

    def test_skips_before_crc_without_refreshing_observation(self):
        self.receive(100.)
        original = deepcopy(self.transport.rest_samples[-1])
        self.message.tick = 2
        self.message.motor_state[15].q = .1
        for at in (100.002, 100.005, 100.019):
            self.receive(at)
        self.transport.crc.Crc.assert_called_once()
        self.assertEqual(len(self.transport.samples), 1)
        self.assertEqual(len(self.transport.body), 1)
        self.assertEqual(self.transport.rest_samples[-1], original)
        self.assertEqual(self.transport.body_observation()['body_state_received_at'], 100.)
        self.assertEqual(self.transport._last_received_processed, 100.)
        self.receive(100.021)
        self.assertEqual(self.transport.crc.Crc.call_count, 2)
        self.assertEqual(self.transport.samples[-1][0]['tick'], 2)
        self.assertEqual(self.transport.samples[-1][1], 100.021)
        self.assertEqual(self.transport.samples[-1][0]['q'][0], .1)

    def test_next_processed_packet_still_checks_crc_and_guard_rejects_damage(self):
        self.receive(100.)
        self.transport.crc.Crc.return_value = 999
        self.message.tick = 2
        self.receive(100.005)
        self.assertTrue(self.transport.samples[-1][0]['crc_valid'])
        self.receive(100.021)
        damaged = self.transport.samples[-1][0]
        self.assertFalse(damaged['crc_valid'])
        self.assertEqual(self.transport.crc.Crc.call_count, 2)
        with self.assertRaises(ContractError):
            LowStateGuard(self.transport.profile).observe(damaged, 100.021)

    def test_processed_nonfinite_body_still_sets_error_without_refresh(self):
        self.receive(100.)
        self.message.imu_state.gyroscope[0] = float('nan')
        self.receive(100.021)
        self.assertIn('Nonfinite torso/lower-body observation', self.transport.error)
        self.assertEqual(len(self.transport.samples), 1)
        self.assertEqual(self.transport.body_observation()['body_state_received_at'], 100.)
        self.assertFalse(self.transport.condition(100.021)['verified'])

    def test_fifty_hz_retains_stillness_window_and_skips_cannot_extend_it(self):
        for index in range(24):
            self.message.tick = index + 1
            self.receive(100. + index * .021)
        last = self.transport.rest_samples[-1]['received_at']
        self.assertTrue(self.transport.condition(last)['verified'])
        self.receive(last + .002)
        self.assertEqual(self.transport.body_observation()['body_state_received_at'], last)
        self.assertFalse(self.transport.condition(last + .101)['verified'])

    def test_condition_diagnostics_distinguish_missing_and_stale_samples(self):
        condition = self.transport.condition(100.)
        self.assertEqual(condition['recent_unique_samples'], 0)
        for key in ('window_span', 'latest_age', 'max_lower_body_speed', 'max_imu_gyro'):
            self.assertIsNone(condition[key])
        self.assertEqual(condition['fsm_age'], 0.)
        self.receive(100.)
        condition = self.transport.condition(101.)
        self.assertFalse(condition['verified'])
        self.assertEqual(condition['recent_unique_samples'], 0)
        self.assertEqual(condition['latest_age'], 1.)
        self.assertIsNone(condition['window_span'])
        self.assertIsNone(condition['max_lower_body_speed'])

    def test_condition_diagnostics_explain_each_gate_without_changing_it(self):
        base = [(100. + index * .04, .01, .02, index + 1) for index in range(11)]
        self.transport.fsm_at = 100.4
        for reason in ('pass', 'speed', 'gyro', 'duplicates', 'span', 'age', 'fsm_age'):
            with self.subTest(reason=reason):
                rows = list(base)
                now = 100.4
                self.transport.fsm_at = now
                if reason == 'speed': rows[3] = (rows[3][0], .2, .02, 4)
                if reason == 'gyro': rows[3] = (rows[3][0], .01, .3, 4)
                if reason == 'duplicates': rows = [(r[0], r[1], r[2], 1) for r in rows]
                if reason == 'span': rows = [(100.2 + i * .02, r[1], r[2], r[3]) for i, r in enumerate(rows)]
                if reason == 'age': now += .101
                if reason == 'fsm_age': self.transport.fsm_at = now - .801
                self.transport.body = deque(rows)
                condition = self.transport.condition(now)
                self.assertEqual(condition['verified'], reason == 'pass')
                self.assertEqual(condition['lower_body_stationary'], reason in ('pass', 'fsm_age'))
                self.assertEqual(condition['recent_unique_samples'], 1 if reason == 'duplicates' else 11)
                self.assertAlmostEqual(condition['window_span'], .2 if reason == 'span' else .4)
                self.assertAlmostEqual(condition['latest_age'], .101 if reason == 'age' else 0.)
                self.assertEqual(condition['max_lower_body_speed'], .2 if reason == 'speed' else .01)
                self.assertEqual(condition['max_imu_gyro'], .3 if reason == 'gyro' else .02)
                self.assertAlmostEqual(condition['fsm_age'], .801 if reason == 'fsm_age' else (.101 if reason == 'age' else 0.))

    def test_unknown_fsm_age_is_reported_without_exception(self):
        self.transport.fsm_at = None
        condition = self.transport.condition(100.)
        self.assertIsNone(condition['fsm_age'])
        self.assertFalse(condition['verified'])

    def test_single_small_leg_spike_is_active_only_and_bounded_by_original_receipt(self):
        rows = [(100. + i * .04, .01, .02, i + 1) for i in range(11)]
        rows[-1] = (100.4, .21053, .02, 11)
        self.transport.body = deque(rows)
        self.transport.fsm_at = 100.4
        self.assertFalse(self.transport.condition(100.42)['verified'])
        active = self.transport.condition(100.42, allow_transient=True)
        self.assertTrue(active['verified'])
        self.assertTrue(active['tolerated_transient'])
        self.assertFalse(active['strict_lower_body_stationary'])
        self.assertEqual(active['transient_peak'], .21053)
        self.assertAlmostEqual(active['transient_duration'], .02)
        self.transport.body.append((100.43, .21053, .02, 11))
        self.assertTrue(self.transport.condition(100.439, allow_transient=True)['verified'])
        expired = self.transport.condition(100.441, allow_transient=True)
        self.assertFalse(expired['verified'])
        self.assertAlmostEqual(expired['transient_duration'], .041)

    def test_transient_does_not_relax_peak_multiple_ticks_gyro_freshness_or_fsm(self):
        base = [(100. + i * .04, .01, .02, i + 1) for i in range(11)]
        for reason in ('peak', 'consecutive', 'separated', 'gyro', 'stale', 'fsm'):
            with self.subTest(reason=reason):
                rows = list(base)
                rows[-1] = (100.4, .25 if reason == 'peak' else .21, .02, 11)
                if reason == 'consecutive': rows[-2] = (100.36, .21, .02, 10)
                if reason == 'separated': rows[5] = (100.2, .21, .02, 6)
                if reason == 'gyro': rows[5] = (100.2, .01, .3, 6)
                self.transport.body = deque(rows)
                self.transport.fsm_at = 99. if reason == 'fsm' else 100.4
                at = 100.501 if reason == 'stale' else 100.42
                self.assertFalse(self.transport.condition(at, allow_transient=True)['verified'])

    def test_recovery_requires_a_distinct_tick_within_forty_ms(self):
        base = [(100. + i * .04, .01, .02, i + 1) for i in range(11)]
        base[-1] = (100.4, .21, .02, 11)
        self.transport.fsm_at = 100.4
        for receipt, tick, allowed in ((100.421, 12, True), (100.421, 11, False), (100.441, 12, False)):
            self.transport.body = deque([*base, (receipt, .01, .02, tick)])
            condition = self.transport.condition(100.45, allow_transient=True)
            self.assertEqual(condition['verified'], allowed)
        # Worker activates the option only for an already-running controller.
        owner = worker.Worker.__new__(worker.Worker)
        owner.transport = self.transport
        self.transport.body = deque([*base, (100.421, .01, .02, 12)])
        owner.controller = SimpleNamespace(phase='idle')
        self.assertFalse(owner._condition(100.45)['verified'])
        owner.controller.phase = 'replaying'
        self.assertTrue(owner._condition(100.45)['verified'])

    def test_recorded_trial_body_replay_allows_only_the_isolated_leg_spike(self):
        path = Path(__file__).resolve().parents[1]/'runs/onsite/20261129-101052-trial/arms-d8ebdacf-aaaf-4adf-824b-aa7fc0611ec2/telemetry.jsonl'
        if not path.is_file(): self.skipTest('Recorded onsite trial is not present')
        rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        self.transport.body.clear()
        seen = set(); tolerated = 0; eligible = 0; peaks = []
        for row in rows:
            if row.get('type') != 'accepted_output': continue
            tick = row['state_tick']; receipt = row['body_state_received_at']
            if tick not in seen:
                seen.add(tick)
                self.transport.body.append((receipt, max(map(abs,row['lower_body_dq'])), max(map(abs,row['imu_gyro'])), tick))
            now = row['at']
            # This replay evaluates the recorded body channel only; FSM is a
            # fixed test fixture, not an assertion of historical RPC freshness.
            self.transport.fsm_at = now
            condition = self.transport.condition(now, allow_transient=True)
            if condition['recent_unique_samples'] < 10 or condition['window_span'] < .3: continue
            eligible += 1
            self.assertTrue(condition['verified'], condition)
            if condition['tolerated_transient']:
                tolerated += 1; peaks.append(condition['transient_peak'])
        self.assertGreater(eligible, 50)
        self.assertGreater(tolerated, 0)
        self.assertLess(max(peaks), .25)

    def test_supported_test_changes_only_active_supported_body_speed_screen(self):
        base = [(100. + i * .04, .01, .02, i + 1) for i in range(11)]
        self.transport.fsm_at = 100.4
        for enabled, speed, allowed in ((False,.278015,False),(True,.278015,True),(True,.35,True),(True,.5,False)):
            self.transport.supported_test = enabled
            rows = list(base); rows[-1] = (100.4, speed, .02, 11)
            self.transport.body = deque(rows)
            self.assertFalse(self.transport.condition(100.42)['verified'])
            state = self.transport.condition(100.42,allow_transient=True)
            self.assertEqual(state['verified'],allowed)
            self.assertEqual(state['supported_test'],enabled)
            self.assertEqual(state['transient_speed_cap'],.35 if enabled else .25)
            self.assertEqual(state['supported_body_screen_used'],enabled)
            self.assertEqual(state['supported_body_speed_cap'],.5 if enabled else None)
        self.transport.body = deque([*base[:-1],(100.4,.278015,.02,11)])
        self.assertTrue(self.transport.condition(100.441,allow_transient=True)['verified'])
        self.transport.body.append((100.421,.21,.02,12))
        self.transport.body.append((100.442,.37,.02,13))
        self.assertTrue(self.transport.condition(100.445,allow_transient=True)['verified'])
        self.assertFalse(self.transport.condition(100.445)['verified'])
        self.assertFalse(self.transport.condition(100.543,allow_transient=True)['verified'])
        self.transport.body.append((100.463,.1,.3,14))
        self.assertFalse(self.transport.condition(100.465,allow_transient=True)['verified'])

    def test_supported_test_replays_recorded_v2_body_spike(self):
        path = Path(__file__).resolve().parents[1]/'runs/onsite/20261129-101946-trial/arms-259079ae-33b0-4f22-95a0-8442972f060f/telemetry.jsonl'
        if not path.is_file(): self.skipTest('Recorded supported trial is not present')
        self.transport.supported_test = True
        self.transport.body.clear()
        seen=set(); eligible=0; tolerated=0; rejected=0; first_tolerated_peak=None
        for line in path.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            if row.get('type')!='accepted_output':continue
            tick=row['state_tick']; receipt=row['body_state_received_at']
            if tick not in seen:
                seen.add(tick)
                self.transport.body.append((receipt,max(map(abs,row['lower_body_dq'])),max(map(abs,row['imu_gyro'])),tick))
            now=row['at']; self.transport.fsm_at=now
            state=self.transport.condition(now,allow_transient=True)
            if state['recent_unique_samples']<10 or state['window_span']<.3:continue
            eligible+=1
            if state['tolerated_transient']:
                tolerated+=1
                if first_tolerated_peak is None:first_tolerated_peak=state['transient_peak']
            if not state['verified']:rejected+=1
            if state['max_lower_body_speed']>=.5:
                self.assertFalse(state['verified'])
        self.assertGreater(eligible,0)
        self.assertGreater(tolerated,0)
        self.assertAlmostEqual(first_tolerated_peak,.2780158817768097)
        # The supported bench screen tolerates the recorded repeated leg
        # corrections; this replay asserts no physical safety/completion claim.
        self.assertEqual(rejected,0)


if __name__ == '__main__':
    unittest.main()
