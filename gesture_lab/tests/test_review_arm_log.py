import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

from arm_telemetry import ArmTelemetryRecorder
from review_arm_log import review_log, text_summary, main


class ArmLogReviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'closed.jsonl'
        self.header = {'type': 'header', 'format': 'g1_arm_telemetry/v1',
                       'mode': 'mock', 'profile': 'g1_29_arms14', 'physical_motion_completed': False}

    def output(self, at=10., weight=1., phase='tracking', ref='capture_3'):
        return {'type': 'accepted_output', 'at': at, 'mode': 'mock', 'phase': phase,
                'reference_id': ref, 'artifact_sha256': 'a'*64, 'weight': weight,
                'target_q': [.2]*14, 'q': [.1]*14, 'dq': [-.3]*14, 'tau_est': [-2.]*14,
                'state_received_at': at-.01, 'physical_motion_completed': False}

    def write(self, rows, tail=''):
        self.path.write_text(''.join(json.dumps(row)+'\n' for row in rows)+tail, encoding='utf8')
        return review_log(self.path)

    def footer(self, dropped=0):
        return {'type': 'footer', 'at': 200., 'dropped_records': dropped}

    def test_real_recorder_closed_fixture_preserves_trial_boundaries_and_units(self):
        rows = [self.output(10.), self.output(10.02, 0, 'completed_unverified'),
                self.output(100., .2, 'acquiring'), self.output(100.04, 0, 'cancelled_unverified')]
        for row in rows:
            row.update(imu_rpy=[.01, -.02, .03], imu_gyro=[-.05, 0, 0], lower_body_dq=[.07]*12,
                       body_state_received_at=row['at']-.005, body_observation_source='mock_fixture')
        recorder = ArmTelemetryRecorder(self.path, mode='mock', profile='g1_29_arms14')
        for row in rows:
            recorder.record(row)
        self.assertFalse(recorder.close()['thread_alive'])
        result = review_log(self.path)
        self.assertEqual(result['log_status'], 'closed')
        self.assertEqual(result['accepted_output_records'], 4)
        self.assertEqual(result['intervals_excluded_as_trial_boundaries'], 1)
        self.assertAlmostEqual(result['metrics']['within_trial_intervals']['mean'], .03)
        self.assertAlmostEqual(result['metrics']['all_accepted_intervals']['max'], 89.98)
        self.assertAlmostEqual(result['metrics']['q_target_abs_error']['max'], .1)
        self.assertEqual(result['metrics']['dq_abs']['max'], .3)
        self.assertEqual(result['metrics']['tau_est_abs']['max'], 2)
        self.assertEqual(result['metrics']['imu_gyro_abs']['max'], .05)
        self.assertTrue(result['last_recorded_accepted_weight_zero'])
        self.assertTrue(result['final_weight_zero_acceptance'])
        self.assertTrue(result['simulation_is_transport_fixture'])
        self.assertFalse(result['physical_motion_completed'])
        self.assertFalse(result['robot_receipt_confirmed'])
        self.assertIn('実機データではありません', text_summary(result))

    def test_missing_footer_and_drops_do_not_certify_last_output_or_fill_absent_imu(self):
        base = [self.header, self.output(weight=0)]
        incomplete = self.write(base)
        dropped = self.write(base + [self.footer(3)])
        self.assertEqual(incomplete['log_status'], 'incomplete')
        self.assertIsNone(incomplete['dropped_records'])
        self.assertEqual(dropped['log_status'], 'closed_with_drops')
        self.assertEqual(dropped['dropped_records'], 3)
        for result in (incomplete, dropped):
            self.assertTrue(result['last_recorded_accepted_weight_zero'])
            self.assertIsNone(result['final_weight_zero_acceptance'])
            self.assertIsNone(result['metrics']['imu_rpy_abs']['max'])
            self.assertEqual(result['metrics']['imu_rpy_abs']['status'], 'unknown')
            self.assertEqual(result['missing_measurement_records']['imu_rpy'], 1)

    def test_corrupt_or_inconsistent_records_are_not_a_closed_success(self):
        row = self.output(weight=0)
        cases = []
        wrong_mode = deepcopy(row); wrong_mode['mode'] = 'live'; cases.append([self.header, wrong_mode, self.footer()])
        wrong_size = deepcopy(row); wrong_size['q'] = [0]*10; cases.append([self.header, wrong_size, self.footer()])
        false_claim = deepcopy(row); false_claim['physical_motion_completed'] = True; cases.append([self.header, false_claim, self.footer()])
        cases.extend(([row, self.footer()], [self.header, self.footer(), row], [self.header, row, self.footer(), self.footer()]))
        for rows in cases:
            with self.subTest(rows=rows):
                result = self.write(rows)
                self.assertEqual(result['log_status'], 'invalid')
                self.assertIsNone(result['final_weight_zero_acceptance'])
                self.assertFalse(result['physical_motion_completed'])
        for tail in ('{"type":"accepted_output"', '{"type":"footer","type":"footer"}\n', '{"type":"accepted_output","q":[NaN]}\n'):
            with self.subTest(tail=tail):
                result = self.write([self.header, row], tail)
                self.assertEqual(result['log_status'], 'invalid')
                self.assertTrue(result['missing_footer'])

    def test_optional_body_sample_after_acceptance_is_known_asynchrony_not_fake_age(self):
        row = self.output(weight=0)
        row.update(body_state_received_at=10.002, imu_rpy=[0, 0, 0])
        result = self.write([self.header, row, self.footer()])
        self.assertEqual(result['log_status'], 'closed')
        self.assertIn('body_observation_after_acceptance', result['warnings'])
        self.assertIsNone(result['metrics']['body_state_age_at_acceptance']['max'])
        self.assertEqual(result['metrics']['imu_rpy_abs']['max'], 0)

    def test_no_commands_is_distinct_from_zero_weight_and_output_never_overwrites(self):
        result = self.write([self.header, self.footer()])
        self.assertEqual(result['accepted_output_records'], 0)
        self.assertIsNone(result['last_recorded_accepted_weight_zero'])
        self.assertIsNone(result['metrics']['dq_abs']['max'])
        target = self.path.with_suffix('.review.json')
        original = self.path.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.path), '--output', str(target)]), 0)
            contents = target.read_bytes()
            self.assertEqual(main([str(self.path), '--output', str(target)]), 2)
        self.assertEqual(target.read_bytes(), contents)
        self.assertEqual(self.path.read_bytes(), original)

    def test_live_23_profile_and_nonzero_last_weight_are_reported_without_success(self):
        header = {**self.header, 'mode': 'live', 'profile': 'g1_23_arms10'}
        row = self.output(weight=.1)
        row['mode'] = 'live'
        for key in ('q', 'target_q', 'dq', 'tau_est'):
            row[key] = row[key][:10]
        result = self.write([header, row, self.footer()])
        self.assertEqual(result['log_status'], 'closed')
        self.assertFalse(result['simulation_is_transport_fixture'])
        self.assertFalse(result['final_weight_zero_acceptance'])
        self.assertFalse(result['physical_motion_completed'])


if __name__ == '__main__':
    unittest.main()
