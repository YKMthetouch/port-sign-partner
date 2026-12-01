"""Independent rejection cases for simulated supervised-trial evidence.

Reuses the contract test's in-memory fixture only. No files are promoted and
no robot, transport, SDK, simulator, or trained policy is started here.
"""
from copy import deepcopy
import unittest

from custom_motion_registry import RegistryError
import test_onsite_trial_contract as contract_fixture


class TrialHandoffEvidenceReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = contract_fixture.TrialContractTests()
        self.fixture.setUp()

    def episodes(self):
        return self.fixture.report['handoff']['episodes']

    def fresh(self):
        self.fixture.setUp()

    def test_every_supported_handoff_case_must_have_passed(self):
        required = [row['case'] for row in self.episodes()
                    if row['case'] != 'cancel_torque_off']
        for case in required:
            with self.subTest(case=case):
                self.fresh()
                row = next(row for row in self.episodes() if row['case'] == case)
                row['passed_under_this_assumption'] = False
                with self.assertRaisesRegex(RegistryError, 'onsite_supported_handoff_failed'):
                    self.fixture.verify()

    def test_each_named_case_is_required_including_torque_off(self):
        for case in [row['case'] for row in self.episodes()]:
            with self.subTest(case=case):
                self.fresh()
                self.fixture.report['handoff']['episodes'] = [
                    row for row in self.episodes() if row['case'] != case]
                with self.assertRaises(RegistryError):
                    self.fixture.verify()

    def test_duplicate_case_cannot_replace_missing_case(self):
        for index in range(len(self.episodes())):
            with self.subTest(index=index):
                self.fresh()
                rows = self.episodes()
                rows[index] = deepcopy(rows[(index + 1) % len(rows)])
                with self.assertRaisesRegex(RegistryError, 'onsite_handoff_cases_incomplete'):
                    self.fixture.verify()

    def test_six_pass_flags_without_named_hypotheses_are_not_evidence(self):
        self.fixture.report['handoff']['episodes'] = [
            {'passed_under_this_assumption': True} for _ in range(6)]
        with self.assertRaisesRegex(RegistryError, 'onsite_handoff_cases_incomplete'):
            self.fixture.verify()

    def test_extra_case_or_unknown_case_cannot_pad_evidence(self):
        self.episodes().append({'case': 'extra', 'passed_under_this_assumption': True})
        with self.assertRaisesRegex(RegistryError, 'onsite_handoff_cases_incomplete'):
            self.fixture.verify()
        self.fresh()
        self.episodes()[0]['case'] = 'different_controller'
        with self.assertRaisesRegex(RegistryError, 'onsite_handoff_cases_incomplete'):
            self.fixture.verify()

    def test_torque_off_result_must_be_boolean_and_remains_unverified(self):
        for invalid in (None, 0, 1, 'true', 'false'):
            with self.subTest(invalid=invalid):
                self.fresh()
                self.episodes()[-1]['passed_under_this_assumption'] = invalid
                with self.assertRaisesRegex(RegistryError, 'onsite_handoff_case_invalid'):
                    self.fixture.verify()
        for passed in (False, True):
            with self.subTest(valid=passed):
                self.fresh()
                self.episodes()[-1]['passed_under_this_assumption'] = passed
                self.fixture.report['handoff']['all_hypotheses_passed'] = passed
                result = self.fixture.verify()
                self.assertEqual(result['handoff_all_hypotheses_passed'], passed)
                self.assertFalse(result['firmware_handoff_validated'])
                self.assertTrue(result['trial_selection_only'])


if __name__ == '__main__':
    unittest.main()
