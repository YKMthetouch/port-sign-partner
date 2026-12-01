"""The machine table rejects mismatches without hardware, IO or auto-selection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from machine_profile_check import MachineProfileError,require_machine_profile


class MachineProfileTests(unittest.TestCase):
    def test_all_documented_body_profiles_and_opposite_selection_rejected(self):
        groups={'g1_23_arms10':(1,4,10),'g1_29_arms14':(2,3,5,6,11,12,13,14,15,16,18)}
        for profile,modes in groups.items():
            wrong='g1_29_arms14' if profile=='g1_23_arms10' else 'g1_23_arms10'
            for mode in modes:
                with self.subTest(profile=profile,mode=mode):
                    value=require_machine_profile(profile,mode)
                    self.assertTrue(value['joint_count_compatible'])
                    self.assertEqual(value['selected_profile'],profile)
                    with self.assertRaises(MachineProfileError) as caught:require_machine_profile(wrong,mode)
                    self.assertEqual(caught.exception.code,'machine_profile_mismatch')

    def test_unknown_dual_arm_and_g1plus_fail_closed(self):
        for profile in ('g1_23_arms10','g1_29_arms14'):
            for mode in range(256):
                if mode in (1,2,3,4,5,6,10,11,12,13,14,15,16,18):continue
                with self.subTest(profile=profile,mode=mode),self.assertRaises(MachineProfileError) as caught:
                    require_machine_profile(profile,mode)
                self.assertEqual(caught.exception.code,'unsupported_machine_variant' if mode in (9,23) else 'unknown_machine_type')

    def test_wrong_types_and_unselected_profile_rejected(self):
        for mode in (True,False,1.,'1',None,-1,256):
            with self.assertRaises(MachineProfileError) as caught:require_machine_profile('g1_23_arms10',mode)
            self.assertEqual(caught.exception.code,'invalid_machine_type')
        for profile in (None,23,'auto','G1_EDU','g1_23'):
            with self.assertRaises(MachineProfileError) as caught:require_machine_profile(profile,1)
            self.assertEqual(caught.exception.code,'invalid_selected_profile')

    def test_matching_machine_is_never_hand_firmware_or_execution_approval(self):
        for profile,mode in (('g1_23_arms10',1),('g1_29_arms14',2),('g1_29_arms14',13)):
            with patch('builtins.open',side_effect=AssertionError('Unexpected IO')):
                value=require_machine_profile(profile,mode)
            for flag in ('automatic_profile_selection','hardware_model_revision_verified','hand_configuration_verified',
                         'firmware_arm_sdk_verified','robot_execution_allowed','dexterous_hand_mass_and_geometry_modelled'):
                self.assertFalse(value[flag])
        modern=require_machine_profile('g1_29_arms14',13)
        self.assertFalse(modern['upstream_source_xml']['rubber_hand_collision_enabled'])
        self.assertTrue(require_machine_profile('g1_23_arms10',1)['upstream_source_xml']['rubber_hand_collision_enabled'])
        self.assertNotIn('training_rubber_hand_collision_enabled',modern)
        self.assertFalse(modern['candidate_physics_model_resolved'])
        self.assertIsNone(modern['candidate_rubber_hand_collision_enabled'])
        self.assertIn('artifact.physics_model',modern['candidate_physics_evidence_location'])
        self.assertEqual(modern['documented_wrist_pitch_yaw_motor'],'5010')
        self.assertFalse(modern['same_documented_legacy_model_type'])
        modern['required_onsite_checks'].clear()
        self.assertEqual(len(require_machine_profile('g1_29_arms14',13)['required_onsite_checks']),3)


if __name__=='__main__':unittest.main()
