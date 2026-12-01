"""Fail-closed binding of trial physics code and model, no simulator run."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from custom_motion_registry import RegistryError
from onsite_trial_contract import verify_physics_evidence


class PhysicsEvidenceTests(unittest.TestCase):
    def setUp(self):
        names=['motion_training/onsite_alignment.py','motion_training/physics_model_reference.py','motion_training/rev1_model.py',
            'motion_training/motion_contract.py','gesture_lab/learned_arm_contract.py',
            'gesture_lab/learned_arm_backend.py','gesture_lab/arm_clock.py']
        names += ['motion_training/arms_'+name+'.py' for name in ('model','handoff','replay','evaluation')]
        self.engine={'format':'g1_alignment_engine/v1','profile':'g1_29_arms14',
            'files':[{'path':name,'sha256':'f'*64} for name in names]}
        self.model={'format':'g1_physics_model/v1','profile':'g1_29_arms14',
            'rubber_hand_collision_enabled':True,'hardware_geometry_verified':False}
        self.artifact={'physics_model':self.model}
        self.report={'engine_provenance':self.engine,'physics_model':self.model,'physics_model_and_engine_unchanged':True}
        self.suite={'engine_provenance':self.engine}
        self.registry=SimpleNamespace(profile='g1_29_arms14',workspace=Path('.'),_file=Mock())
        self.patcher=patch('onsite_trial_contract.resolve_physics_model',return_value=Path('fixture.xml'))
        self.resolve=self.patcher.start();self.addCleanup(self.patcher.stop)

    def verify(self):verify_physics_evidence(self.registry,self.artifact,self.report,self.suite)

    def test_every_expected_source_is_checked_and_model_assets_resolved(self):
        self.verify()
        self.assertEqual(self.registry._file.call_count,11)
        self.resolve.assert_called_once_with(self.model,profile=self.registry.profile,root=self.registry.workspace)

    def test_changed_or_omitted_physics_code_cannot_reuse_report(self):
        self.registry._file.side_effect=RegistryError('artifact_hash_mismatch')
        with self.assertRaisesRegex(RegistryError,'artifact_hash_mismatch'):self.verify()
        self.registry._file.side_effect=None
        self.engine['files'].pop()
        with self.assertRaisesRegex(RegistryError,'engine_files_incomplete'):self.verify()

    def test_visual_only_hand_or_changed_asset_is_rejected(self):
        self.model['rubber_hand_collision_enabled']=False
        with self.assertRaisesRegex(RegistryError,'physics_model_mismatch'):self.verify()
        self.model['rubber_hand_collision_enabled']=True
        self.resolve.side_effect=ValueError('mesh SHA mismatch')
        with self.assertRaisesRegex(RegistryError,'physics_assets_changed'):self.verify()

    def test_suite_and_motion_report_must_use_identical_engine(self):
        self.suite['engine_provenance']=deepcopy(self.engine)
        self.suite['engine_provenance']['files'][0]['sha256']='0'*64
        with self.assertRaisesRegex(RegistryError,'physics_engine_missing'):self.verify()


if __name__=='__main__':unittest.main()
