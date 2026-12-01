"""In-memory synthetic evidence only; no physical or training claims/files."""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from custom_motion_registry import RegistryError
from onsite_trial_contract import verify_trial,targets_sha
from learned_arm_backend import FADE_SECONDS


class TrialContractTests(unittest.TestCase):
    def setUp(self):
        # Asset/code evidence is independently checked in test_trial_physics_evidence.
        patcher=patch('onsite_trial_contract.verify_physics_evidence')
        patcher.start();self.addCleanup(patcher.stop)
        self.labels=b'{"labels_confirmed":true}'
        label_sha=hashlib.sha256(self.labels).hexdigest()
        frames=[[0.]*14,[.001]*14,[0.]*14]
        self.base={'frames':deepcopy(frames)}
        self.entry={'reference_id':'fixture','profile':'g1_29_arms14','source_archive_sha256':'s',
            'checkpoint_sha256':'c','evaluation_report_path':'evaluation.json'}
        base_entry={**self.entry,'artifact_path':'base.json','artifact_sha256':'b'*64}
        self.snapshot={'format':'g1_arm_rest_snapshot/v1','source':'live_lowstate_readonly',
            'profile':'g1_29_arms14','motion_commands_sent':False,'arm_publisher_created':False,
            'session_id':'synthetic-memory-fixture','samples':[{'mode_machine':3,'q':[0.]*14} for _ in range(10)]}
        self.alignment={'learned_frame_start':1,'learned_frame_count':3,'learned_frames_modified':False,
            'base_artifact_sha256':'b'*64,'rest_snapshot_sha256':'r'*64,'learned_frames_sha256':targets_sha(frames),
            'rest_observation':{'source':'live_lowstate_readonly','session_id':'synthetic-memory-fixture','mode_machine':3}}
        self.artifact={'frames':[[0.]*14]+deepcopy(frames)+[[0.]*14],
            'alignment':self.alignment,'evaluation':{'test_fixture_only':False}}
        self.report={'alignment':self.alignment,'test_fixture_only':False,
            'handoff':{'performed':True,'all_hypotheses_passed':False,'episodes':[
                {'case':name,'passed_under_this_assumption':name!='cancel_torque_off',
                 'production_controller_timing':True,'fade_seconds':FADE_SECONDS}
                for name in ('normal','initial_positive','initial_negative','cancel_hold',
                             'cancel_return_measured_rest','cancel_torque_off')]}}
        self.report['handoff']['controller_code_sha256']=hashlib.sha256(
            (Path(__file__).resolve().parents[1]/'learned_arm_backend.py').read_bytes()).hexdigest()
        self.suite={'format':'g1_onsite_alignment_suite/v1','profile':'g1_29_arms14',
            'all_alignment_replays_passed':True,'inputs_unchanged':True,'test_fixture_only':False,
            'input_labels_sha256':label_sha,'input_snapshot_sha256':'r'*64,'input_manifest_sha256':'m'*64,
            'entries':[{'reference_id':'fixture','passed':True,'evaluation_report':'evaluation.json'}]}
        self.manifest={'trial_selection':{'format':'g1_supervised_trial_selection/v1','profile':'g1_29_arms14',
            'supervised_trial_only':True,'hardware_verified':False,'labels_sha256':label_sha,
            'alignment_suite_path':'suite.json','alignment_suite_sha256':'a'*64,
            'rest_snapshot_path':'rest.json','rest_snapshot_sha256':'r'*64,
            'base_manifest_path':'manifest.json','base_manifest_sha256':'m'*64}}
        self.objects={'suite.json':('a'*64,self.suite),'rest.json':('r'*64,self.snapshot),
            'manifest.json':('m'*64,{'motions':[base_entry]}),'base.json':('b'*64,self.base)}
        def hashed(path,sha):
            expected,value=self.objects[path]
            if expected!=sha:raise RegistryError('artifact_hash_mismatch')
            return Path(path),deepcopy(value)
        self.registry=SimpleNamespace(profile='g1_29_arms14',_hashed_object=hashed)

    def verify(self):
        return verify_trial(self.registry,self.manifest,self.entry,self.artifact,self.report,self.labels)

    def test_trial_selection_never_claims_hardware_handoff_validated(self):
        value=self.verify()
        self.assertTrue(value['trial_selection_only'])
        self.assertFalse(value['firmware_handoff_validated'])
        self.assertFalse(value['handoff_all_hypotheses_passed'])

    def test_report_path_accepts_only_equivalent_separator_spelling(self):
        posix='runs/onsite/alignment/stop/alignment_evaluation.json'
        native=posix.replace('/', '\\')
        for suite_path,manifest_path in ((native,posix),(posix,native),
                                        ('runs\\onsite/alignment\\stop/alignment_evaluation.json',posix)):
            with self.subTest(suite_path=suite_path,manifest_path=manifest_path):
                self.suite['entries'][0]['evaluation_report']=suite_path
                self.entry['evaluation_report_path']=manifest_path
                result=self.verify()
                self.assertTrue(result['trial_selection_only'])
                self.assertFalse(result['firmware_handoff_validated'])

    def test_report_path_separator_normalization_does_not_accept_other_files(self):
        self.entry['evaluation_report_path']='runs/onsite/alignment/stop/alignment_evaluation.json'
        for report_path in ('runs\\onsite\\alignment\\hoist_up\\alignment_evaluation.json',
                            'runs\\onsite\\alignment\\stop\\other_evaluation.json',
                            'runs/onsite/alignment/stop/../stop/alignment_evaluation.json',None):
            with self.subTest(report_path=report_path):
                self.suite['entries'][0]['evaluation_report']=report_path
                with self.assertRaisesRegex(RegistryError,'onsite_alignment_report_mismatch'):
                    self.verify()

    def test_labels_and_snapshot_are_bound_to_same_alignment_run(self):
        original=self.labels
        self.labels+=b' '
        with self.assertRaisesRegex(RegistryError,'onsite_labels_changed'):self.verify()
        self.labels=original
        self.suite['input_snapshot_sha256']='different'
        with self.assertRaisesRegex(RegistryError,'onsite_measured_rest_invalid'):self.verify()

    def test_changed_learned_segment_and_changed_rest_are_rejected(self):
        self.artifact['frames'][2][0]=.002
        with self.assertRaisesRegex(RegistryError,'onsite_learned_segment_changed'):self.verify()
        self.artifact['frames'][2][0]=.001
        self.snapshot['samples'][-1]['q'][0]=.1
        with self.assertRaisesRegex(RegistryError,'onsite_rest_binding_mismatch'):self.verify()

    def test_synthetic_snapshot_or_evaluation_cannot_enter_trial(self):
        self.snapshot['source']='synthetic_fixture'
        with self.assertRaisesRegex(RegistryError,'onsite_measured_rest_invalid'):self.verify()
        self.snapshot['source']='live_lowstate_readonly'
        self.report['test_fixture_only']=True
        with self.assertRaisesRegex(RegistryError,'onsite_trial_evidence_incomplete'):self.verify()

    def test_profile_and_physical_claim_rejected(self):
        self.manifest['trial_selection']['profile']='g1_23_arms10'
        with self.assertRaisesRegex(RegistryError,'onsite_trial_selection_missing'):self.verify()
        self.manifest['trial_selection']['profile']='g1_29_arms14'
        self.manifest['trial_selection']['hardware_verified']=True
        with self.assertRaisesRegex(RegistryError,'onsite_trial_selection_missing'):self.verify()

    def test_different_controller_or_release_timing_is_not_reused(self):
        original=self.report['handoff']['controller_code_sha256']
        self.report['handoff']['controller_code_sha256']='old-controller'
        with self.assertRaisesRegex(RegistryError,'onsite_handoff_controller_changed'):self.verify()
        self.report['handoff']['controller_code_sha256']=original
        self.report['handoff']['episodes'][0]['fade_seconds']=.5
        with self.assertRaisesRegex(RegistryError,'onsite_handoff_timing_mismatch'):self.verify()

    def use_revision_one(self):
        for sample in self.snapshot['samples']:sample['mode_machine']=5
        self.alignment['rest_observation']['mode_machine']=5
        self.artifact['physics_model']={'model_revision':'official_rev_1_0',
            'model_builder':'rev1_model','applicable_mode_machine':[5]}
        self.alignment['model_transfer']={'explicit_selection':True,'target_mode_machine':5,
            'target_physics_model':deepcopy(self.artifact['physics_model']),
            'learned_frames_modified':False,'new_model_retraining_performed':False}

    def test_explicit_matching_revision_transfer_keeps_hardware_unverified(self):
        self.use_revision_one()
        result=self.verify()
        self.assertEqual(result['rest_mode_machine'],5)
        self.assertFalse(result['firmware_handoff_validated'])

    def test_revision_one_cannot_silently_reuse_legacy_model(self):
        for sample in self.snapshot['samples']:sample['mode_machine']=5
        self.alignment['rest_observation']['mode_machine']=5
        with self.assertRaisesRegex(RegistryError,'onsite_revision_model_required'):self.verify()

    def test_revision_transfer_requires_identical_target_and_unchanged_learning(self):
        self.use_revision_one()
        for field,value in (('explicit_selection',False),('target_mode_machine',4),
                            ('target_physics_model',{}),('learned_frames_modified',True),
                            ('new_model_retraining_performed',True)):
            original=self.alignment['model_transfer'][field]
            self.alignment['model_transfer'][field]=value
            with self.assertRaisesRegex(RegistryError,'onsite_revision_transfer_mismatch'):self.verify()
            self.alignment['model_transfer'][field]=original

    def test_revision_transfer_cannot_accept_another_machine_type(self):
        self.use_revision_one()
        self.artifact['physics_model']['applicable_mode_machine']=[5,6]
        with self.assertRaisesRegex(RegistryError,'onsite_revision_transfer_mismatch'):self.verify()

    def test_dof_compatible_but_unevaluated_machine_cannot_be_promoted(self):
        for mode in (6,11,12,13,14,15,16,18):
            with self.subTest(mode=mode):
                for sample in self.snapshot['samples']:sample['mode_machine']=mode
                self.alignment['rest_observation']['mode_machine']=mode
                with self.assertRaisesRegex(RegistryError,'onsite_machine_model_not_evaluated'):
                    self.verify()


if __name__=='__main__':unittest.main()
