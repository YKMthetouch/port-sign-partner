"""Synthetic rest fixtures and actual MuJoCo connection physics, no robot."""
from copy import deepcopy
import json
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'motion_training'),str(ROOT/'gesture_lab'),str(ROOT/'gesture_lab/tests')]
from onsite_alignment import (validate_snapshot,compose,connection,targets_digest,replay,
                               align_from_registry,align_all,handoff_probes,DOMAINS,PROFILE,COMMAND_CATALOG,
                               select_physics_model,engine_provenance,NATIVE10_SPEC)
from learned_arm_contract import get_profile
from learned_arm_registry import LearnedArmRegistry
from learned_fixture import build_library
from test_learned_arm_backend import fixture


def rest_snapshot(rest=None):
    rest=rest or fixture()['frames'][0]
    samples=[]
    for index in range(20):
        samples.append({'tick':index+1,'mode_machine':3,'mode_pr':0,'motor_count':35,
            'q':list(rest),'dq':[0.]*14,'tau_est':[0.]*14,'crc_valid':True,
            'received_at':100+index*.02,'imu_rpy':[0.]*3,'imu_gyro':[0.]*3,'lower_body_dq':[0.]*12})
    return {'format':'g1_arm_rest_snapshot/v1','profile':PROFILE,'source':'synthetic_fixture',
        'joint_names':list(get_profile(PROFILE).joint_names),'session_id':'explicit-synthetic-test',
        'captured_at_utc':'2026-11-28T14:00:00+00:00','fsm_id':501,'samples':samples}


def ten_fixture():
    value=fixture();value['profile']='g1_23_arms10'
    value['joint_names']=list(get_profile(value['profile']).joint_names)
    value['frames']=[row[:5]+row[7:12] for row in value['frames']]
    return value


def ten_snapshot(rest=None):
    value=rest_snapshot();value['profile']='g1_23_arms10'
    value['joint_names']=list(get_profile(value['profile']).joint_names)
    for sample in value['samples']:
        sample.update(q=list(rest or ten_fixture()['frames'][0]),dq=[0.]*10,tau_est=[0.]*10)
    return value


class SnapshotTests(unittest.TestCase):
    def test_fixture_requires_explicit_opt_in_and_retains_evidence(self):
        with self.assertRaisesRegex(ValueError,'measured rest source'):validate_snapshot(rest_snapshot())
        rest,metadata=validate_snapshot(rest_snapshot(),allow_synthetic_fixture=True)
        self.assertEqual(rest,fixture()['frames'][0])
        self.assertEqual(metadata['observations'],20)
        self.assertFalse(metadata['snapshot_is_current_pose_authorization'])

    def test_moving_invalid_duplicate_or_short_observations_rejected(self):
        for change in ('arm','leg_nan','gyro','tilt','duplicate','mode','short','spread','profile'):
            value=rest_snapshot()
            if change=='arm':value['samples'][-1]['dq'][3]=.2
            elif change=='leg_nan':value['samples'][-1]['lower_body_dq'][8]=math.nan
            elif change=='gyro':value['samples'][-1]['imu_gyro'][1]=.31
            elif change=='tilt':value['samples'][-1]['imu_rpy'][0]=.21
            elif change=='duplicate':value['samples'][-1]['tick']-=1
            elif change=='mode':value['samples'][-1]['mode_machine']=4
            elif change=='short':value['samples']=value['samples'][:10]
            elif change=='spread':value['samples'][-1]['q'][0]+=.03
            else:value['profile']='g1_23_arms10'
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_snapshot(value,allow_synthetic_fixture=True)


class CompositionTests(unittest.TestCase):
    def test_multiple_rest_poses_preserve_every_learned_frame(self):
        base=fixture();original=deepcopy(base)
        for delta in (0.,.1,-.1,.35):
            rest=list(base['frames'][0]);rest[0]+=delta;rest[7]+=delta
            result,info=compose(base,rest)
            first=info['learned_frame_start'];count=info['learned_frame_count']
            self.assertEqual(result['frames'][first:first+count],base['frames'])
            self.assertEqual(info['learned_frames_sha256'],targets_digest(base['frames']))
            self.assertEqual(result['frames'][0],rest);self.assertEqual(result['frames'][-1],rest)
            self.assertEqual(result['initial_pose'],rest);self.assertEqual(result['final_pose'],rest)
            rows=np.asarray(result['frames']);vel=np.diff(rows,axis=0)/.02
            accel=np.diff(np.vstack([np.zeros(14),vel,np.zeros(14)]),axis=0)/.02
            self.assertLessEqual(np.max(abs(vel)),.5+1e-7)
            self.assertLessEqual(np.max(abs(accel)),1.+1e-7)
        self.assertEqual(base,original)

    def test_bad_rest_or_rate_is_rejected_not_clipped(self):
        rest=list(fixture()['frames'][0]);rest[0]=99
        with self.assertRaises(ValueError):compose(fixture(),rest)
        with self.assertRaises(ValueError):connection(fixture()['frames'][0],fixture()['frames'][0],speed=1.)


class PhysicalAlignmentTests(unittest.TestCase):
    def test_real_mujoco_two_rest_poses_not_kinematic_overwrite(self):
        for delta in (0.,.12):
            rest=list(fixture()['frames'][0]);rest[0]+=delta;rest[7]+=delta
            artifact,_=compose(fixture(),rest)
            result=replay(artifact['frames'],DOMAINS[0])
            self.assertTrue(result['passed'],result)
            self.assertGreater(result['physics_steps'],3000)
            self.assertGreater(result['peak_actual_speed_rad_s'],0)
            self.assertEqual(result['contact_substeps'],0)
            self.assertFalse(result['model']['simulates_robot_balance_firmware'])

    def test_candidate_preserves_source_checkpoint_and_active_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels,source=build_library(root)
            before=manifest.read_bytes()
            registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root)
            snapshot=root/'rest.json';snapshot.write_text(json.dumps(rest_snapshot()))
            # One real physics domain here; production API uses all seven.
            with patch('onsite_alignment.DOMAINS',(DOMAINS[0],)):
                report=align_from_registry(registry,'HOIST_UP',snapshot,root/'candidate',allow_synthetic_fixture=True)
            self.assertTrue(report['passed'],report)
            self.assertTrue(report['test_fixture_only'])
            self.assertFalse(report['robot_execution_allowed'])
            self.assertEqual(manifest.read_bytes(),before)
            candidate_registry=LearnedArmRegistry(root/'candidate/aligned_library_candidate.json',labels_path=labels,workspace=root)
            binding,artifact=candidate_registry.load('HOIST_UP')
            self.assertEqual(artifact['provenance']['checkpoint_sha256'],source['motions'][0]['checkpoint_sha256'])
            self.assertEqual(artifact['provenance']['source_archive_sha256'],source['motions'][0]['source_archive_sha256'])
            self.assertFalse(artifact['alignment']['learned_frames_modified'])
            self.assertFalse(binding['hardware_verified'])
            with self.assertRaisesRegex(ValueError,'new empty output'):
                align_from_registry(registry,'HOIST_UP',snapshot,root/'candidate',allow_synthetic_fixture=True)

    def test_all_seven_physics_domains_are_run_and_failed_screen_exports_no_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels,_=build_library(root)
            registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root)
            rest=list(fixture()['frames'][0]);rest[0]+=.12;rest[7]+=.12
            snapshot=root/'rest.json';snapshot.write_text(json.dumps(rest_snapshot(rest)))
            report=align_from_registry(registry,'HOIST_UP',snapshot,root/'all_domains',allow_synthetic_fixture=True)
            self.assertEqual(len(report['domains']),7)
            self.assertTrue(report['passed'],report)
            self.assertTrue(all(item['physics_steps']>3000 for item in report['domains']))
            with patch('onsite_alignment.replay',return_value={'passed':False,'reason':'explicit injected failed screen'}):
                failed=align_from_registry(registry,'HOIST_UP',snapshot,root/'failed',allow_synthetic_fixture=True)
            self.assertFalse(failed['passed'])
            self.assertTrue((root/'failed/alignment_evaluation.json').is_file())
            self.assertFalse((root/'failed/aligned_candidate.json').exists())
            self.assertFalse((root/'failed/aligned_library_candidate.json').exists())


class NativeTenAlignmentTests(unittest.TestCase):
    def test_ten_snapshot_and_two_rest_poses_keep_learned_frames_in_native_model(self):
        q,info=validate_snapshot(ten_snapshot(),allow_synthetic_fixture=True)
        self.assertEqual(len(q),10);self.assertEqual(info['profile'],'g1_23_arms10')
        original=ten_fixture();before=deepcopy(original)
        for delta in (0.,.12):
            rest=original['frames'][0].copy();rest[0]+=delta;rest[5]+=delta
            artifact,alignment=compose(original,rest)
            start,count=alignment['learned_frame_start'],alignment['learned_frame_count']
            self.assertEqual(artifact['frames'][start:start+count],original['frames'])
            self.assertEqual(artifact['frames'][0],rest);self.assertEqual(artifact['frames'][-1],rest)
            result=replay(artifact['frames'],DOMAINS[0],profile_name='g1_23_arms10')
            self.assertTrue(result['passed'],result)
            self.assertTrue(result['model']['native_23dof_geometry_and_inertia'])
            self.assertEqual(result['model']['native_free_base_joint_count'],23)
            self.assertGreater(result['physics_steps'],3000)
        self.assertEqual(original,before)
        with self.assertRaises(ValueError):validate_snapshot(ten_snapshot())
        with self.assertRaises(ValueError):compose(original,fixture()['frames'][0])
        with self.assertRaises(ValueError):replay(original['frames'],DOMAINS[0])

    def test_ten_handoff_explicitly_routes_to_native_ten_module(self):
        with patch('arms10_handoff.run_handoff',return_value=({'passed_under_this_assumption':True},None)) as run:
            report=handoff_probes(ten_fixture())
        self.assertEqual(run.call_count,6)
        self.assertEqual(run.call_args.args[0].shape[1],10)
        self.assertEqual(len(run.call_args.kwargs['initial_offset']),10)
        self.assertFalse(report['hardware_handoff_validated'])
        self.assertFalse(report['robot_commands_sent'])

    def test_ten_registry_candidate_preserves_source_and_rejects_cross_profile_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels,source=build_library(root)
            artifact=ten_fixture();entry=source['motions'][0]
            report=json.loads((root/entry['evaluation_report_path']).read_text())
            report.update(profile=artifact['profile'],targets_sha256=targets_digest(artifact['frames']))
            report_raw=json.dumps(report).encode();(root/entry['evaluation_report_path']).write_bytes(report_raw)
            original=json.loads((root/entry['artifact_path']).read_text())
            artifact['provenance']=original['provenance'];artifact['evaluation']=original['evaluation']
            artifact['provenance']['evaluation_report_sha256']=hashlib.sha256(report_raw).hexdigest()
            artifact_raw=json.dumps(artifact).encode();(root/entry['artifact_path']).write_bytes(artifact_raw)
            entry.update(profile=artifact['profile'],artifact_sha256=hashlib.sha256(artifact_raw).hexdigest(),
                         evaluation_report_sha256=hashlib.sha256(report_raw).hexdigest())
            # Approval of a base library must not transfer to new connections.
            source.update(benchmark_only=False,onsite_trial_allowed=True,robot_execution_approved=True)
            manifest.write_text(json.dumps(source));before=manifest.read_bytes()
            label_data=json.loads(labels.read_text());label_data['labels_confirmed']=True
            labels.write_text(json.dumps(label_data))
            registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root,profile='g1_23_arms10')
            snapshot=root/'ten_rest.json';snapshot.write_text(json.dumps(ten_snapshot()))
            with patch('onsite_alignment.DOMAINS',(DOMAINS[0],)):
                result=align_from_registry(registry,'HOIST_UP',snapshot,root/'candidate10',allow_synthetic_fixture=True)
            self.assertTrue(result['passed'],result);self.assertEqual(result['profile'],'g1_23_arms10')
            self.assertFalse(result['robot_execution_allowed']);self.assertTrue(result['test_fixture_only'])
            candidate=LearnedArmRegistry(root/'candidate10/aligned_library_candidate.json',labels_path=labels,
                                        workspace=root,profile='g1_23_arms10')
            _,loaded=candidate.load('HOIST_UP')
            with self.assertRaisesRegex(Exception,'library_not_selected_for_onsite_trial'):
                candidate.load('HOIST_UP',require_label_confirmation=True)
            candidate_manifest=json.loads((root/'candidate10/aligned_library_candidate.json').read_text())
            self.assertTrue(candidate_manifest['benchmark_only'])
            self.assertFalse(candidate_manifest['onsite_trial_allowed'])
            self.assertFalse(candidate_manifest['robot_execution_approved'])
            self.assertEqual(loaded['provenance']['checkpoint_sha256'],entry['checkpoint_sha256'])
            self.assertEqual(loaded['provenance']['source_archive_sha256'],entry['source_archive_sha256'])
            self.assertEqual(manifest.read_bytes(),before)
            snapshot.write_text(json.dumps(rest_snapshot()))
            with self.assertRaisesRegex(ValueError,'profile differs'):
                align_from_registry(registry,'HOIST_UP',snapshot,root/'wrong_profile',allow_synthetic_fixture=True)


class BatchAlignmentTests(unittest.TestCase):
    def full_library(self,root):
        manifest,labels,library=build_library(root)
        original=library['motions'][0];motions=[];assignments={}
        for index,intent in enumerate(COMMAND_CATALOG):
            reference='explicit_fixture_'+str(index);assignments[reference]=intent
            report=json.loads((root/original['evaluation_report_path']).read_text())
            report['reference_id']=reference
            report_raw=json.dumps(report).encode();report_path=root/(reference+'_report.json');report_path.write_bytes(report_raw)
            artifact=json.loads((root/original['artifact_path']).read_text())
            artifact['provenance']['evaluation_report_sha256']=hashlib.sha256(report_raw).hexdigest()
            raw=json.dumps(artifact).encode();path=root/(reference+'_artifact.json');path.write_bytes(raw)
            entry=deepcopy(original);entry.update(reference_id=reference,artifact_path=path.name,
                artifact_sha256=hashlib.sha256(raw).hexdigest(),evaluation_report_path=report_path.name,
                evaluation_report_sha256=hashlib.sha256(report_raw).hexdigest())
            motions.append(entry)
        library['motions']=motions;manifest.write_text(json.dumps(library))
        labels.write_text(json.dumps({'labels':assignments,'labels_confirmed':False}))
        return manifest,labels

    def test_batch_all_seven_and_no_live_ready_even_with_simulated_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels=self.full_library(root)
            before=manifest.read_bytes();registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root)
            snapshot=root/'rest.json';snapshot.write_text(json.dumps(rest_snapshot()))
            # These injected results test batch gating, not physics validity.
            # Separate tests above exercise the actual seven physics domains.
            with patch('onsite_alignment.replay',return_value={'passed':True,'test_fixture_only':True}), \
                 patch('onsite_alignment.handoff_probes',return_value={'performed':True,'all_hypotheses_passed':False,'test_fixture_only':True}):
                suite=align_all(registry,snapshot,root/'batch',allow_synthetic_fixture=True)
            self.assertEqual(len(suite['entries']),7)
            self.assertTrue(suite['all_alignment_replays_passed'])
            self.assertFalse(suite['all_handoff_hypotheses_passed'])
            self.assertFalse(suite['live_ready']);self.assertFalse(suite['robot_execution_allowed'])
            combined=json.loads((root/'batch/aligned_library_candidate.json').read_text())
            self.assertEqual(len(combined['motions']),7)
            self.assertTrue(all('batch/' in row['artifact_path'] for row in combined['motions']))
            self.assertEqual(manifest.read_bytes(),before)

    def test_missing_one_or_more_signs_keeps_partial_report_without_combined_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels,_=build_library(root)
            registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root)
            snapshot=root/'rest.json';snapshot.write_text(json.dumps(rest_snapshot()))
            with patch('onsite_alignment.replay',return_value={'passed':True,'test_fixture_only':True}), \
                 patch('onsite_alignment.handoff_probes',return_value={'performed':True,'all_hypotheses_passed':True,'test_fixture_only':True}):
                suite=align_all(registry,snapshot,root/'partial',allow_synthetic_fixture=True)
            self.assertFalse(suite['all_alignment_replays_passed'])
            self.assertEqual(sum(row['passed'] for row in suite['entries']),1)
            self.assertTrue((root/'partial/alignment_suite.json').is_file())
            self.assertFalse((root/'partial/aligned_library_candidate.json').exists())


class PhysicsModelContractTests(unittest.TestCase):
    def test_missing_legacy14_model_is_rejected_except_explicit_synthetic_fixture(self):
        with self.assertRaisesRegex(ValueError,'Explicit collision-enabled physics_model'):
            select_physics_model(fixture())
        path,spec,origin=select_physics_model(fixture(),allow_legacy_fixture=True)
        self.assertIsNone(path);self.assertIsNone(spec)
        self.assertIn('synthetic',origin)
        with self.assertRaisesRegex(ValueError,'unknown legacy training'):
            select_physics_model(ten_fixture())

    def test_explicit_model_wrong_profile_hash_or_hand_mask_cannot_fall_back(self):
        spec=json.loads(NATIVE10_SPEC.read_text());base=ten_fixture()
        for mutation in ('profile','xml_sha','mesh_sha','hand_mask'):
            changed=deepcopy(spec)
            if mutation=='profile':changed['profile']=PROFILE
            elif mutation=='xml_sha':changed['sha256']='0'*64
            elif mutation=='mesh_sha':changed['mesh_manifest_sha256']='0'*64
            else:changed['rubber_hand_collision_enabled']=False
            value=deepcopy(base);value['physics_model']=changed
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                select_physics_model(value,allow_legacy_fixture=True)

    def test_native23_canonical_mesh_tree_keeps_physics_identical(self):
        from arms10_model import build_model
        base=ten_fixture();base['physics_model']=json.loads(NATIVE10_SPEC.read_text())
        path,spec,origin=select_physics_model(base)
        old,old_meta,_=build_model();new,new_meta,_=build_model(path)
        self.assertEqual(old_meta['source_model_sha256'],new_meta['source_model_sha256'])
        self.assertEqual(old_meta['mesh_sources'],new_meta['mesh_sources'])
        for name in ('body_mass','body_inertia','body_pos','body_quat','geom_pos','geom_quat',
                     'geom_contype','geom_conaffinity','mesh_vert','jnt_range','actuator_ctrlrange'):
            np.testing.assert_array_equal(getattr(old,name),getattr(new,name),err_msg=name)
        self.assertTrue(spec['rubber_hand_collision_enabled'])
        self.assertEqual(origin,'artifact_explicit_physics_model')

    def test_unknown_native10_legacy_provenance_is_not_auto_interpreted(self):
        import onsite_alignment as alignment
        base=ten_fixture();base['provenance']=deepcopy(alignment._NATIVE10_LEGACY_PROVENANCE)
        path,spec,origin=select_physics_model(base)
        self.assertEqual(spec['profile'],'g1_23_arms10');self.assertTrue(path.is_file())
        self.assertIn('unchanged_arms10_ppo_demo_v2',origin)
        for name in base['provenance']:
            bad=deepcopy(base);bad['provenance'][name]='0'*64
            with self.subTest(field=name),self.assertRaisesRegex(ValueError,'unknown legacy training'):
                select_physics_model(bad)

    def test_engine_loaded_code_hash_and_post_replay_recheck(self):
        import onsite_alignment as alignment
        evidence=engine_provenance(PROFILE)
        self.assertEqual(evidence['onsite_alignment_sha256'],hashlib.sha256(Path(alignment.__file__).read_bytes()).hexdigest())
        with patch.dict(alignment._CODE_SHA_AT_IMPORT,{'motion_training/onsite_alignment.py':'0'*64}):
            with self.assertRaisesRegex(ValueError,'source changed'):engine_provenance(PROFILE)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,labels,_=build_library(root)
            registry=LearnedArmRegistry(manifest,labels_path=labels,workspace=root)
            snapshot=root/'rest.json';snapshot.write_text(json.dumps(rest_snapshot()))
            with patch('onsite_alignment.replay',return_value={'passed':True}), \
                 patch('onsite_alignment.engine_provenance',side_effect=[evidence,dict(evidence,changed=True)]):
                with self.assertRaisesRegex(ValueError,'engine changed'):
                    align_from_registry(registry,'HOIST_UP',snapshot,root/'must_not_export',allow_synthetic_fixture=True)
            self.assertFalse((root/'must_not_export/aligned_candidate.json').exists())


if __name__=='__main__':unittest.main()
