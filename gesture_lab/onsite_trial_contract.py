"""Local evidence checks for supervised trials, never a hardware approval.

The caller supplies hash-and-parse-once readers. These checks cannot verify
that a person entered truthful labels or that G1's firmware handoff is safe.
"""
import hashlib
import json
from pathlib import Path
import sys

from custom_motion_registry import RegistryError
from learned_arm_backend import FADE_SECONDS
from machine_profile_check import require_machine_profile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motion_training'))
from physics_model_reference import resolve_physics_model


def verify_physics_evidence(registry,artifact,report,suite):
    engine=report.get('engine_provenance')
    prefix='arms' if registry.profile=='g1_29_arms14' else 'arms10'
    expected={'motion_training/onsite_alignment.py','motion_training/physics_model_reference.py','motion_training/rev1_model.py',
        'motion_training/motion_contract.py','gesture_lab/learned_arm_contract.py',
        'gesture_lab/learned_arm_backend.py','gesture_lab/arm_clock.py',
        *(f'motion_training/{prefix}_{name}.py' for name in ('model','handoff','replay','evaluation'))}
    if (not isinstance(engine,dict) or engine.get('format')!='g1_alignment_engine/v1'
            or engine.get('profile')!=registry.profile or suite.get('engine_provenance')!=engine
            or report.get('physics_model_and_engine_unchanged') is not True):
        raise RegistryError('onsite_physics_engine_missing')
    files=engine.get('files')
    if (not isinstance(files,list) or len(files)!=len(expected)
            or any(not isinstance(row,dict) for row in files)
            or {row.get('path') for row in files}!=expected):
        raise RegistryError('onsite_physics_engine_files_incomplete')
    for row in files:registry._file(row['path'],row.get('sha256'))
    model=artifact.get('physics_model')
    if (not isinstance(model,dict) or model!=report.get('physics_model')
            or model.get('rubber_hand_collision_enabled') is not True
            or model.get('hardware_geometry_verified') is not False):
        raise RegistryError('onsite_physics_model_mismatch')
    try:resolve_physics_model(model,profile=registry.profile,root=registry.workspace)
    except (ValueError,OSError,KeyError,TypeError) as error:
        raise RegistryError('onsite_physics_assets_changed') from error


def targets_sha(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def verify_trial(registry,manifest,entry,artifact,report,labels_raw):
    selection=manifest.get('trial_selection')
    if (not isinstance(selection,dict) or selection.get('format')!='g1_supervised_trial_selection/v1'
            or selection.get('profile')!=registry.profile or selection.get('supervised_trial_only') is not True
            or selection.get('hardware_verified') is not False):
        raise RegistryError('onsite_trial_selection_missing')
    if hashlib.sha256(labels_raw).hexdigest()!=selection.get('labels_sha256'):
        raise RegistryError('onsite_labels_changed')
    _,suite=registry._hashed_object(selection.get('alignment_suite_path'),selection.get('alignment_suite_sha256'))
    if (suite.get('format')!='g1_onsite_alignment_suite/v1' or suite.get('profile')!=registry.profile
            or suite.get('all_alignment_replays_passed') is not True or suite.get('inputs_unchanged') is not True
            or suite.get('test_fixture_only') is not False
            or suite.get('input_labels_sha256')!=selection.get('labels_sha256')):
        raise RegistryError('onsite_alignment_suite_invalid')
    snapshot_path,snapshot=registry._hashed_object(selection.get('rest_snapshot_path'),selection.get('rest_snapshot_sha256'))
    if (suite.get('input_snapshot_sha256')!=selection.get('rest_snapshot_sha256')
            or snapshot.get('format')!='g1_arm_rest_snapshot/v1' or snapshot.get('source')!='live_lowstate_readonly'
            or snapshot.get('profile')!=registry.profile or snapshot.get('motion_commands_sent') is not False
            or snapshot.get('arm_publisher_created') is not False):
        raise RegistryError('onsite_measured_rest_invalid')
    _,base_manifest=registry._hashed_object(selection.get('base_manifest_path'),selection.get('base_manifest_sha256'))
    if suite.get('input_manifest_sha256')!=selection.get('base_manifest_sha256'):
        raise RegistryError('onsite_base_manifest_changed')
    references=[row for row in base_manifest.get('motions',[]) if isinstance(row,dict)
        and row.get('reference_id')==entry['reference_id'] and row.get('profile')==registry.profile]
    evidence=[row for row in suite.get('entries',[]) if isinstance(row,dict)
        and row.get('reference_id')==entry['reference_id']]
    if len(references)!=1 or len(evidence)!=1 or evidence[0].get('passed') is not True:
        raise RegistryError('onsite_alignment_identity_mismatch')
    # The suite uses native Path strings, while manifests store POSIX paths.
    # Permit only separator spelling differences; all file hashes and workspace
    # containment checks still apply to the referenced report.
    evidence_path=evidence[0].get('evaluation_report')
    if (not isinstance(evidence_path,str) or
            evidence_path.replace('\\','/')!=entry['evaluation_report_path'].replace('\\','/')):
        raise RegistryError('onsite_alignment_report_mismatch')
    base_entry=references[0]
    _,base=registry._hashed_object(base_entry.get('artifact_path'),base_entry.get('artifact_sha256'))
    for key in ('source_archive_sha256','checkpoint_sha256'):
        if entry.get(key)!=base_entry.get(key):raise RegistryError('onsite_training_provenance_changed')
    alignment=artifact.get('alignment')
    if not isinstance(alignment,dict) or alignment!=report.get('alignment'):
        raise RegistryError('onsite_alignment_metadata_mismatch')
    start,count=alignment.get('learned_frame_start'),alignment.get('learned_frame_count')
    if (type(start) is not int or type(count) is not int or start<1 or count<2
            or start+count>=len(artifact['frames'])
            or alignment.get('learned_frames_modified') is not False
            or alignment.get('base_artifact_sha256')!=base_entry.get('artifact_sha256')
            or alignment.get('rest_snapshot_sha256')!=selection.get('rest_snapshot_sha256')):
        raise RegistryError('onsite_learned_segment_invalid')
    middle=artifact['frames'][start:start+count]
    if (middle!=base.get('frames') or targets_sha(middle)!=alignment.get('learned_frames_sha256')):
        raise RegistryError('onsite_learned_segment_changed')
    observation=alignment.get('rest_observation',{})
    samples=snapshot.get('samples')
    if (observation.get('source')!='live_lowstate_readonly'
            or observation.get('session_id')!=snapshot.get('session_id')
            or not isinstance(samples,list) or len(samples)<10
            or type(observation.get('mode_machine')) is not int
            or samples[-1].get('mode_machine')!=observation['mode_machine']
            or artifact['frames'][0]!=samples[-1].get('q')
            or artifact['frames'][-1]!=samples[-1].get('q')):
        raise RegistryError('onsite_rest_binding_mismatch')
    require_machine_profile(registry.profile,observation['mode_machine'])
    # DOF compatibility alone does not establish a matching physics model.
    # The old 1/2/3 and explicit revision transfers 4/5 are the prepared scope.
    # Reject newer variants even if a caller bypassed the preparation helper.
    if observation['mode_machine'] not in (1,2,3,4,5):
        raise RegistryError('onsite_machine_model_not_evaluated')
    model=artifact.get('physics_model',{})
    if model.get('model_revision')=='official_rev_1_0':
        expected_mode=4 if registry.profile=='g1_23_arms10' else 5
        transfer=alignment.get('model_transfer',{})
        if (model.get('applicable_mode_machine')!=[expected_mode] or observation['mode_machine']!=expected_mode
                or model.get('model_builder')!='rev1_model' or transfer.get('explicit_selection') is not True
                or transfer.get('target_mode_machine')!=expected_mode or transfer.get('target_physics_model')!=model
                or transfer.get('learned_frames_modified') is not False
                or transfer.get('new_model_retraining_performed') is not False):
            raise RegistryError('onsite_revision_transfer_mismatch')
    elif observation['mode_machine'] in (4,5):
        raise RegistryError('onsite_revision_model_required')
    handoff=report.get('handoff',{})
    if (report.get('test_fixture_only') is not False
            or artifact.get('evaluation',{}).get('test_fixture_only') is not False
            or handoff.get('performed') is not True or not isinstance(handoff.get('episodes'),list)
            or len(handoff['episodes'])<6):
        raise RegistryError('onsite_trial_evidence_incomplete')
    current_controller_sha=hashlib.sha256(Path(__file__).with_name('learned_arm_backend.py').read_bytes()).hexdigest()
    if handoff.get('controller_code_sha256')!=current_controller_sha:
        raise RegistryError('onsite_handoff_controller_changed')
    required={'normal','initial_positive','initial_negative','cancel_hold',
              'cancel_return_measured_rest','cancel_torque_off'}
    episodes=handoff['episodes']
    if (len(episodes)!=len(required) or any(not isinstance(row,dict) for row in episodes)
            or {row.get('case') for row in episodes}!=required):
        raise RegistryError('onsite_handoff_cases_incomplete')
    for row in episodes:
        if row.get('production_controller_timing') is not True or row.get('fade_seconds')!=FADE_SECONDS:
            raise RegistryError('onsite_handoff_timing_mismatch')
        if row['case']!='cancel_torque_off' and row.get('passed_under_this_assumption') is not True:
            raise RegistryError('onsite_supported_handoff_failed')
        if type(row.get('passed_under_this_assumption')) is not bool:
            raise RegistryError('onsite_handoff_case_invalid')
    verify_physics_evidence(registry,artifact,report,suite)
    return {'rest_mode_machine':observation['mode_machine'],'rest_snapshot_sha256':selection['rest_snapshot_sha256'],
        'trial_selection_only':True,'firmware_handoff_validated':False,
        'handoff_all_hypotheses_passed':handoff.get('all_hypotheses_passed') is True}
