"""Offline, measured-rest connections around unchanged physics-trained arms.

Reads a previously saved readonly snapshot. No network, SDK, mode changes, or
motion publication. Fixed-chest MuJoCo checks are experimental screens, not a
model of G1's balance controller or weight handoff. The selected profile uses
its own pinned native 29- or 23-DOF model, never a wrist-zero substitution.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gesture_lab'))
from learned_arm_contract import LowStateGuard,get_profile,validate_targets
from learned_arm_backend import validate_trajectory
from intent_commands import COMMAND_CATALOG
from physics_model_reference import resolve_physics_model

PROFILE='g1_29_arms14'
SUPPORTED_PROFILES=('g1_29_arms14','g1_23_arms10')
SAMPLE_FIELDS=('tick','mode_machine','mode_pr','motor_count','q','dq','tau_est','crc_valid')
DOMAINS=(
    {'name':'nominal','offset':0.,'gain':1.,'mass':1.},
    {'name':'pose_offset_seed_811','offset':.03,'gain':1.,'mass':1.},
    {'name':'pose_offset_seed_812','offset':.03,'gain':1.,'mass':1.},
    {'name':'mass_plus_10','offset':.01,'gain':1.,'mass':1.1},
    {'name':'mass_minus_10','offset':.01,'gain':1.,'mass':.9},
    {'name':'gain_plus_10','offset':.01,'gain':1.1,'mass':1.},
    {'name':'gain_minus_10','offset':.01,'gain':.9,'mass':1.},
)


def digest(raw):return hashlib.sha256(raw).hexdigest()
def targets_digest(rows):return digest(json.dumps(rows,separators=(',',':'),allow_nan=False).encode('utf8'))


# Bind the code actually loaded by this process, not just the code found later
# on disk. A mid-run update requires a fresh calibration process.
_CODE_FILES=(
    'motion_training/onsite_alignment.py','motion_training/physics_model_reference.py','motion_training/rev1_model.py',
    'motion_training/arms_model.py','motion_training/arms10_model.py',
    'motion_training/arms_handoff.py','motion_training/arms10_handoff.py',
    'motion_training/arms_replay.py','motion_training/arms10_replay.py',
    'motion_training/arms_evaluation.py','motion_training/arms10_evaluation.py',
    'motion_training/motion_contract.py','gesture_lab/learned_arm_contract.py',
    'gesture_lab/learned_arm_backend.py','gesture_lab/arm_clock.py')
_CODE_SHA_AT_IMPORT={name:digest((ROOT/name).read_bytes()) for name in _CODE_FILES}
NATIVE10_SPEC=ROOT/'motion_training/reference/native23_pinned/physics_model.json'
_NATIVE10_LEGACY_PROVENANCE={
    'checkpoint_sha256':'0eaa704109c89c6e598834f0fdb35ee66ec829712eb77b0a8d40acff8ec9134d',
    'training_config_sha256':'37d5ee77afd753a4834a58c39917c9438132d786b9d0f68024c2b1dfe5b5dee5',
    'dataset_sha256':'ff28def5a5fb15d5ed387e4e89b1b71fa674eea91216cdcec6aa338e727e4e8c'}


def engine_provenance(profile_name):
    if profile_name not in SUPPORTED_PROFILES:raise ValueError('Unsupported alignment engine profile')
    relevant=[name for name in _CODE_FILES if not (
        (profile_name==PROFILE and '/arms10_' in name) or
        (profile_name!=PROFILE and '/arms_' in name and '/arms10_' not in name))]
    for name in relevant:
        if digest((ROOT/name).read_bytes())!=_CODE_SHA_AT_IMPORT[name]:
            raise ValueError('Alignment engine source changed; restart the process: '+name)
    builder='motion_training/arms_model.py' if profile_name==PROFILE else 'motion_training/arms10_model.py'
    import mujoco
    return {'format':'g1_alignment_engine/v1','profile':profile_name,
        'onsite_alignment_sha256':_CODE_SHA_AT_IMPORT['motion_training/onsite_alignment.py'],
        'model_builder_path':builder,'model_builder_sha256':_CODE_SHA_AT_IMPORT[builder],
        'physics_model_resolver_sha256':_CODE_SHA_AT_IMPORT['motion_training/physics_model_reference.py'],
        'files':[{'path':name,'sha256':_CODE_SHA_AT_IMPORT[name]} for name in relevant],
        'mujoco_version':mujoco.__version__,'numpy_version':np.__version__}


def select_physics_model(base,*,allow_legacy_fixture=False):
    """Exact model reference, or narrowly pinned pre-reference native10 run.

    Old14's visual-only hand model is deliberately unavailable for live-rest
    alignment. Legacy fallback is solely for explicitly synthetic unit fixtures.
    """
    profile_name=base['profile'];spec=deepcopy(base.get('physics_model'))
    origin='artifact_explicit_physics_model'
    if spec is None and profile_name=='g1_23_arms10':
        provenance=base.get('provenance',{})
        if all(provenance.get(k)==v for k,v in _NATIVE10_LEGACY_PROVENANCE.items()):
            spec,_=load_json(NATIVE10_SPEC)
            origin='pinned_native23_model_for_unchanged_arms10_ppo_demo_v2'
        elif allow_legacy_fixture:
            spec,_=load_json(NATIVE10_SPEC);origin='explicit_synthetic_native23_fixture'
        else:raise ValueError('Native10 missing explicit physics model and unknown legacy training provenance')
    if spec is None:
        if allow_legacy_fixture:return None,None,'explicit_synthetic_legacy14_fixture'
        raise ValueError('Explicit collision-enabled physics_model required for native14 alignment')
    if spec.get('rubber_hand_collision_enabled') is not True:
        raise ValueError('Physics model must explicitly include rubber hand collision geometry')
    path=resolve_physics_model(spec,profile=profile_name)
    return path,spec,origin


def select_alignment_model(base,observation,*,physics_model_path=None,allow_legacy_fixture=False):
    """Explicit revision transfer; never infer a profile or rewrite learned frames."""
    original=select_physics_model(base,allow_legacy_fixture=allow_legacy_fixture)
    if physics_model_path is None:
        if not allow_legacy_fixture and observation['mode_machine'] in (4,5):
            raise ValueError('Machine Type 4/5 requires an explicitly selected revision-1 physics model')
        return original
    spec,_=load_json(physics_model_path,2*1024*1024)
    mode=4 if base['profile']=='g1_23_arms10' else 5
    if (spec.get('model_builder')!='rev1_model' or spec.get('model_revision')!='official_rev_1_0'
            or spec.get('applicable_mode_machine')!=[mode] or observation['mode_machine']!=mode
            or spec.get('rubber_hand_collision_enabled') is not True
            or spec.get('hardware_geometry_verified') is not False):
        raise ValueError('Explicit revision model does not match the measured Machine Type')
    path=resolve_physics_model(spec,profile=base['profile'])
    return path,spec,'explicit_revision_transfer_unchanged_learned_commands'


def load_json(path,limit=32*1024*1024):
    with Path(path).open('rb') as stream:raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('Input exceeds bounded size')
    def nonfinite(value):raise ValueError('Nonfinite JSON')
    value=json.loads(raw.decode('utf-8-sig'),parse_constant=nonfinite)
    if not isinstance(value,dict):raise ValueError('Expected JSON object')
    return value,digest(raw)


def validate_snapshot(value,*,allow_synthetic_fixture=False):
    if value.get('format')!='g1_arm_rest_snapshot/v1' or value.get('profile') not in SUPPORTED_PROFILES:
        raise ValueError('Explicit supported native G1 arm rest profile required')
    permitted={'live_lowstate_readonly'}
    if allow_synthetic_fixture:permitted.add('synthetic_fixture')
    if value.get('source') not in permitted:raise ValueError('Read-only measured rest source required')
    profile=get_profile(value['profile']);n_arm=len(profile.joint_names)
    if value.get('joint_names')!=list(profile.joint_names):raise ValueError('Rest joint order mismatch')
    if type(value.get('fsm_id')) is not int or value['fsm_id']!=501:raise ValueError('Borrowed-G1 FSM screening not satisfied')
    if not isinstance(value.get('session_id'),str) or not 1<=len(value['session_id'])<=128:
        raise ValueError('Rest capture session identity required')
    if not isinstance(value.get('captured_at_utc'),str) or not value['captured_at_utc']:
        raise ValueError('Capture timestamp required')
    samples=value.get('samples')
    if not isinstance(samples,list) or not 10<=len(samples)<=1000:raise ValueError('Need 10..1000 rest observations')
    guard=LowStateGuard(profile);positions=[];times=[]
    for sample in samples:
        if not isinstance(sample,dict):raise ValueError('Invalid rest observation')
        at=sample.get('received_at')
        if type(at) not in (int,float) or not math.isfinite(at) or at<0 or (times and at<=times[-1]):
            raise ValueError('Rest observations must have increasing PC monotonic timestamps')
        state={key:sample.get(key) for key in SAMPLE_FIELDS}
        if not guard.observe(state,at):raise ValueError('Repeated lowstate does not count as rest evidence')
        if state['mode_pr']!=0:raise ValueError('Unsupported parallel motor mode')
        q=validate_targets(profile,state['q'],margin=.015)
        for key,n,limit in (('dq',n_arm,.15),('imu_rpy',3,None),('imu_gyro',3,.3),('lower_body_dq',12,.2)):
            vector=sample.get(key)
            if not isinstance(vector,list) or len(vector)!=n or any(type(x) not in (int,float) or not math.isfinite(x) for x in vector):
                raise ValueError('Invalid or nonfinite rest '+key)
            if limit is not None and max(abs(x) for x in vector)>=limit:raise ValueError('Moving rest '+key)
        if max(abs(x) for x in sample['imu_rpy'][:2])>=.2:raise ValueError('Torso tilt exceeds screening bound')
        if any(abs(t)>=.9*lim for t,lim in zip(state['tau_est'],profile.torque_limits)):
            raise ValueError('Rest arm torque exceeds screening bound')
        positions.append(q);times.append(float(at))
    if times[-1]-times[0]<.3:raise ValueError('Need at least .3 seconds of stationary observations')
    if np.max(np.ptp(np.asarray(positions),axis=0))>.02:raise ValueError('Rest position is not stable')
    return list(positions[-1]),{'profile':profile.name,'source':value['source'],'session_id':value['session_id'],
        'captured_at_utc':value['captured_at_utc'],'mode_machine':guard.sample.mode_machine,
        'observations':len(samples),'observation_span_seconds':times[-1]-times[0],
        'position_spread_rad':float(np.max(np.ptp(np.asarray(positions),axis=0))),
        'snapshot_is_current_pose_authorization':False}


def connection(start,end,*,speed=.25,acceleration=.5,profile_name=PROFILE):
    """Rest-to-rest quintic. Reject inputs; never clip the source trajectory."""
    if profile_name not in SUPPORTED_PROFILES:raise ValueError('Unsupported native alignment profile')
    profile=get_profile(profile_name)
    a=np.asarray(validate_targets(profile,start,margin=.015));b=np.asarray(validate_targets(profile,end,margin=.015))
    if not 0<speed<=.25 or not 0<acceleration<=.5:raise ValueError('Connection rate exceeds bound')
    delta=float(np.max(abs(b-a)))
    duration=max(1.5,1.875*delta/speed,math.sqrt(5.773502692*delta/acceleration))
    intervals=math.ceil(duration*50)
    if intervals>3000:raise ValueError('Connection would take more than 60 seconds')
    t=np.linspace(0,1,intervals+1);blend=t**3*(10+t*(-15+6*t))
    rows=(a[None,:]+blend[:,None]*(b-a)[None,:]).tolist()
    rows[0]=a.tolist();rows[-1]=b.tolist()
    return rows


def compose(base,rest):
    profile,_=validate_trajectory(base)
    if profile.name not in SUPPORTED_PROFILES:raise ValueError('Unsupported native alignment profile')
    prefix=connection(rest,base['frames'][0],profile_name=profile.name)
    suffix=connection(base['frames'][-1],rest,profile_name=profile.name)
    rows=prefix+deepcopy(base['frames'])+suffix
    result=deepcopy(base);result['frames']=rows
    result['initial_pose']=deepcopy(rows[0]);result['final_pose']=deepcopy(rows[-1])
    validate_trajectory(result)
    retained=rows[len(prefix):len(prefix)+len(base['frames'])]
    if retained!=base['frames']:raise AssertionError('Learned frames changed')
    return result,{'learned_frame_start':len(prefix),'learned_frame_count':len(base['frames']),
        'learned_frames_sha256':targets_digest(base['frames']),
        'prefix_frame_count':len(prefix),'suffix_frame_count':len(suffix),
        'connection_method':'quintic_rest_to_rest_joint_targets_no_clipping',
        'connection_speed_bound_rad_s':.25,'connection_acceleration_bound_rad_s2':.5,
        'learned_frames_modified':False,'new_policy_training_performed':False}


def replay(rows,domain,*,seed=810,profile_name=PROFILE,model_path=None):
    """All contacts/speeds/limits measured at every real MuJoCo substep."""
    import mujoco
    if profile_name=='g1_29_arms14':
        from arms_model import build_model,named_indices
    elif profile_name=='g1_23_arms10':
        from arms10_model import build_model,named_indices
    else:raise ValueError('Unsupported native alignment profile')
    profile=get_profile(profile_name)
    if not isinstance(rows,list) or not rows:raise ValueError('Alignment rows required')
    for row in rows:validate_targets(profile,row,margin=.015)
    model,model_meta,_=build_model() if model_path is None else build_model(model_path)
    data=mujoco.MjData(model)
    jids,qids,vids,aids=named_indices(model)
    low,high=model.jnt_range[jids].T
    limits=np.max(abs(model.actuator_ctrlrange[aids]),axis=1)
    moving=np.flatnonzero(model.body_dofnum>0)
    model.body_mass[moving]*=domain['mass'];model.body_inertia[moving]*=domain['mass']
    mujoco.mj_setConst(model,data)
    rng=np.random.default_rng(seed);initial=np.asarray(rows[0])+rng.uniform(-domain['offset'],domain['offset'],len(profile.joint_names))
    if np.any(initial<low) or np.any(initial>high):return {'domain':domain,'passed':False,'reason':'perturbed_start_outside_limits'}
    data.qpos[qids]=initial;data.qvel[:]=0;mujoco.mj_forward(model,data)
    peak_speed=peak_acceleration=peak_torque=peak_error=depth=limit_error=0.
    contacts=0;pairs=set();warnings=0;steps=0;sum_squared=0.;last_velocity=data.qvel[vids].copy()
    # Hold the recorded rest before/after the composite trajectory. This is PD
    # dynamics at full arm authority, not a simulated firmware weight blend.
    commands=[rows[0]]*50+rows+[rows[-1]]*50
    for command in commands:
        target=np.asarray(command)
        for _ in range(10):
            torque=60*domain['gain']*(target-data.qpos[qids])-1.5*domain['gain']*data.qvel[vids]
            requested=float(np.max(abs(torque/limits)))
            data.ctrl[aids]=np.clip(torque,-limits,limits)
            mujoco.mj_step(model,data);steps+=1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                return {'domain':domain,'passed':False,'reason':'nonfinite_physics','physics_steps':steps}
            velocity=data.qvel[vids].copy()
            peak_speed=max(peak_speed,float(np.max(abs(velocity))))
            peak_acceleration=max(peak_acceleration,float(np.max(abs(velocity-last_velocity)))/.002)
            last_velocity=velocity
            peak_torque=max(peak_torque,requested)
            error=abs(target-data.qpos[qids]);peak_error=max(peak_error,float(np.max(error)))
            sum_squared+=float(np.mean(error**2))
            limit_error=max(limit_error,float(np.max(np.maximum(low-data.qpos[qids],data.qpos[qids]-high))))
            if data.ncon:contacts+=1
            for contact in data.contact[:data.ncon]:
                depth=max(depth,-float(contact.dist))
                pairs.add(' / '.join(sorted(model.body(int(model.geom_bodyid[g])).name for g in (contact.geom1,contact.geom2))))
            warnings=max(warnings,sum(int(w.number) for w in data.warning))
        if contacts or warnings or limit_error>1e-8 or peak_speed>=2 or peak_torque>=.9 or peak_error>=.2:
            break
    completed=steps==len(commands)*10
    final_error=float(np.max(abs(np.asarray(rows[-1])-data.qpos[qids])))
    result={'domain':domain,'completed':completed,'physics_steps':steps,'peak_actual_speed_rad_s':peak_speed,
        'peak_actual_acceleration_rad_s2':peak_acceleration,'peak_requested_torque_fraction':peak_torque,
        'peak_abs_error_rad':peak_error,'position_rmse_rad':math.sqrt(sum_squared/max(1,steps)),
        'final_rest_error_rad':final_error,'contact_substeps':contacts,'contact_pairs':sorted(pairs),
        'maximum_penetration_m':depth,'joint_limit_violation_rad':max(0.,limit_error),'numerical_warnings':warnings,
        'model':model_meta}
    result['passed']=bool(completed and not contacts and not warnings and limit_error<=1e-8
        and peak_speed<2 and peak_torque<.9 and peak_error<.2 and result['position_rmse_rad']<.06 and final_error<.12)
    return result


def handoff_probes(artifact,*,model_path=None):
    """Conditional torque-blend hypotheses; never a firmware pass verdict."""
    profile,_=validate_trajectory(artifact)
    if profile.name=='g1_29_arms14':
        from arms_handoff import run_handoff,CONTROLLER_SHA256
    elif profile.name=='g1_23_arms10':
        from arms10_handoff import run_handoff,CONTROLLER_SHA256
    else:raise ValueError('Unsupported native alignment profile')
    n=len(profile.joint_names)
    cases=[('normal',None,'hold_release_pose',np.zeros(n)),
           ('initial_positive',None,'hold_release_pose',np.full(n,.049)),
           ('initial_negative',None,'hold_release_pose',np.full(n,-.049)),
           ('cancel_hold',.5,'hold_release_pose',np.zeros(n)),
           ('cancel_return_measured_rest',.5,'return_to_neutral',np.zeros(n)),
           ('cancel_torque_off',.5,'torque_off',np.zeros(n))]
    episodes=[]
    for name,fraction,assumption,offset in cases:
        try:
            result,_=run_handoff(np.asarray(artifact['frames']),rest_assumption=assumption,
                initial_offset=offset,cancel_fraction=fraction,fade_seconds=None,model_path=model_path)
        except Exception as error:
            result={'passed_under_this_assumption':False,'error':type(error).__name__+': '+str(error)[:300]}
        result['case']=name;episodes.append(result)
    return {'performed':True,'controller_code_sha256':CONTROLLER_SHA256,'episodes':episodes,
        'all_hypotheses_passed':all(row['passed_under_this_assumption'] for row in episodes),
        'return_target_semantics':'artifact.frames[0], the measured-rest target, not original training neutral',
        'rest_target':deepcopy(artifact['frames'][0]),'firmware_weight_blending_known':False,
        'hardware_handoff_validated':False,'robot_commands_sent':False}


def align_from_registry(registry,intent,snapshot_path,output,*,allow_synthetic_fixture=False,include_handoff=False,physics_model_path=None):
    """Export separate candidates/reports; never changes the active manifest."""
    output=Path(output).resolve()
    if not output.is_relative_to(registry.workspace):raise ValueError('Candidate output must stay inside the registry workspace')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new empty output directory; old candidates are never reused')
    binding,base=registry.load(intent)
    profile_name=binding['profile']
    if profile_name not in SUPPORTED_PROFILES:raise ValueError('Unsupported native alignment profile')
    manifest,_=load_json(registry.manifest,2*1024*1024)
    matching=[entry for entry in manifest['motions'] if entry.get('reference_id')==binding['reference_id']
        and entry.get('profile')==profile_name and entry.get('artifact_sha256')==binding['artifact_sha256']]
    if len(matching)!=1:raise ValueError('Base manifest changed during alignment preparation')
    base_entry=deepcopy(matching[0])
    snapshot,snapshot_sha=load_json(snapshot_path,2*1024*1024)
    rest,observation=validate_snapshot(snapshot,allow_synthetic_fixture=allow_synthetic_fixture)
    if snapshot['profile']!=profile_name:raise ValueError('Measured rest profile differs from learned artifact')
    fixture=allow_synthetic_fixture and snapshot['source']=='synthetic_fixture'
    model_path,model_spec,model_origin=select_alignment_model(base,observation,
        physics_model_path=physics_model_path,allow_legacy_fixture=fixture)
    engine=engine_provenance(profile_name)
    artifact,alignment=compose(base,rest)
    if model_spec is not None:artifact['physics_model']=deepcopy(model_spec)
    alignment.update(base_artifact_sha256=binding['artifact_sha256'],rest_snapshot_sha256=snapshot_sha,
        rest_observation=observation,rest_target=rest,initial_pose_match_required_rad=.05)
    if physics_model_path is not None:
        alignment['model_transfer']={'explicit_selection':True,'target_mode_machine':observation['mode_machine'],
            'training_physics_model':select_physics_model(base,allow_legacy_fixture=fixture)[1],
            'target_physics_model':deepcopy(model_spec),'learned_frames_modified':False,
            'new_model_retraining_performed':False,'target_model_hardware_verified':False}
    artifact['alignment']=alignment
    results=[replay(artifact['frames'],domain,seed=810+i,profile_name=profile_name,model_path=model_path) for i,domain in enumerate(DOMAINS)]
    report={'format':'learned_arm_replay_evaluation/v1','profile':profile_name,'reference_id':binding['reference_id'],
        'targets_sha256':targets_digest(artifact['frames']),'passed':all(item['passed'] for item in results),
        'domains':results,'alignment':alignment,'fixed_chest':True,'controller':base['controller'],
        'hardware_verified':False,'robot_commands_sent':False,'robot_execution_allowed':False,
        'base_training_checkpoint_sha256':base['provenance']['checkpoint_sha256'],
        'physics_model':model_spec,'physics_model_resolution':model_origin,'engine_provenance':engine,
        'test_fixture_only':snapshot['source']=='synthetic_fixture',
        'limitations':['Fixed legs/chest do not reproduce G1 balance firmware.',
            'Weight handoff, cancellation, current pose and session identity need separate checks.',
            'Simulation criteria are project screening bounds, not manufacturer safety certification.',
            'The middle motion is unchanged learned output; only the measured-rest connections are new.']}
    report['handoff']=(handoff_probes(artifact,model_path=model_path) if include_handoff and report['passed'] else
        {'performed':False,'reason':'alignment_failed' if not report['passed'] else 'not_requested',
         'hardware_handoff_validated':False,'firmware_weight_blending_known':False})
    if registry.resolve(intent)!=binding:raise ValueError('Learned source binding changed during physics checks')
    if engine_provenance(profile_name)!=engine:raise ValueError('Alignment engine changed during physics checks')
    checked_path,checked_spec,checked_origin=select_alignment_model(base,observation,
        physics_model_path=physics_model_path,allow_legacy_fixture=fixture)
    if (checked_path,checked_spec,checked_origin)!=(model_path,model_spec,model_origin):
        raise ValueError('Physics model changed during alignment checks')
    report['physics_model_and_engine_unchanged']=True
    output.mkdir(parents=True,exist_ok=True)
    report_raw=(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
    (output/'alignment_evaluation.json').write_bytes(report_raw)
    if report['passed']:
        artifact['provenance']['base_evaluation_report_sha256']=artifact['provenance']['evaluation_report_sha256']
        artifact['provenance']['evaluation_report_sha256']=digest(report_raw)
        artifact['evaluation']={'physics_replay_passed':True,'fixed_chest_only':True,
            'test_fixture_only':report['test_fixture_only'],'hardware_verified':False}
        artifact['robot_execution_allowed']=False
        raw=(json.dumps(artifact,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
        (output/'aligned_candidate.json').write_bytes(raw)
        entry=deepcopy(base_entry)
        entry.update(artifact_path=str((output/'aligned_candidate.json').relative_to(registry.workspace)).replace('\\','/'),
            artifact_sha256=digest(raw),evaluation_report_path=str((output/'alignment_evaluation.json').relative_to(registry.workspace)).replace('\\','/'),
            evaluation_report_sha256=digest(report_raw))
        candidate=deepcopy(manifest)
        candidate['motions']=[entry if item==base_entry else item for item in candidate['motions']]
        candidate['alignment_candidate_only']=True
        candidate['robot_execution_allowed']=False
        candidate['robot_execution_approved']=False
        candidate['benchmark_only']=True
        candidate['onsite_trial_allowed']=False
        candidate['active_manifest_was_modified']=False
        (output/'aligned_library_candidate.json').write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return report


def align_all(registry,snapshot_path,output,*,allow_synthetic_fixture=False,physics_model_path=None):
    """One snapshot, all seven signs; failures cannot silently drop a sign."""
    output=Path(output).resolve()
    if not output.is_relative_to(registry.workspace):raise ValueError('Batch output must stay in workspace')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new empty output directory')
    snapshot,snapshot_sha=load_json(snapshot_path,2*1024*1024)
    validate_snapshot(snapshot,allow_synthetic_fixture=allow_synthetic_fixture)
    profile_name=snapshot['profile']
    suite_engine=engine_provenance(profile_name)
    if registry.profile!=profile_name:raise ValueError('Measured rest profile differs from registry')
    original,manifest_sha=load_json(registry.manifest,2*1024*1024)
    _,labels_sha=load_json(registry.labels_path,65536)
    model_selection_sha=load_json(physics_model_path,2*1024*1024)[1] if physics_model_path is not None else None
    output.mkdir(parents=True,exist_ok=True)
    entries=[];replacements={}
    for intent in COMMAND_CATALOG:
        record={'intent':intent,'passed':False}
        try:
            if load_json(snapshot_path,2*1024*1024)[1]!=snapshot_sha:raise ValueError('Rest snapshot changed during batch')
            if load_json(registry.manifest,2*1024*1024)[1]!=manifest_sha:raise ValueError('Base manifest changed during batch')
            if load_json(registry.labels_path,65536)[1]!=labels_sha:raise ValueError('Label mapping changed during batch')
            if physics_model_path is not None and load_json(physics_model_path,2*1024*1024)[1]!=model_selection_sha:
                raise ValueError('Explicit physics model selection changed during batch')
            report=align_from_registry(registry,intent,snapshot_path,output/intent.lower(),
                allow_synthetic_fixture=allow_synthetic_fixture,include_handoff=True,physics_model_path=physics_model_path)
            record.update(passed=report['passed'],reference_id=report['reference_id'],
                evaluation_report=str((output/intent.lower()/'alignment_evaluation.json').relative_to(registry.workspace)),
                handoff_all_hypotheses_passed=report['handoff'].get('all_hypotheses_passed',False),
                hardware_handoff_validated=False)
            if report['passed']:
                candidate,_=load_json(output/intent.lower()/'aligned_library_candidate.json',2*1024*1024)
                replacement=[m for m in candidate['motions'] if m.get('reference_id')==report['reference_id'] and m.get('profile')==profile_name]
                if len(replacement)!=1:raise ValueError('Candidate manifest identity mismatch')
                replacements[(report['reference_id'],profile_name)]=replacement[0]
        except Exception as error:
            record.update(passed=False,error=type(error).__name__+': '+str(error)[:300])
        entries.append(record)
        print(json.dumps({'alignment_intent':intent,'passed':record['passed'],
            'live_ready':False,'error':record.get('error')},ensure_ascii=False),flush=True)
    try:
        unchanged=(engine_provenance(profile_name)==suite_engine and load_json(registry.manifest,2*1024*1024)[1]==manifest_sha
            and load_json(registry.labels_path,65536)[1]==labels_sha and load_json(snapshot_path,2*1024*1024)[1]==snapshot_sha
            and (physics_model_path is None or load_json(physics_model_path,2*1024*1024)[1]==model_selection_sha))
    except (OSError,ValueError):unchanged=False
    passed=bool(len(entries)==7 and all(row['passed'] for row in entries) and unchanged)
    suite={'format':'g1_onsite_alignment_suite/v1','profile':profile_name,'entries':entries,
        'expected_intents':list(COMMAND_CATALOG),'all_alignment_replays_passed':passed,
        'all_handoff_hypotheses_passed':all(row.get('handoff_all_hypotheses_passed',False) for row in entries),
        'input_snapshot_sha256':snapshot_sha,'input_manifest_sha256':manifest_sha,'input_labels_sha256':labels_sha,
        'engine_provenance':suite_engine,'explicit_physics_model_selection_sha256':model_selection_sha,
        'inputs_unchanged':unchanged,'live_ready':False,'robot_execution_allowed':False,
        'hardware_handoff_validated':False,'robot_commands_sent':False,
        'active_manifest_was_modified':False,'test_fixture_only':snapshot['source']=='synthetic_fixture',
        'scope':'Fixed-chest PD replay and hypothetical firmware handoff probes. Onsite pose and firmware checks remain separate.'}
    if passed:
        combined=deepcopy(original)
        combined['motions']=[replacements.get((row.get('reference_id'),row.get('profile')),row) for row in original['motions']]
        combined.update(alignment_candidate_only=True,robot_execution_allowed=False,live_ready=False,
            robot_execution_approved=False,benchmark_only=True,onsite_trial_allowed=False,
            active_manifest_was_modified=False,requires_firmware_handoff_review=True)
        (output/'aligned_library_candidate.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (output/'alignment_suite.json').write_text(json.dumps(suite,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return suite


if __name__=='__main__':
    from learned_arm_registry import LearnedArmRegistry
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--profile',choices=SUPPORTED_PROFILES,default=PROFILE)
    selection=parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--intent');selection.add_argument('--all',action='store_true')
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--physics-model',type=Path,help='Explicit hash-bound revision-1 model; must match measured Machine Type 4/5')
    args=parser.parse_args()
    registry=LearnedArmRegistry(args.manifest,labels_path=args.labels,profile=args.profile)
    if args.all:
        result=align_all(registry,args.snapshot,args.output,physics_model_path=args.physics_model)
        passed=result['all_alignment_replays_passed'];name='alignment_suite.json'
    else:
        result=align_from_registry(registry,args.intent,args.snapshot,args.output,include_handoff=True,physics_model_path=args.physics_model)
        passed=result['passed'];name='alignment_evaluation.json'
    print(json.dumps({'physics_replay_passed':passed,'live_ready':False,'robot_execution_allowed':False,'report':str(args.output/name)}))
    raise SystemExit(0 if passed else 2)
