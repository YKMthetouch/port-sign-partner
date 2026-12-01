# Native23 variant, source arms_replay.py SHA256 f8f71e88a9373d7bd6fe266af11e960d76a9c5b998860f3347252c7f51899345
"""Re-run baked PPO desired targets in fresh physical episodes, without policy.

All limits are experimental screening criteria. A fixed-chest replay cannot
prove the behaviour of a free-standing robot or an unknown balance controller.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from arms10_env import G1Arms10Env
from arms10_evaluation import digest,targets_digest
from arms10_model import ROOT,ARM_NAMES

DOMAINS=(
    {'name':'nominal_independent_seed','initial_noise':0.,'gain_scale':1.,'mass_scale':1.,'disturbance_scale':1.},
    {'name':'initial_offset_005','initial_noise':.05,'gain_scale':1.,'mass_scale':1.,'disturbance_scale':1.},
    {'name':'mass_plus_10_percent','initial_noise':.01,'gain_scale':1.,'mass_scale':1.1,'disturbance_scale':2.},
    {'name':'mass_minus_10_percent','initial_noise':.01,'gain_scale':1.,'mass_scale':.9,'disturbance_scale':2.},
    {'name':'gain_minus_10_percent','initial_noise':.01,'gain_scale':.9,'mass_scale':1.,'disturbance_scale':2.},
    {'name':'gain_plus_10_percent','initial_noise':.01,'gain_scale':1.1,'mass_scale':1.,'disturbance_scale':2.},
    {'name':'fixed_24ms_target_hold','initial_noise':.01,'gain_scale':1.,'mass_scale':1.,'disturbance_scale':1.,'hold_substeps':12},
    {'name':'seeded_20_to_24ms_hold_jitter','initial_noise':.01,'gain_scale':1.,'mass_scale':1.,'disturbance_scale':1.,'hold_substeps':'jitter'},
)


def validate_command_rows(commands,profile='g1_23_arms10'):
    sys.path.insert(0,str(ROOT/'gesture_lab'))
    from learned_arm_backend import validate_trajectory
    artifact={'format':'learned_arm_motion/v1','profile':profile,'joint_names':list(ARM_NAMES),
        'fps':50,'frames':np.asarray(commands).tolist(),'controller':{'kp':60,'kd':1.5,'dq':0,'tau':0}}
    validate_trajectory(artifact)
    return artifact


def replay_episode(env,index,commands,*,seed=190001,initial_noise=0.,hold_substeps=10):
    if hold_substeps not in (10,11,12,'jitter'):raise ValueError('Unsupported target hold timing')
    env.reset(seed=seed,options={'clip_index':index,'start_frame':0,'initial_noise':initial_noise})
    # A position perturbation changes physical state, not the prevalidated
    # command history. This probe does not substitute for acquisition testing.
    env.limiter.reset(commands[0]);infos=[];actual=[env.data.qpos[env.qids].copy()]
    pairs=set();terminated=truncated=False;per_joint=np.zeros(10);periods=[];rng=np.random.default_rng(seed+911)
    for command in commands[1:]:
        env.substeps=int(rng.choice([10,11,12])) if hold_substeps=='jitter' else hold_substeps
        periods.append(env.substeps*env.model.opt.timestep)
        _,_,terminated,truncated,info=env.step_command(command);infos.append(info)
        actual.append(env.data.qpos[env.qids].copy());pairs.update(info['contact_pairs'])
        per_joint=np.maximum(per_joint,abs(command-env.data.qpos[env.qids]))
        if terminated:break
    result={'completed':len(infos)==len(commands)-1 and not terminated,
        'frames_completed':len(actual),'physics_steps':env.physics_step_count,'physical_elapsed_seconds':float(env.data.time),
        'position_rmse_rad':float(np.sqrt(np.mean([v['position_rmse_rad']**2 for v in infos]))),
        'per_joint_peak_command_tracking_error_rad':dict(zip(ARM_NAMES,per_joint.tolist())),
        'contact_substeps':sum(v['contact_substeps'] for v in infos),'contact_pairs':sorted(pairs),
        'final_neutral_tracking_error_rad':float(np.max(abs(commands[-1]-actual[-1])))}
    for key in ('peak_abs_error_rad','peak_actual_speed_rad_s','peak_actual_acceleration_rad_s2',
                'peak_command_speed_rad_s','peak_command_acceleration_rad_s2','peak_torque_fraction',
                'maximum_penetration_m','joint_limit_violation_rad','numerical_warnings'):
        result[key]=max(v[key] for v in infos)
    periods=np.array(periods);velocities=np.diff(commands[:len(periods)+1],axis=0)/periods[:,None]
    denominators=np.r_[periods[0],.5*(periods[1:]+periods[:-1])]
    accelerations=np.diff(np.vstack([np.zeros((1,10)),velocities]),axis=0)/denominators[:,None]
    result.update(target_hold_milliseconds_range=[float(1000*np.min(periods)),float(1000*np.max(periods))],
        target_velocity_with_actual_period_rad_s=float(np.max(abs(velocities))),
        target_finite_difference_acceleration_with_actual_period_rad_s2=float(np.max(abs(accelerations))),
        target_timing_note='Artifact .5rad/s and 1rad/s^2 bounds use nominal 50Hz; nonuniform-period finite differences are reported separately, not silently treated as identical.')
    result['passed']=bool(result['completed'] and result['contact_substeps']==0 and result['numerical_warnings']==0
        and result['joint_limit_violation_rad']<=1e-8 and result['peak_torque_fraction']<.9
        and result['peak_actual_speed_rad_s']<2. and result['peak_abs_error_rad']<.2
        and result['position_rmse_rad']<.06 and result['final_neutral_tracking_error_rad']<.12)
    return result,np.array(actual)


def evaluate_replay(dataset_dir,run,output):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source_evaluation=json.loads((run/'evaluation.json').read_text(encoding='utf8'))
    if source_evaluation.get('training_performed') is not True or source_evaluation.get('parameters_changed') is not True:
        raise ValueError('An actual learned checkpoint and changed parameters are required')
    if source_evaluation.get('checkpoint_sha256')!=digest(run/'policy_best.zip'):raise ValueError('Checkpoint mismatch')
    probe=G1Arms10Env(dataset_dir);dataset=probe.dataset;probe.close();commands=[];records=[]
    for clip in dataset['clips']:
        path=run/'rollouts'/(clip['id']+'.npz')
        with np.load(path,allow_pickle=False) as archive:rows=np.array(archive['commands'])
        if rows.shape!=(clip['frames'],10):raise ValueError('Incomplete learned output')
        validate_command_rows(rows);commands.append(rows)
        records.append({'reference_id':clip['id'],'targets_sha256':targets_digest(rows.tolist()),
            'learned_rollout_sha256':digest(path),'source_archive_sha256':clip['source_archive_sha256'],'domains':[]})
    for domain_index,domain in enumerate(DOMAINS):
        params={k:v for k,v in domain.items() if k not in ('name','initial_noise','hold_substeps')}
        env=G1Arms10Env(dataset_dir,horizon=20000,training=False,**params)
        try:
            for index,(record,rows) in enumerate(zip(records,commands)):
                metrics,actual=replay_episode(env,index,rows,seed=190001+domain_index*100+index,initial_noise=domain['initial_noise'],
                    hold_substeps=domain.get('hold_substeps',10))
                metrics['domain']=domain;record['domains'].append(metrics)
                if domain_index==0:np.savez_compressed(output/(record['reference_id']+'_nominal.npz'),actual_q=actual,commands=rows)
                print(json.dumps({'id':record['reference_id'],'domain':domain['name'],'passed':metrics['passed'],
                    'peak_error_deg':float(np.degrees(metrics['peak_abs_error_rad'])),'contacts':metrics['contact_substeps']}),flush=True)
        finally:env.close()
    for record in records:record['passed']=all(v['passed'] for v in record['domains'])
    report={'format':'g1_arms10_baked_replay_suite/v1','training_run_id':run.name,'checkpoint_sha256':digest(run/'policy_best.zip'),
        'dataset_sha256':digest(Path(dataset_dir)/'dataset.json'),'training_evaluation_sha256':digest(run/'evaluation.json'),
        'all_clips_passed':all(v['passed'] for v in records),'clips':records,
        'controller':{'kp':60,'kd':1.5,'dq':0,'tau':0},'replay_policy_inference':False,
        'fixed_chest':True,'firmware_balance_simulated':False,'hardware_verified':False,'robot_commands_sent':False,
        'limitations':['Initial physical perturbation is not the controller acquisition sequence.',
            'Mass and gain multipliers are sensitivity probes, not measured robot identification.',
            'Free-base balance, weight handoff and cancellation require separate reports.']}
    (output/'replay_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();evaluate_replay(args.dataset,args.run,args.output)
