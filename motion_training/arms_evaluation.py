"""Offline evaluation of learned arm targets against MuJoCo dynamics."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from arms_env import G1ArmsEnv
from arms_model import ARM_NAMES


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def targets_digest(frames):
    return hashlib.sha256(json.dumps(frames,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def evaluate(model,dataset_dir,*,full=False,seed=84001,save_rollouts=None,
             initial_noise=0.,gain_scale=1.,mass_scale=1.,disturbance_scale=1.):
    env=G1ArmsEnv(dataset_dir,horizon=20000 if full else 400,training=False,
                  gain_scale=gain_scale,mass_scale=mass_scale,disturbance_scale=disturbance_scale)
    records=[]
    if save_rollouts is not None:Path(save_rollouts).mkdir(parents=True,exist_ok=True)
    try:
        for index,clip in enumerate(env.dataset['clips']):
            n=len(env.clips[index]);start=0 if full else max(0,(n-401)//2)
            obs,_=env.reset(seed=seed+index,options={'clip_index':index,'start_frame':start,'initial_noise':initial_noise})
            targets=[env.last_command.copy()];actual=[env.data.qpos[env.qids].copy()]
            actual_velocity=[env.data.qvel[env.vids].copy()];actual_acceleration=[env.data.qacc[env.vids].copy()]
            target_errors=[];rewards=[];infos=[];joint_peak=np.zeros(14);pairs=set()
            terminated=truncated=False
            while not (terminated or truncated):
                action=np.zeros(14,dtype=np.float32) if model is None else model.predict(obs,deterministic=True)[0]
                obs,reward,terminated,truncated,info=env.step(action)
                targets.append(env.last_command.copy());actual.append(env.data.qpos[env.qids].copy())
                actual_velocity.append(env.data.qvel[env.vids].copy());actual_acceleration.append(env.data.qacc[env.vids].copy())
                target_errors.append(float(np.sqrt(np.mean((env.last_command-env.data.qpos[env.qids])**2))))
                joint_peak=np.maximum(joint_peak,abs(env.target()-env.data.qpos[env.qids]))
                infos.append(info);rewards.append(reward);pairs.update(info['contact_pairs'])
            rows=np.array(targets);dq=np.diff(rows,axis=0)*50;ddq=np.diff(np.vstack([np.zeros((1,14)),dq,np.zeros((1,14))]),axis=0)*50
            record={'id':clip['id'],'start_frame':start,'steps':len(infos),'frames':len(rows),
                'completed':bool(truncated and not terminated),'terminated_early':bool(terminated),
                'position_rmse_rad':float(np.sqrt(np.mean([v['position_rmse_rad']**2 for v in infos]))),
                'target_tracking_rmse_rad':float(np.sqrt(np.mean(np.square(target_errors)))),
                'mean_reward':float(np.mean(rewards)),
                'peak_joint_errors_rad':dict(zip(ARM_NAMES,joint_peak.tolist())),
                'contact_pairs':sorted(pairs),'contact_substeps':sum(v['contact_substeps'] for v in infos),
                'physics_steps':len(infos)*10,'initial_target':rows[0].tolist(),'final_target':rows[-1].tolist(),
                'endpoint_return_error_rad':float(np.max(abs(rows[-1]-rows[0]))),
                'peak_target_speed_rad_s':float(np.max(abs(dq))),
                'peak_target_acceleration_rad_s2':float(np.max(abs(ddq)))}
            for key in ('peak_abs_error_rad','peak_actual_speed_rad_s','peak_actual_acceleration_rad_s2',
                        'peak_command_speed_rad_s','peak_command_acceleration_rad_s2','peak_torque_fraction',
                        'maximum_penetration_m','joint_limit_violation_rad','numerical_warnings'):
                record[key]=max(v[key] for v in infos)
            if save_rollouts is not None:
                target_path=Path(save_rollouts)/(clip['id']+'.npz')
                np.savez_compressed(target_path,commands=rows,actual_q=np.array(actual),
                    actual_dq=np.array(actual_velocity),actual_ddq=np.array(actual_acceleration),
                    reference=env.clips[index][start:start+len(rows)],
                    source_phase=env.source_phases[index][start:start+len(rows)])
                record.update(rollout_file=target_path.name,rollout_sha256=digest(target_path),targets_sha256=targets_digest(rows.tolist()))
            records.append(record)
    finally:env.close()
    count=sum(v['steps'] for v in records)
    rmse=float(np.sqrt(sum(v['position_rmse_rad']**2*v['steps'] for v in records)/count))
    completed=all(v['completed'] for v in records)
    passed=completed and all(v['numerical_warnings']==0 and v['contact_substeps']==0 and
        v['joint_limit_violation_rad']<=1e-8 and v['peak_abs_error_rad']<.2 and
        v['peak_torque_fraction']<.9 and v['peak_actual_speed_rad_s']<2. for v in records) and rmse<.06
    return {'format':'g1_arms14_physics_evaluation/v1','controller':'zero_residual_PD' if model is None else 'deterministic_PPO_residual_PD',
        'reference_scope':'full_conditioned_clips' if full else 'central_400_steps_per_clip',
        'episodes':records,'environment_steps':count,'physics_steps':count*10,
        'position_rmse_rad':rmse,'position_rmse_deg':float(np.degrees(rmse)),
        'all_clips_completed':completed,'criterion_passed':passed,'seed':seed,
        'mean_reward':sum(v['mean_reward']*v['steps'] for v in records)/count,
        'test_domain':{'initial_noise_rad':initial_noise,'gain_scale':gain_scale,'mass_scale':mass_scale,'disturbance_scale':disturbance_scale},
        'criterion':'Fixed chest only: all complete, zero contacts/warnings/joint violations, peak reference error < .2 rad, RMS < .06 rad, torque <90%, actual speed <2 rad/s. Not a hardware criterion.',
        'held_out_recordings':False,'firmware_balance_simulated':False,'robot_commands_sent':False,'robot_execution_allowed':False}


def checkpoint_score(report):
    """Failed or contacting short rollouts can never outrank completed ones."""
    episodes=report['episodes']
    failures=sum(not v['completed'] or v['numerical_warnings']>0 or v['joint_limit_violation_rad']>1e-8 for v in episodes)
    contacting=sum(v['contact_substeps']>0 for v in episodes)
    peak=max(v['peak_abs_error_rad'] for v in episodes)
    return (failures,contacting,0 if peak<.2 else 1,report['position_rmse_rad'])
