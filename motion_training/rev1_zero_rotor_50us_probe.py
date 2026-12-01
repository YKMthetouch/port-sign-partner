"""Converged-timestep sensitivity with omitted (zero) rotor parameters.

The official ROS body model is used without adding rotor inertia/friction.
This is an alternate unknown-motor hypothesis, never a claim of robot physics.
"""
from pathlib import Path
import argparse
import importlib
import json
import time
import numpy as np
from rev1_transfer_probe import install_revision_model,sha
from physics_model_reference import resolve_physics_model
from arms_model import ROOT

def run(profile,source_run,spec_path,output):
    source_run=Path(source_run).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    spec=json.loads(Path(spec_path).read_bytes());model_path=resolve_physics_model(spec,profile=profile)
    if spec.get('motor_dynamics') is not None:raise ValueError('Probe requires no added rotor parameters')
    config=json.loads((source_run/'config.json').read_bytes());dataset_dir=Path(config['dataset_path'])
    prefix='arms10' if '23' in profile else 'arms'
    module=importlib.import_module(prefix+'_env');replay=importlib.import_module(prefix+'_replay')
    cls=module.G1Arms10Env if prefix=='arms10' else module.G1ArmsEnv
    env=cls(dataset_dir,horizon=20000,training=False);domain=replay.DOMAINS[0]
    install_revision_model(env,model_path,profile,domain);env.model.opt.timestep=.00005;env.substeps=400
    started=time.perf_counter();results=[]
    try:
        for index,clip in enumerate(env.dataset['clips']):
            path=source_run/'rollouts'/(clip['id']+'.npz')
            with np.load(path,allow_pickle=False) as data:commands=np.array(data['commands'])
            replay.validate_command_rows(commands)
            env.reset(seed=190001+index,options={'clip_index':index,'start_frame':0,'initial_noise':0.})
            env.limiter.reset(commands[0]);infos=[];actual=[env.data.qpos[env.qids].copy()];terminated=False
            for command in commands[1:]:
                _,_,terminated,_,info=env.step_command(command);infos.append(info);actual.append(env.data.qpos[env.qids].copy())
                if terminated:break
            result={'reference_id':clip['id'],'completed':len(infos)==len(commands)-1 and not terminated,
                'frames_completed':len(actual),'physics_steps':env.physics_step_count,
                'elapsed_physics_seconds':float(env.data.time),'learned_rollout_sha256':sha(path),
                'targets_sha256':replay.targets_digest(commands.tolist()),
                'contact_substeps':sum(i['contact_substeps'] for i in infos),
                'contact_pairs':sorted({p for i in infos for p in i['contact_pairs']}),
                'position_rmse_rad':float(np.sqrt(np.mean([i['position_rmse_rad']**2 for i in infos]))),
                'final_neutral_tracking_error_rad':float(np.max(abs(commands[-1]-actual[-1])))}
            for key in ('peak_abs_error_rad','peak_actual_speed_rad_s','peak_actual_acceleration_rad_s2',
                        'peak_torque_fraction','maximum_penetration_m','joint_limit_violation_rad','numerical_warnings'):
                result[key]=max(i[key] for i in infos)
            result['passed']=bool(result['completed'] and result['contact_substeps']==0 and result['numerical_warnings']==0
                and result['joint_limit_violation_rad']<=1e-8 and result['peak_torque_fraction']<.9
                and result['peak_actual_speed_rad_s']<2 and result['peak_abs_error_rad']<.2
                and result['position_rmse_rad']<.06 and result['final_neutral_tracking_error_rad']<.12)
            results.append(result);np.savez_compressed(output/(clip['id']+'.npz'),commands=commands,actual_q=np.array(actual))
            print(json.dumps(result),flush=True)
    finally:env.close()
    report={'format':'g1_rev1_zero_rotor_fine_timestep/v1','profile':profile,'model':spec,
        'source_training_run':source_run.relative_to(ROOT).as_posix(),'checkpoint_sha256':sha(source_run/'policy_best.zip'),
        'physics_dt_seconds':.00005,'command_fps':50,'pd_substeps_per_command':400,
        'elapsed_seconds':time.perf_counter()-started,'clips':results,'all_clips_passed':all(r['passed'] for r in results),
        'engine_source_sha256':{str(Path(__file__).relative_to(ROOT)):sha(__file__)},
        'scope':'Seven unchanged learned motions, nominal initial state/domain only; no gain/mass/jitter sweep.',
        'motor_model':'Official ROS XML omitted armature/damping/frictionloss; zero values are an unverified hypothesis.',
        'hardware_verified':False,'robot_commands_sent':False,'robot_execution_allowed':False,'physical_ready':False,
        'new_policy_training_performed':False,'learned_targets_modified':False}
    (output/'fine_timestep_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'all_clips_passed':report['all_clips_passed'],'elapsed_seconds':report['elapsed_seconds']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',required=True);p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--model-spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run(a.profile,a.source_run,a.model_spec,a.output)
