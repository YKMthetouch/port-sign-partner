"""Locate largest joint-tracking errors in an already trained local policy."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from tracking_env import G1TrackingEnv
from motion_contract import JOINT_NAMES
from train_tracking import atomic_json

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_dir',type=Path)
    args=parser.parse_args();run=args.run_dir
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);model=PPO.load(run/'policy_best.zip',device='cpu')
    env=G1TrackingEnv(config['source_model_path'],run/'dataset',training=False,horizon=20000)
    reports=[]
    try:
        for clip_index,clip in enumerate(env.dataset['clips']):
            obs,_=env.reset(seed=84001+clip_index,options={'clip_index':clip_index,'start_frame':0})
            worst={'absolute_error_rad':-1};samples=[];contact_steps=0
            done=False
            while not done:
                action=model.predict(obs,deterministic=True)[0]
                obs,_,terminated,truncated,info=env.step(action);done=terminated or truncated
                errors=env._target()[env.controlled]-env.data.qpos[env.qids][env.controlled]
                samples.append(errors.copy());contact_steps+=int(info['contact_count']>0)
                index=int(np.argmax(np.abs(errors)));error=float(abs(errors[index]))
                if error>worst['absolute_error_rad']:
                    joint=int(env.controlled[index])
                    worst={'absolute_error_rad':error,'joint':JOINT_NAMES[joint],
                        'reference_frame':env.frame,'conditioned_time_seconds':env.frame/50,
                        'target_rad':float(env._target()[joint]),'actual_rad':float(env.data.qpos[env.qids][joint]),
                        'joint_speed_rad_s':float(env.data.qvel[env.vids][joint]),'contact_count':info['contact_count']}
            errors=np.array(samples)
            reports.append({'id':clip['id'],'worst_sample':worst,'steps_with_any_contact':contact_steps,
                'joint_rmse_rad':{JOINT_NAMES[j]:float(v) for j,v in zip(env.controlled,np.sqrt(np.mean(errors**2,axis=0)))},
                'absolute_error_percentile_rad':{str(p):float(np.percentile(abs(errors),p)) for p in [50,90,95,99,99.9]},
                'completed':bool(truncated and not terminated)})
    finally:env.close()
    payload={'format':'g1_tracking_error_diagnostics/v1','evaluation_seed':84001,'clips':reports,
        'robot_commands_sent':False,'note':'Per-joint errors in the same fixed-pelvis full-clip evaluation; not new recordings'}
    atomic_json(run/'error_diagnostics.json',payload)
    print(json.dumps([{'id':r['id'],**r['worst_sample']} for r in reports]))

if __name__=='__main__':main()
