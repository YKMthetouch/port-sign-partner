"""Verify portable MuJoCo models, seven references, and an optional PPO update.

Offline only. This checks a fixed-torso simulation, not standing/hardware safety.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'motion_training'))
import numpy as np
import torch
from stable_baselines3 import PPO
from arms_env import G1ArmsEnv
from arms_dataset import load_arms_dataset

def parameter_hash(model):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.policy.parameters())).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'motion_training/runs/arms14_demo_hand_v4_portable')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'motion_training/runs/arms14_ppo_hand_v1/policy_best.zip')
    parser.add_argument('--ppo-smoke',action='store_true',help='Train a new tiny policy for 256 steps; existing policies are not changed')
    parser.add_argument('--output',type=Path,default=ROOT/'motion_training/runs/setup_validation/report.json')
    args=parser.parse_args()
    torch.set_num_threads(2)
    dataset,clips,_=load_arms_dataset(args.dataset)
    env=G1ArmsEnv(args.dataset,training=False,horizon=50)
    report={'passed':False,'robot_commands_sent':False,'standing_balance_validated':False,
        'scope':'portable fixed-torso physics/software smoke test; not a full policy evaluation',
        'versions':{name:importlib.metadata.version(name) for name in ('mujoco','torch','stable-baselines3','numpy')},
        'clips':[]}
    try:
        policy=PPO.load(args.checkpoint,device='cpu')
        for index,(record,clip) in enumerate(zip(dataset['clips'],clips)):
            start=min(100,max(0,len(clip)//2-25))
            observation,_=env.reset(seed=29,options={'clip_index':index,'start_frame':start,'initial_noise':0})
            initial_time=env.data.time
            for _ in range(min(50,len(clip)-start-1)):
                action,_=policy.predict(observation,deterministic=True)
                observation,reward,terminated,truncated,_=env.step(action)
                if not np.isfinite(observation).all() or not np.isfinite(reward):
                    raise RuntimeError('Nonfinite physical state')
                if terminated or truncated: break
            if env.data.time<=initial_time: raise RuntimeError('Physics did not advance')
            report['clips'].append({'id':record['id'],'simulated_seconds':round(env.data.time-initial_time,4),'finite':True})
        if args.ppo_smoke:
            model=PPO('MlpPolicy',env,n_steps=32,batch_size=32,n_epochs=1,
                policy_kwargs={'net_arch':[32,32]},device='cpu',seed=29,verbose=0)
            before=parameter_hash(model)
            model.learn(total_timesteps=256)
            changed=before!=parameter_hash(model)
            if not changed: raise RuntimeError('PPO weights did not update')
            report['ppo_smoke']={'steps':model.num_timesteps,'parameters_changed':changed,'existing_checkpoint_modified':False}
        report['passed']=len(report['clips'])==7
    finally:
        env.close()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
