"""Offline kinematic contact audit of capture/reference and existing PPO.

Kinematic probes assign poses only to inspect model geometry. Dynamic policy
rollouts use the existing MuJoCo environment and never overwrite its state.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from motion_contract import JOINT_NAMES, load_motion
from tracking_env import fixed_model, G1TrackingEnv
from tracking_dataset import load_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'integrations/motion_rl/models/unitree_g1/g1_29dof.xml'
CATALOG = ROOT/'motion_training/runs/capsules_20261128_v2/catalog.json'


def contact_records(model, data):
    result = []
    for contact in data.contact[:data.ncon]:
        names = sorted(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g]))
                       or 'world' for g in (contact.geom1,contact.geom2))
        result.append({'pair':' / '.join(names),'distance_m':float(contact.dist),
                       'geom_ids':[int(contact.geom1),int(contact.geom2)],
                       'position_m':contact.pos.tolist()})
    return result


def inspect_poses(model, arrays, *, fps, stride=1):
    data=mujoco.MjData(model)
    jids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINT_NAMES])
    qids=model.jnt_qposadr[jids]
    pairs={};contact_frames=0;worst=[]
    for frame in range(0,len(arrays),stride):
        data.qpos[qids]=arrays[frame];mujoco.mj_forward(model,data)
        contacts=[item for item in contact_records(model,data) if item['distance_m']<0]
        if contacts:contact_frames+=1
        for item in contacts:
            entry=pairs.setdefault(item['pair'],{'frames':set(),'min_distance_m':0,'worst_frame':0})
            entry['frames'].add(frame)
            if item['distance_m']<entry['min_distance_m']:
                entry.update(min_distance_m=item['distance_m'],worst_frame=frame,
                    worst_time_seconds=frame/fps,geom_ids=item['geom_ids'],position_m=item['position_m'])
        if contacts:
            item=min(contacts,key=lambda c:c['distance_m'])
            worst.append({'frame':frame,'time_seconds':frame/fps,**item})
    records=[{'pair':name,**entry,'frames':len(entry['frames'])} for name,entry in pairs.items()]
    records.sort(key=lambda item:item['min_distance_m'])
    return {'sampled_frames':len(range(0,len(arrays),stride)),'contact_frames':contact_frames,
        'pairs':records,'worst_samples':sorted(worst,key=lambda c:c['distance_m'])[:12]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--old-run',type=Path,default=ROOT/'motion_training/runs/ppo_tracking_20261128')
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--dynamic',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Output exists')
    args.output.mkdir(parents=True)
    model,model_sha,derived_sha=fixed_model(MODEL)
    catalog=json.loads(CATALOG.read_text(encoding='utf-8'))
    old_report,old_arrays=load_dataset(args.old_run/'dataset')
    clips=[]
    for item,old in zip(catalog['clips'],old_arrays):
        motion,_=load_motion(CATALOG.parent/item['candidate_reference'])
        raw=np.array([f['joint_positions'] for f in motion['frames']])
        locked=old.copy();locked[:,:15]=0
        record={'id':item['id'],'archive_sha256':item['archive_sha256'],
            'raw_static':inspect_poses(model,raw,fps=motion['fps'],stride=args.stride),
            'conditioned17_static':inspect_poses(model,old,fps=50,stride=args.stride),
            'arms14_waist_leg_zero_static':inspect_poses(model,locked,fps=50,stride=args.stride)}
        clips.append(record)
        print(json.dumps({'id':item['id'],'contacts':{k:{'frames':v['contact_frames'],'pairs':[(p['pair'],round(p['min_distance_m'],4)) for p in v['pairs'][:5]]} for k,v in record.items() if k.endswith('_static')}}),flush=True)
    if args.dynamic:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(4)
        policy=PPO.load(args.old_run/'policy_best.zip',device='cpu')
        env=G1TrackingEnv(MODEL,args.old_run/'dataset',training=False,horizon=20000)
        try:
            for i,record in enumerate(clips):
                obs,_=env.reset(seed=84001+i,options={'clip_index':i,'start_frame':0})
                pairs={};worst=[];errors=[]
                done=False
                while not done:
                    action=policy.predict(obs,deterministic=True)[0]
                    obs,_,term,trunc,info=env.step(action);done=term or trunc
                    error=env._target()-env.data.qpos[env.qids]
                    index=int(np.argmax(abs(error)[15:]))+15
                    contacts=contact_records(env.model,env.data)
                    worst.append({'frame':env.frame,'joint':JOINT_NAMES[index],'abs_error_rad':float(abs(error[index])),
                        'contacts':contacts,'q_target':env._target().tolist(),'q_actual':env.data.qpos[env.qids].tolist()})
                    errors.append(error)
                    for c in contacts:
                        p=pairs.setdefault(c['pair'],{'frames':0,'min_distance_m':0})
                        p['frames']+=1;p['min_distance_m']=min(p['min_distance_m'],c['distance_m'])
                errors=np.array(errors)
                record['old_ppo_dynamics']={'pairs':pairs,'worst_arm_samples':sorted(worst,key=lambda c:-c['abs_error_rad'])[:8],
                    'per_joint_rmse_rad':dict(zip(JOINT_NAMES,np.sqrt(np.mean(errors**2,axis=0)).tolist())),
                    'completed':bool(trunc and not term)}
                print(json.dumps({'id':record['id'],'dynamic_pairs':pairs,'arm_peak_error_rad':max(w['abs_error_rad'] for w in worst)}),flush=True)
        finally:env.close()
    payload={'format':'g1_upperbody_diagnostics/v1','model_sha256':model_sha,'fixed_model_sha256':derived_sha,
        'clips':clips,'kinematic_geometry_probe_is_not_physics_validation':True,
        'collision_geometry':'Official MuJoCo convex mesh collision geometries; not measured real robot surfaces',
        'source_files_modified':False,'robot_execution_allowed':False,'robot_commands_sent':False}
    (args.output/'diagnostics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':main()
