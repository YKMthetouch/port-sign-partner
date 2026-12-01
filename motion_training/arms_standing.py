"""Free-base/ground stress checks with explicitly substitute lower-body control.

The official open ONNX locomotion policy and constant-posture PD used here
are NOT G1's built-in balance firmware. Passing is only cross-model evidence;
failure is retained and must not be relabelled as hardware readiness.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from arms_model import ROOT,NEUTRAL,build_model,named_indices
from arms_dataset import load_arms_dataset
from motion_contract import JOINT_NAMES
from arms_evaluation import digest
from physics_model_reference import resolve_physics_model

POLICY_DIR=ROOT/'isaac_check/policies/unitree_g1_29dof_velocity_v0'


class StandingExperiment:
    def __init__(self,controller='static_PD',*,model_path=None):
        if controller not in ('static_PD','official_velocity_ONNX'):raise ValueError('Unknown substitute controller')
        self.controller=controller;self.model,self.meta,_=build_model(fixed_chest=False,ground=True,**({'path':model_path} if model_path is not None else {}))
        self.data=mujoco.MjData(self.model);self.jids,self.qids,self.vids,self.aids=named_indices(self.model,JOINT_NAMES)
        self.limits=np.max(abs(self.model.actuator_ctrlrange[self.aids]),axis=1)
        self.kp=np.array([100,100,100,150,40,40]*2+[200]*3+[60]*14,dtype=float)
        self.kd=np.array([2,2,2,4,2,2]*2+[5]*3+[1.5]*14,dtype=float)
        self.pelvis=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
        self.ground=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'ground')
        self.foot_bodies=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ('left','right')]
        self.foot_geoms=np.array([g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in self.foot_bodies and self.model.geom_contype[g]])
        self.policy=None
        if controller=='official_velocity_ONNX':
            sys.path.insert(0,str(ROOT/'isaac_check'))
            from g1_policy_runtime import G1VelocityPolicy
            self.policy=G1VelocityPolicy(POLICY_DIR)
        self.steps=0

    def _policy_inputs(self):
        velocity=np.zeros(6);mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,self.pelvis,velocity,1)
        rotation=self.data.xmat[self.pelvis].reshape(3,3)
        order=self.policy.joint_ids_map
        return velocity[:3],rotation.T@np.array([0.,0.,-1.]),np.zeros(3),self.data.qpos[self.qids][order],self.data.qvel[self.vids][order]

    def reset(self,*,tilt=0.,height_gap=.002):
        mujoco.mj_resetData(self.model,self.data);self.data.qpos[self.qids]=NEUTRAL
        self.data.qpos[3:7]=[np.cos(tilt/2),0,np.sin(tilt/2),0]
        mujoco.mj_forward(self.model,self.data)
        # Pinned official foot collision shapes are spheres. Keep a small
        # initial air gap, then let real contact dynamics settle the model.
        if np.any(self.model.geom_type[self.foot_geoms]!=mujoco.mjtGeom.mjGEOM_SPHERE):raise ValueError('Unexpected foot geometry')
        bottom=float(np.min(self.data.geom_xpos[self.foot_geoms,2]-self.model.geom_size[self.foot_geoms,0]))
        self.data.qpos[2]+=height_gap-bottom;mujoco.mj_forward(self.model,self.data)
        self.steps=0
        if self.policy:self.policy.reset(*self._policy_inputs())

    def step(self,arms):
        arms=np.asarray(arms,dtype=float)
        if arms.shape!=(14,) or not np.isfinite(arms).all():raise ValueError('Invalid arm targets')
        targets=NEUTRAL.copy()
        if self.policy:
            _,policy_targets=self.policy.step(*self._policy_inputs());targets[self.policy.joint_ids_map]=policy_targets
        targets[15:]=arms
        peak_tilt=0.;self_depth=0.;bad_ground=set();self_pairs=set();peak_arm_speed=0.;peak_motor=0.
        min_height=float(self.data.qpos[2]);contacts=0
        for _ in range(10):
            torque=np.clip(self.kp*(targets-self.data.qpos[self.qids])-self.kd*self.data.qvel[self.vids],-self.limits,self.limits)
            self.data.ctrl[self.aids]=torque;mujoco.mj_step(self.model,self.data)
            rotation=self.data.xmat[self.pelvis].reshape(3,3)
            peak_tilt=max(peak_tilt,float(np.arccos(np.clip(rotation[2,2],-1,1))))
            min_height=min(min_height,float(self.data.qpos[2]));peak_motor=max(peak_motor,float(np.max(abs(torque/self.limits))))
            peak_arm_speed=max(peak_arm_speed,float(np.max(abs(self.data.qvel[self.vids[15:]]))))
            for c in self.data.contact[:self.data.ncon]:
                bodies=[int(self.model.geom_bodyid[g]) for g in (c.geom1,c.geom2)]
                if self.ground in (c.geom1,c.geom2):
                    other=bodies[1] if c.geom1==self.ground else bodies[0]
                    if other not in self.foot_bodies:bad_ground.add(self.model.body(other).name)
                    contacts+=1
                elif c.dist<0:
                    self_depth=max(self_depth,-float(c.dist));self_pairs.add(' / '.join(sorted(self.model.body(b).name for b in bodies)))
        self.steps+=1
        finite=bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
        warning=sum(int(w.number) for w in self.data.warning)
        failed=not finite or warning>0 or peak_tilt>.45 or min_height<.5 or bool(bad_ground) or self_depth>.015
        return {'time_seconds':self.steps*.02,'tilt_rad':peak_tilt,'pelvis_height_m':min_height,
            'arm_error_rad':float(np.max(abs(arms-self.data.qpos[self.qids[15:]]))),
            'arm_speed_rad_s':peak_arm_speed,'motor_torque_fraction':peak_motor,
            'self_penetration_m':self_depth,'self_contact_pairs':sorted(self_pairs),
            'unexpected_ground_bodies':sorted(bad_ground),'ground_contact_samples':contacts,
            'base_xy':self.data.qpos[:2].tolist(),'numerical_warnings':warning,'failed':failed}


def evaluate_standing(dataset_dir,output,*,run=None,neutral_seconds=10.):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dataset,refs,_=load_arms_dataset(dataset_dir);records=[]
    physics_model=dataset.get('physics_model')
    model_path=resolve_physics_model(physics_model,profile='g1_29_arms14') if physics_model is not None else None
    for controller in ('static_PD','official_velocity_ONNX'):
        env=StandingExperiment(controller,model_path=model_path);neutral=np.array(dataset['neutral_arm_pose'])
        items=[('neutral_only',np.repeat(neutral[None,:],int(neutral_seconds*50)+1,axis=0))]
        if run:
            for clip in dataset['clips']:
                with np.load(Path(run)/'rollouts'/(clip['id']+'.npz'),allow_pickle=False) as values:
                    items.append((clip['id'],np.array(values['commands'])))
        else:items.extend((clip['id'],ref) for clip,ref in zip(dataset['clips'],refs))
        for name,commands in items:
            env.reset();infos=[];qpos=[];prelude=100 if name!='neutral_only' else 0
            for frame in range(prelude+len(commands)-1):
                command=neutral if frame<prelude else commands[frame-prelude+1]
                info=env.step(command);infos.append(info);qpos.append(env.data.qpos.copy())
                if info['failed']:break
            record={'id':name,'substitute_lowerbody_controller':controller,'frames_requested':prelude+len(commands)-1,
                'frames_completed':len(infos),'completed':not infos[-1]['failed'],
                'motion_reached':len(infos)>prelude,'seconds_completed':len(infos)*.02,
                'maximum_tilt_deg':float(np.degrees(max(v['tilt_rad'] for v in infos))),
                'minimum_pelvis_height_m':min(v['pelvis_height_m'] for v in infos),
                'maximum_self_penetration_m':max(v['self_penetration_m'] for v in infos),
                'maximum_arm_error_rad':max(v['arm_error_rad'] for v in infos),
                'maximum_arm_speed_rad_s':max(v['arm_speed_rad_s'] for v in infos),
                'maximum_motor_torque_fraction':max(v['motor_torque_fraction'] for v in infos),
                'base_xy_displacement_m':float(np.linalg.norm(infos[-1]['base_xy'])),
                'failure_last_state':infos[-1] if infos[-1]['failed'] else None,
                'source_kind':'learned_policy_desired_q_rollout' if run and name!='neutral_only' else 'conditioned_reference_or_neutral'}
            trajectory_path=output/(controller+'_'+name+'.npz');np.savez_compressed(trajectory_path,qpos=np.array(qpos))
            record['trajectory_sha256']=digest(trajectory_path);records.append(record)
            print(json.dumps({k:record[k] for k in ('id','substitute_lowerbody_controller','completed','seconds_completed','maximum_tilt_deg')}),flush=True)
        model_meta=env.meta
    report={'format':'g1_arms_free_base_standing_check/v1','model':model_meta,
        'physics_model':physics_model,
        'official_ONNX_sha256':digest(POLICY_DIR/'exported/policy.onnx'),
        'dataset_sha256':digest(Path(dataset_dir)/'dataset.json'),'episodes':records,
        'firmware_balance_simulated':False,'hardware_stability_validated':False,'robot_commands_sent':False,
        'scope':'Ground and free base are physical. Lower-body controller is a substitute; G1 built-in balance is not available in this model.',
        'passing_criterion':'Complete without warnings, unexpected ground body contact, tilt > .45 rad, pelvis < .5m, or self penetration > .015m; exploratory, not a hardware release gate.'}
    (output/'standing_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--run',type=Path)
    args=parser.parse_args();evaluate_standing(args.dataset,args.output,run=args.run)
