"""Offline free-base ablations of the substitute whole-body velocity policy.

No captured or learned arm targets are changed. Observation masking and
alternate gains are explicitly diagnostic surrogate controllers, not firmware
equivalence, commissioning, or a robot deployment recipe.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import mujoco
import numpy as np
from arms_standing import StandingExperiment
from arms_dataset import load_arms_dataset
from arms_model import ROOT, NEUTRAL
from arms_evaluation import digest, targets_digest
from physics_model_reference import resolve_physics_model

VARIANTS = (
    'original', 'applied_arm_history', 'neutral_arm_observations',
    'neutral_arm_observations_fixed_waist', 'applied_arm_history_fixed_waist',
    'torso_imu_applied_history', 'policy_arm_gains_applied_history',
    'full_policy_native_gains',
)


class DiagnosticStanding(StandingExperiment):
    def __init__(self, model_path, variant):
        super().__init__('official_velocity_ONNX', model_path=model_path)
        if variant not in VARIANTS:raise ValueError('Unknown ablation')
        self.variant=variant;self.policy_arm=np.flatnonzero(self.policy.joint_ids_map>=15)
        self.torso=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'torso_link')
        self._requested=np.array(NEUTRAL[15:]);self.last_effective_targets=np.array(NEUTRAL)
        self.last_native_targets=np.array(NEUTRAL)
        if variant in ('policy_arm_gains_applied_history','full_policy_native_gains'):
            self.kp[self.policy.joint_ids_map]=self.policy.kp
            self.kd[self.policy.joint_ids_map]=self.policy.kd
        original_step=self.policy.step
        def wrapped_step(*inputs):
            raw,target=original_step(*inputs)
            sdk=np.empty(29);sdk[self.policy.joint_ids_map]=target
            self.last_native_targets=sdk.copy()
            if variant=='full_policy_native_gains':
                self._requested[:]=sdk[15:]
            else:
                sdk[15:]=self._requested
            if variant.endswith('fixed_waist'):
                sdk[12:15]=NEUTRAL[12:15]
            self.last_effective_targets=sdk.copy()
            applied=(sdk[self.policy.joint_ids_map]-self.policy.action_offset)/self.policy.action_scale
            if variant in ('applied_arm_history','applied_arm_history_fixed_waist',
                           'torso_imu_applied_history','policy_arm_gains_applied_history'):
                self.policy._last_action=applied.astype(np.float32)
            elif variant.startswith('neutral_arm_observations'):
                self.policy._last_action[self.policy_arm]=0.
                if variant.endswith('fixed_waist'):
                    waist=np.flatnonzero((self.policy.joint_ids_map>=12)&(self.policy.joint_ids_map<15))
                    self.policy._last_action[waist]=0.
            return raw,sdk[self.policy.joint_ids_map].astype(np.float32)
        self.policy.step=wrapped_step

    def _policy_inputs(self):
        body=self.torso if self.variant=='torso_imu_applied_history' else self.pelvis
        velocity=np.zeros(6);mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,body,velocity,1)
        rotation=self.data.xmat[body].reshape(3,3);order=self.policy.joint_ids_map
        q=self.data.qpos[self.qids][order].copy();dq=self.data.qvel[self.vids][order].copy()
        if self.variant.startswith('neutral_arm_observations'):
            q[self.policy_arm]=self.policy.default_positions[self.policy_arm];dq[self.policy_arm]=0.
        return velocity[:3],rotation.T@np.array([0.,0.,-1.]),np.zeros(3),q,dq

    def step(self,arms):
        self._requested=np.asarray(arms,dtype=float).copy()
        return super().step(self._requested)


def run(dataset_path,run_path,output,variants=VARIANTS,neutral_seconds=60.):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    dataset,_,_=load_arms_dataset(dataset_path)
    path=resolve_physics_model(dataset['physics_model'],profile='g1_29_arms14')
    run_path=Path(run_path);items=[]
    for clip in dataset['clips']:
        rollout=run_path/'rollouts'/(clip['id']+'.npz')
        with np.load(rollout,allow_pickle=False) as arrays:commands=np.array(arrays['commands'])
        items.append((clip['id'],commands,digest(rollout)))
    records=[];started=time.perf_counter()
    for variant in variants:
        env=DiagnosticStanding(path,variant);neutral=np.array(dataset['neutral_arm_pose'])
        cases=[('neutral_60s',np.repeat(neutral[None,:],int(neutral_seconds*50)+1,axis=0),None)]+items
        for identifier,commands,source_sha in cases:
            original_hash=targets_digest(commands.tolist());env.reset();infos=[];qpos=[];targetrows=[]
            prelude=0 if identifier=='neutral_60s' else 100
            for frame in range(prelude+len(commands)-1):
                requested=neutral if frame<prelude else commands[frame-prelude+1]
                info=env.step(requested);infos.append(info);qpos.append(env.data.qpos.copy())
                targetrows.append(env.last_effective_targets.copy())
                if info['failed']:break
            if targets_digest(commands.tolist())!=original_hash:raise ValueError('Source targets mutated')
            record={'variant':variant,'reference_id':identifier,'completed':not infos[-1]['failed'],
                    'requested_seconds':(prelude+len(commands)-1)*.02,'seconds_completed':len(infos)*.02,
                    'maximum_tilt_deg':float(np.degrees(max(i['tilt_rad'] for i in infos))),
                    'minimum_pelvis_height_m':min(i['pelvis_height_m'] for i in infos),
                    'maximum_arm_error_rad':max(i['arm_error_rad'] for i in infos),
                    'maximum_arm_speed_rad_s':max(i['arm_speed_rad_s'] for i in infos),
                    'maximum_self_penetration_m':max(i['self_penetration_m'] for i in infos),
                    'base_xy_displacement_m':float(np.linalg.norm(infos[-1]['base_xy'])),
                    'failure_last_state':infos[-1] if infos[-1]['failed'] else None,
                    'provided_arm_targets_applied':variant!='full_policy_native_gains',
                    'source_targets_sha256':original_hash,'source_rollout_sha256':source_sha,
                    'source_targets_unchanged':True,'robot_commands_sent':False}
            np.savez_compressed(output/(variant+'_'+identifier+'.npz'),qpos=np.array(qpos),effective_targets=np.array(targetrows))
            records.append(record)
            print(json.dumps({k:record[k] for k in ('variant','reference_id','completed','seconds_completed','maximum_tilt_deg','maximum_arm_error_rad')}),flush=True)
            (output/'partial.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    env=DiagnosticStanding(path,'original')
    sdkdefaults=np.empty(29);sdkdefaults[env.policy.joint_ids_map]=env.policy.default_positions
    audit={'joint_names_match':tuple(env.policy.sdk_joint_names)==tuple(__import__('motion_contract').JOINT_NAMES),
           'sdk_default_pose_max_difference_rad':float(np.max(abs(sdkdefaults-NEUTRAL))),
           'lowerbody_kp_matches_pinned_config':bool(np.array_equal(env.kp[:15],env.policy.kp[np.argsort(env.policy.joint_ids_map)][:15])),
           'lowerbody_kd_matches_pinned_config':bool(np.array_equal(env.kd[:15],env.policy.kd[np.argsort(env.policy.joint_ids_map)][:15])),
           'arm_kp_in_original':env.kp[15:].tolist(),'arm_kd_in_original':env.kd[15:].tolist(),
           'pinned_arm_kp':env.policy.kp[np.argsort(env.policy.joint_ids_map)][15:].tolist(),
           'pinned_arm_kd':env.policy.kd[np.argsort(env.policy.joint_ids_map)][15:].tolist()}
    report={'format':'g1_free_base_policy_ablation/v1','physics_model':dataset['physics_model'],'audit':audit,
            'episodes':records,'elapsed_seconds':time.perf_counter()-started,'robot_commands_sent':False,
            'firmware_balance_validated':False,'candidate_artifacts_modified':False,
            'scope':'Free base/ground, unchanged learned arm targets, explicit diagnostic changes to a substitute ONNX controller.',
            'notes':['Masked observations are a diagnostic controller change, not a faithful sensor stream.',
                     'Pinned policy gains differ from the 60/1.5 arm candidate interface.',
                     'Full-policy baseline does not execute the supplied arm motions.',
                     'No result establishes compatibility with installed G1 firmware.']}
    (output/'diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--variant',action='append',choices=VARIANTS)
    args=parser.parse_args();run(args.dataset,args.run,args.output,args.variant or VARIANTS)
