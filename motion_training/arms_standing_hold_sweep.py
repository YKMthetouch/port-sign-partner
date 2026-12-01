"""Offline surrogate-controller sensitivity tests; no robot transport.

Only lower-body targets/observation processing vary. Frozen learned arm
targets remain byte-equivalent and physical arm gains remain 60/1.5.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from arms_standing_position_hold import PositionHoldingStanding
from arms_dataset import load_arms_dataset
from arms_evaluation import digest, targets_digest
from physics_model_reference import resolve_physics_model


class ControlledStanding(PositionHoldingStanding):
    def __init__(self, model_path, config):
        self.config=dict(config)
        super().__init__(model_path, position_gain=config['kp'], velocity_gain=config['kd'])
        parent_step=self.policy.step
        waist=np.flatnonzero((self.policy.joint_ids_map>=12)&(self.policy.joint_ids_map<15))
        def step(*inputs):
            raw,target=parent_step(*inputs)
            target[waist]*=config.get('waist_scale',1.)
            bias=np.array(config.get('waist_bias',[0.,0.,0.]))
            target[waist]+=bias[self.policy.joint_ids_map[waist]-12]
            self.policy._last_action[waist]=(target[waist]-self.policy.action_offset[waist])/self.policy.action_scale[waist]
            self.last_effective_targets[self.policy.joint_ids_map]=target
            return raw,target
        self.policy.step=step

    def step(self,arms):
        info=super().step(arms)
        # StandingExperiment applies the original float64 arm array AFTER
        # receiving the policy's float32 targets. Record that actual command,
        # not the policy-return copy that is replaced before every PD step.
        self.last_effective_targets[15:]=self._requested
        return info

    def _policy_inputs(self):
        ang,g,command,q,dq=super()._policy_inputs()
        rotation=self.data.xmat[self.pelvis].reshape(3,3)
        yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
        command[2]=np.clip(-self.config.get('yaw_kp',1.2)*yaw-self.config.get('yaw_kd',.3)*ang[2],-.4,.4)
        self.last_balance_command=command.copy()
        return ang,g,command,q,dq


TUNING=[
 {'name':'p1.5_y3','kp':1.5,'kd':.6,'yaw_kp':3.,'yaw_kd':.6},
 {'name':'p2_y3','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6},
 {'name':'p3_y3','kp':3.,'kd':1.2,'yaw_kp':3.,'yaw_kd':.6},
 {'name':'p1.5_y1_w0.5','kp':1.5,'kd':.6,'waist_scale':.5},
 {'name':'p1.5_y1_w0','kp':1.5,'kd':.6,'waist_scale':0.},
 {'name':'p2_y3_w0.5','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_scale':.5},
 {'name':'p2_y3_w0','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_scale':0.},
 {'name':'p3_y3_w0','kp':3.,'kd':1.2,'yaw_kp':3.,'yaw_kd':.6,'waist_scale':0.},
]
DOMAINS=[{'name':'nominal'}, {'name':'initial_tilt_plus','tilt':.02}, {'name':'initial_tilt_minus','tilt':-.02},
 {'name':'mass_plus_10pct','mass':1.1}, {'name':'mass_minus_10pct','mass':.9},
 {'name':'friction_low','friction':.6}, {'name':'friction_high','friction':1.2}]


def evaluate(dataset,run,output,configs,all_clips=False,domains=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    d,_,_=load_arms_dataset(dataset);model_path=resolve_physics_model(d['physics_model'],profile='g1_29_arms14')
    neutral=np.array(d['neutral_arm_pose']);run=Path(run);items=[('neutral_60s',np.repeat(neutral[None,:],3001,0),None)]
    for clip in d['clips']:
        if not all_clips and clip['id'] not in ('2611280008_6','2611280009_7'):continue
        p=run/'rollouts'/(clip['id']+'.npz')
        with np.load(p,allow_pickle=False) as a:commands=np.array(a['commands'])
        items.append((clip['id'],commands,digest(p)))
    episodes=[];started=time.perf_counter()
    for config in configs:
      for domain in domains or [{'name':'nominal'}]:
        env=ControlledStanding(model_path,config)
        if 'mass' in domain:
            env.model.body_mass*=domain['mass'];env.model.body_inertia*=domain['mass']
            mujoco.mj_setConst(env.model,env.data)
        if 'friction' in domain:env.model.geom_friction[:,0]=domain['friction']
        for identifier,commands,sha in items:
            env.reset(tilt=domain.get('tilt',0.));hash_before=targets_digest(commands.tolist())
            infos=[];qpos=[];qvel=[];targets=[];controls=[];contacts=[];max_foot=0.
            initial_feet=env.data.xpos[env.foot_bodies,:2].copy()
            prelude=0 if identifier=='neutral_60s' else 100;postlude=0 if identifier=='neutral_60s' else 250
            count=prelude+len(commands)-1+postlude
            for f in range(count):
                arm=neutral if f<prelude else commands[min(f-prelude+1,len(commands)-1)]
                info=env.step(arm);infos.append(info)
                qpos.append(env.data.qpos.copy());qvel.append(env.data.qvel.copy())
                targets.append(env.last_effective_targets.copy());controls.append(env.last_balance_command.copy())
                max_foot=max(max_foot,float(np.max(np.linalg.norm(env.data.xpos[env.foot_bodies,:2]-initial_feet,axis=1))))
                if info['self_contact_pairs']:contacts.append({'frame':f,'seconds':(f+1)*.02,'pairs':info['self_contact_pairs'],'depth_m':info['self_penetration_m']})
                if info['failed']:break
            qpos=np.array(qpos)
            learned_segment=np.array(targets)[prelude:prelude+len(commands)-1,15:]
            commands_exact=bool(np.allclose(learned_segment,commands[1:1+len(learned_segment)],rtol=0,atol=1e-7))
            if targets_digest(commands.tolist())!=hash_before or not commands_exact:raise ValueError('Learned arm target mismatch')
            name=config['name']+'_'+domain['name']+'_'+identifier
            path=output/(name+'.npz')
            np.savez_compressed(path,qpos=qpos,qvel=np.array(qvel),effective_targets=np.array(targets),balance_velocity_commands=np.array(controls))
            record={'config':config,'domain':domain,'reference_id':identifier,'completed':not infos[-1]['failed'],
                'seconds_completed':len(infos)*.02,'seconds_requested':count*.02,
                'maximum_tilt_deg':float(np.degrees(max(i['tilt_rad'] for i in infos))),
                'maximum_base_xy_m':float(np.max(np.linalg.norm(qpos[:,:2],axis=1))),
                'final_base_xy_m':float(np.linalg.norm(qpos[-1,:2])),
                'maximum_foot_xy_m':max_foot,
                'maximum_self_penetration_m':max(i['self_penetration_m'] for i in infos),
                'maximum_arm_error_rad':max(i['arm_error_rad'] for i in infos),
                'maximum_arm_speed_rad_s':max(i['arm_speed_rad_s'] for i in infos),
                'maximum_motor_torque_fraction':max(i['motor_torque_fraction'] for i in infos),
                'contact_frames':contacts,'source_rollout_sha256':sha,'source_targets_sha256':hash_before,
                'learned_arm_targets_unchanged':True,'applied_arm_targets_equal_to_float32_precision':commands_exact,
                'trajectory_path':path.name,'trajectory_sha256':digest(path),'failure_last_state':infos[-1] if infos[-1]['failed'] else None}
            record['screen_passed']=record['completed'] and not contacts and record['maximum_base_xy_m']<.25
            episodes.append(record);(output/'partial.json').write_text(json.dumps(episodes,indent=2)+'\n',encoding='utf8')
            print(json.dumps({k:record[k] for k in ['config','domain','reference_id','completed','screen_passed','maximum_tilt_deg','maximum_base_xy_m','maximum_self_penetration_m']}),flush=True)
    report={'format':'g1_arm_preserving_standing_sensitivity/v1','physics_model':d['physics_model'],'episodes':episodes,
        'elapsed_seconds':time.perf_counter()-started,'robot_commands_sent':False,'hardware_validated':False,
        'installed_balance_firmware_reproduced':False,'learned_arm_targets_modified':False,'frozen_artifacts_modified':False,
        'controller':'Substitute whole-body ONNX with neutralized arm observation channels; real physical arm state is retained. Bounded velocity command feedback holds base position. Optional waist scaling changes lower-body targets only.',
        'screen':'Complete without numerical/fall/ground failure, zero self-penetration contacts and maximum base XY displacement below 0.25m. Exploratory surrogate screen, not robot deployment permission.',
        'code_sha256':digest(Path(__file__))}
    (output/'standing_sensitivity.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--all-clips',action='store_true');p.add_argument('--domains',action='store_true')
    p.add_argument('--config',choices=[c['name'] for c in TUNING]);a=p.parse_args()
    configs=[c for c in TUNING if c['name']==a.config] if a.config else TUNING
    evaluate(a.dataset,a.run,a.output,configs,a.all_clips,DOMAINS if a.domains else None)
