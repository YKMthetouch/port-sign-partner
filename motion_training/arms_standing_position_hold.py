"""Position-holding surrogate with unchanged learned arm targets, offline only.

The whole-body ONNX receives neutralized arm observation channels and a
bounded base-position/velocity/heading feedback command. Real arms, mass,
contacts and free-base motion remain fully physical. This is a different
surrogate controller, not G1's installed balance firmware or a live command.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from arms_standing_diagnosis import DiagnosticStanding
from arms_dataset import load_arms_dataset
from arms_evaluation import digest,targets_digest
from physics_model_reference import resolve_physics_model


class PositionHoldingStanding(DiagnosticStanding):
    def __init__(self,model_path,*,position_gain=1.,velocity_gain=.4,max_velocity=.3):
        self.position_gain=position_gain;self.velocity_gain=velocity_gain;self.max_velocity=max_velocity
        self.last_balance_command=np.zeros(3)
        super().__init__(model_path,'neutral_arm_observations')
    def _policy_inputs(self):
        ang,gravity,_,q,dq=super()._policy_inputs()
        rotation=self.data.xmat[self.pelvis].reshape(3,3)
        desired_world=np.zeros(3)
        desired_world[:2]=-self.position_gain*self.data.qpos[:2]-self.velocity_gain*self.data.qvel[:2]
        body=rotation.T@desired_world
        yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
        command=np.array([np.clip(body[0],-self.max_velocity,self.max_velocity),
                          np.clip(body[1],-self.max_velocity,self.max_velocity),
                          np.clip(-1.2*yaw-.3*ang[2],-.2,.2)])
        self.last_balance_command=command.copy()
        return ang,gravity,command,q,dq


def run(dataset,source_run,output,*,all_clips=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    data,_,_=load_arms_dataset(dataset);source_run=Path(source_run)
    model_path=resolve_physics_model(data['physics_model'],profile='g1_29_arms14')
    pairs=[(.5,.3),(1.,.4),(1.5,.6),(2.,.8)]
    records=[];started=time.perf_counter()
    for kp,kd in pairs:
        env=PositionHoldingStanding(model_path,position_gain=kp,velocity_gain=kd)
        neutral=np.array(data['neutral_arm_pose']);items=[('neutral_60s',np.repeat(neutral[None,:],3001,axis=0),None)]
        for clip in data['clips']:
            if not all_clips and clip['id'] not in ('2611280008_6','2611280009_7'):continue
            path=source_run/'rollouts'/(clip['id']+'.npz')
            with np.load(path,allow_pickle=False) as values:commands=np.array(values['commands'])
            items.append((clip['id'],commands,digest(path)))
        for identifier,commands,source_sha in items:
            env.reset();infos=[];states=[];controls=[];command_hash=targets_digest(commands.tolist())
            prelude=0 if identifier=='neutral_60s' else 100;postlude=0 if identifier=='neutral_60s' else 250
            frames=prelude+len(commands)-1+postlude
            peak_displacement=0.;peak_yaw=0.;max_foot_displacement=0.;initial_feet=env.data.xpos[env.foot_bodies].copy()
            for frame in range(frames):
                command=neutral if frame<prelude else commands[min(frame-prelude+1,len(commands)-1)]
                info=env.step(command);infos.append(info);states.append(env.data.qpos.copy());controls.append(env.last_balance_command.copy())
                peak_displacement=max(peak_displacement,float(np.linalg.norm(env.data.qpos[:2])))
                rotation=env.data.xmat[env.pelvis].reshape(3,3)
                peak_yaw=max(peak_yaw,abs(float(np.arctan2(rotation[1,0],rotation[0,0]))))
                max_foot_displacement=max(max_foot_displacement,float(np.max(np.linalg.norm(env.data.xpos[env.foot_bodies,:2]-initial_feet[:,:2],axis=1))))
                if info['failed']:break
            if targets_digest(commands.tolist())!=command_hash:raise ValueError('Source arm targets changed')
            record={'reference_id':identifier,'position_gain':kp,'velocity_gain':kd,'completed':not infos[-1]['failed'],
                    'requested_seconds':frames*.02,'seconds_completed':len(infos)*.02,
                    'maximum_tilt_deg':float(np.degrees(max(v['tilt_rad'] for v in infos))),
                    'maximum_self_penetration_m':max(v['self_penetration_m'] for v in infos),
                    'maximum_arm_error_rad':max(v['arm_error_rad'] for v in infos),
                    'maximum_arm_speed_rad_s':max(v['arm_speed_rad_s'] for v in infos),
                    'maximum_planar_base_displacement_m':peak_displacement,
                    'final_planar_base_displacement_m':float(np.linalg.norm(env.data.qpos[:2])),
                    'maximum_yaw_deg':float(np.degrees(peak_yaw)),
                    'maximum_planar_foot_displacement_m':max_foot_displacement,
                    'failure_last_state':infos[-1] if infos[-1]['failed'] else None,
                    'learned_arm_targets_unchanged':True,'targets_sha256':command_hash,'source_rollout_sha256':source_sha}
            record['bounded_position_screen_passed']=bool(record['completed'] and record['maximum_self_penetration_m']==0 and peak_displacement<.25)
            name=f'kp{kp:g}_kd{kd:g}_{identifier}'
            np.savez_compressed(output/(name+'.npz'),qpos=np.array(states),balance_velocity_commands=np.array(controls))
            records.append(record)
            print(json.dumps({k:record[k] for k in ('reference_id','position_gain','velocity_gain','completed','maximum_tilt_deg','maximum_planar_base_displacement_m','maximum_planar_foot_displacement_m','maximum_self_penetration_m')}),flush=True)
            (output/'partial.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    report={'format':'g1_arm_preserving_position_hold_surrogate/v1','physics_model':data['physics_model'],'episodes':records,
            'elapsed_seconds':time.perf_counter()-started,'robot_commands_sent':False,'hardware_verified':False,
            'installed_firmware_reproduced':False,'arm_targets_modified':False,'artifacts_modified':False,
            'scope':'Full free-base/ground dynamics with neutral arm policy observations and bounded position feedback through the ONNX velocity-command input.',
            'note':'Successful surrogate standing is not real firmware compatibility. Body/foot displacement is explicitly reported; the model is not fixed to the floor.'}
    (output/'position_hold.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-clips',action='store_true');args=parser.parse_args()
    run(args.dataset,args.run,args.output,all_clips=args.all_clips)
