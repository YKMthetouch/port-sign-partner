"""Physical probes of the transport-free controller's acquisition/release.

G1 firmware's weight blending is not available. Three explicitly hypothetical
rest controllers bracket possible behaviour; none is a firmware validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from arms_model import ROOT,NEUTRAL,build_model,named_indices,ARM_NAMES
from arms_replay import validate_command_rows
from arms_evaluation import digest,targets_digest
from physics_model_reference import resolve_physics_model
sys.path.insert(0,str(ROOT/'gesture_lab'))
from learned_arm_backend import LearnedArmController
import learned_arm_backend as controller_module
from learned_arm_contract import build_release_packet
CONTROLLER_SHA256=digest(ROOT/'gesture_lab/learned_arm_backend.py')
PRODUCTION_FADE_SECONDS=controller_module.FADE_SECONDS


def run_handoff(commands,*,rest_assumption='hold_release_pose',initial_offset=None,cancel_fraction=None,fade_seconds=None,model_path=None):
    if rest_assumption not in ('hold_release_pose','return_to_neutral','torque_off'):raise ValueError('Unknown handoff assumption')
    fade_seconds=PRODUCTION_FADE_SECONDS if fade_seconds is None else fade_seconds
    if fade_seconds not in (.5,1.,2.):raise ValueError('Unsupported exploratory fade time')
    class ExploratoryFadeController(LearnedArmController):
        def _release(self,now):
            elapsed=max(0.,now-self._fade_at)
            weight=max(0.,self._fade_weight*(1-elapsed/fade_seconds))
            self.packet=build_release_packet(self.packet,weight)
            if elapsed>fade_seconds+1.5:
                self.phase='failed_unverified';self.reason=self.reason or 'Exploratory fade publication timeout'
            return self.packet.copy()
    artifact=validate_command_rows(commands)
    controller=(LearnedArmController if fade_seconds==PRODUCTION_FADE_SECONDS else ExploratoryFadeController)(artifact,mode='mock')
    model,model_meta,_=build_model(**({'path':model_path} if model_path is not None else {}));data=mujoco.MjData(model);jids,qids,vids,aids=named_indices(model)
    low,high=model.jnt_range[jids].T;limits=np.max(abs(model.actuator_ctrlrange[aids]),axis=1)
    offset=np.zeros(14) if initial_offset is None else np.asarray(initial_offset,dtype=float)
    if offset.shape!=(14,) or np.max(abs(offset))>.0491:raise ValueError('Offset outside tested .049 rad envelope')
    initial=np.asarray(commands[0])+offset;data.qpos[qids]=initial;mujoco.mj_forward(model,data)
    torque=np.zeros(14);tick=0
    def observation():
        return {'tick':tick,'mode_machine':0,'mode_pr':0,'motor_count':35,
            'q':data.qpos[qids].tolist(),'dq':data.qvel[vids].tolist(),'tau_est':torque.tolist(),'crc_valid':True}
    # Synthetic constant-pose observation history is only a fixture for the
    # transport-free guard. It is not a claim of real CRC/sensor verification.
    for tick in range(10):controller.observe(observation(),tick*.02,imu_rpy=[0.,0.,0.])
    start=.18;initial_packet=controller.start(start,controller_condition_verified=True)
    controller.publication_accepted(initial_packet,start)
    rest_target=initial.copy();rest_switched=False;terminal_time=None;triggered=False
    peak_speed=peak_acceleration=peak_torque=penetration=joint_violation=0.;contact_pairs=set();contact_substeps=0
    phases=[];commands_sent=[];qrecord=[];weightrecord=[];max_frames=len(commands)+300
    for frame in range(1,max_frames):
        now=start+frame*.02;tick+=1
        controller.observe(observation(),now,imu_rpy=[0.,0.,0.]);controller.heartbeat(now)
        if cancel_fraction is not None and not triggered and controller.phase=='tracking' and controller._frame>=int((len(commands)-1)*cancel_fraction):
            controller.cancel('offline_cancellation_probe',now);triggered=True
        packet=controller.step(now)
        if packet is None:packet=controller.packet
        else:controller.publication_accepted(packet,now)
        q=np.array([packet['motor_cmd'][i]['q'] for i in controller.profile.sdk_indices])
        weight=float(packet['motor_cmd'][29]['q'])
        if controller.phase=='releasing' and not rest_switched:
            rest_target=(data.qpos[qids].copy() if rest_assumption=='hold_release_pose' else np.asarray(commands[0]).copy())
            rest_switched=True
        if controller.phase in ('completed_unverified','cancelled_unverified','failed_unverified') and terminal_time is None:
            terminal_time=now
        previous_velocity=data.qvel[vids].copy()
        for _ in range(10):
            own=60*(q-data.qpos[qids])-1.5*data.qvel[vids]
            if rest_assumption=='torque_off':rest=np.zeros(14)
            else:rest=60*(rest_target-data.qpos[qids])-1.5*data.qvel[vids]
            torque=np.clip(weight*own+(1-weight)*rest,-limits,limits)
            data.ctrl[aids]=torque;mujoco.mj_step(model,data)
            velocity=data.qvel[vids].copy();peak_speed=max(peak_speed,float(np.max(abs(velocity))))
            peak_acceleration=max(peak_acceleration,float(np.max(abs(velocity-previous_velocity)))/.002)
            peak_torque=max(peak_torque,float(np.max(abs(torque/limits))));previous_velocity=velocity
            joint_violation=max(joint_violation,float(np.max(np.maximum(low-data.qpos[qids],data.qpos[qids]-high))))
            if data.ncon:contact_substeps+=1
            for contact in data.contact[:data.ncon]:
                penetration=max(penetration,-float(contact.dist))
                bodies=[model.body(int(model.geom_bodyid[g])).name for g in (contact.geom1,contact.geom2)]
                contact_pairs.add(' / '.join(sorted(bodies)))
        phases.append(controller.phase);commands_sent.append(q);qrecord.append(data.qpos[qids].copy());weightrecord.append(weight)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or penetration>.02:break
        if terminal_time is not None and now-terminal_time>=1.:break
    warnings=sum(int(w.number) for w in data.warning)
    expected='completed_unverified' if cancel_fraction is None else 'cancelled_unverified'
    result={'rest_controller_assumption':rest_assumption,'initial_offset_rad':offset.tolist(),
        'fade_seconds':fade_seconds,'production_controller_timing':fade_seconds==PRODUCTION_FADE_SECONDS,
        'requested_cancel_fraction':cancel_fraction,'cancellation_triggered':triggered,
        'final_phase':controller.phase,'final_reason':controller.reason,
        'simulation_seconds':data.time,'physics_steps':len(phases)*10,
        'peak_actual_speed_rad_s':peak_speed,'peak_actual_acceleration_rad_s2':peak_acceleration,
        'peak_torque_fraction':peak_torque,'contact_substeps':contact_substeps,'contact_pairs':sorted(contact_pairs),
        'maximum_penetration_m':penetration,'joint_limit_violation_rad':max(0.,joint_violation),
        'numerical_warnings':warnings,'terminal_weight':weightrecord[-1],
        'passed_under_this_assumption':bool(controller.phase==expected and contact_substeps==0 and
            peak_speed<2. and peak_torque<.9 and warnings==0 and joint_violation<=1e-8),
        'firmware_weight_blending_known':False,'synthetic_telemetry':True,'robot_commands_sent':False,
        'model':model_meta}
    arrays={'actual_q':np.array(qrecord),'commands':np.array(commands_sent),'weights':np.array(weightrecord)}
    return result,arrays


def evaluate(run,output,*,fade_sweep=False):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True);reports=[]
    config=json.loads((run/'config.json').read_text(encoding='utf8'))
    physics_model=config.get('physics_model')
    model_path=resolve_physics_model(physics_model,profile='g1_29_arms14') if physics_model is not None else None
    for path in sorted((run/'rollouts').glob('*.npz')):
        with np.load(path,allow_pickle=False) as archive:commands=np.array(archive['commands'])
        cases=[('normal',None,'hold_release_pose',np.zeros(14),.5),
               ('initial_positive',None,'hold_release_pose',np.full(14,.049),.5),
               ('initial_negative',None,'hold_release_pose',np.full(14,-.049),.5),
               ('cancel_hold',.5,'hold_release_pose',np.zeros(14),.5),
               ('cancel_return',.5,'return_to_neutral',np.zeros(14),.5),
               ('cancel_torque_off',.5,'torque_off',np.zeros(14),.5)]
        if fade_sweep:
            cases=[(f'fade_{fade}_{assumption}',.5,assumption,np.zeros(14),fade)
                for fade in (1.,2.) for assumption in ('hold_release_pose','return_to_neutral','torque_off')]
        else:cases=[(name,fraction,assumption,offset,PRODUCTION_FADE_SECONDS) for name,fraction,assumption,offset,_ in cases]
        episodes=[]
        for name,fraction,assumption,offset,fade in cases:
            result,arrays=run_handoff(commands,rest_assumption=assumption,initial_offset=offset,cancel_fraction=fraction,fade_seconds=fade,model_path=model_path)
            result['case']=name;episodes.append(result)
            np.savez_compressed(output/(path.stem+'_'+name+'.npz'),**arrays)
            print(json.dumps({'id':path.stem,'case':name,'passed_assumed':result['passed_under_this_assumption'],
                'phase':result['final_phase'],'reason':result['final_reason'],'peak_speed':result['peak_actual_speed_rad_s'],
                'contacts':result['contact_substeps']}),flush=True)
        reports.append({'reference_id':path.stem,'targets_sha256':targets_digest(commands.tolist()),'episodes':episodes})
    report={'format':'g1_arms_controller_handoff_physics/v1','controller_code_sha256':CONTROLLER_SHA256,
        'physics_model':physics_model,
        'checkpoint_sha256':digest(run/'policy_best.zip'),'clips':reports,'firmware_release_validated':False,
        'hardware_verified':False,'robot_commands_sent':False,
        'scope':'Transport-free controller packets drive fixed-chest MuJoCo through hypothetical linear torque blend with a substitute rest controller.',
        'limitation':'Unknown real firmware blend/rest behaviour prevents inferring safe handoff from any of these cases.'}
    (output/'handoff_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fade-sweep',action='store_true')
    args=parser.parse_args();evaluate(args.run,args.output,fade_sweep=args.fade_sweep)
