# Native 23-DOF ten-arm variant. Base arms_dataset.py SHA256 4fe8f3d3792b7da56c4ff04129bd008035aaf110bbbd1e3f687589835feb2e58
"""Traceable arms-only references with bounded geometric adaptation and pacing.

All adaptations create new arrays. Capture files remain byte-for-byte intact.
Collision clearance is a model-space planning criterion, not robot clearance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from arms10_model import ARM_NAMES, MODEL_PATH, NEUTRAL, build_model, named_indices, sha, ARM_SDK_INDICES, NEUTRAL_ARM
from motion_contract import JOINT_NAMES, load_motion

ROOT=Path(__file__).resolve().parents[1]
CATALOG=ROOT/'motion_training/runs/capsules_20261128_v2/catalog.json'


class ClearanceProjector:
    def __init__(self, model, *, clearance=.025, max_correction=.5):
        self.model=model;self.data=mujoco.MjData(model)
        self.jids,self.qids,self.vids,_=named_indices(model)
        self.low,self.high=model.jnt_range[self.jids].T.copy()
        self.clearance=clearance;self.max_correction=max_correction
        # Collision detection margins only gather nearby original geometry.
        # Signed distances below still refer to the original surfaces.
        self.model.geom_margin[:]=clearance+.005
        self.wrists=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_roll_rubber_hand') for s in ('left','right')]
        self._q=None

    def pair_clearance(self,pair):
        # Connected joint housings have small designed gaps. Retain collision
        # checks there, but do not demand an impossible 25mm separation.
        a,b=(int(self.model.geom_bodyid[g]) for g in pair)
        ancestors={a:0}
        while a:
            a=int(self.model.body_parentid[a]);ancestors[a]=len(ancestors)
        distance=0
        while b not in ancestors:
            b=int(self.model.body_parentid[b]);distance+=1
        return .001 if distance+ancestors[b]<=2 else self.clearance

    def update(self,q):
        if self._q is None or not np.array_equal(q,self._q):
            self.data.qpos[self.qids]=q;mujoco.mj_forward(self.model,self.data);self._q=np.array(q,copy=True)

    def near_pairs(self,q):
        self.update(q)
        return {tuple(sorted((int(c.geom1),int(c.geom2)))) for c in self.data.contact[:self.data.ncon]
                if c.dist<self.clearance+.004}

    def minimum_distance(self,q,*,nonlocal_only=False):
        self.update(q)
        return min((float(c.dist) for c in self.data.contact[:self.data.ncon]
                    if not nonlocal_only or self.pair_clearance((int(c.geom1),int(c.geom2)))==self.clearance),
                   default=self.clearance+.005)

    def minimum_margin(self,q):
        self.update(q)
        return min((float(c.dist)-self.pair_clearance((int(c.geom1),int(c.geom2)))
                    for c in self.data.contact[:self.data.ncon]),default=.005)

    def project_shoulders(self,reference):
        """Preserve every source joint except the two shoulder-roll angles."""
        reference=np.asarray(reference,dtype=float);result=reference.copy()
        self.update(reference);wrist_reference=self.data.xpos[self.wrists].copy()
        corrections=[]
        for side,index,sign in (('left',1,1),('right',6,-1)):
            def margin(q):
                self.update(q);values=[]
                for c in self.data.contact[:self.data.ncon]:
                    names=[self.model.body(int(self.model.geom_bodyid[g])).name for g in (c.geom1,c.geom2)]
                    relevant=any(name.startswith(tuple(side+'_'+part for part in ('shoulder','elbow','wrist'))) for name in names)
                    if relevant:values.append(float(c.dist)-self.pair_clearance((int(c.geom1),int(c.geom2))))
                return min(values,default=.005)
            if margin(result)>=0:
                corrections.append(0.);continue
            previous=0.;found=False
            for amount in np.arange(.02,self.max_correction+.001,.02):
                candidate=result.copy();candidate[index]=reference[index]+sign*amount
                if not self.low[index]+.02<=candidate[index]<=self.high[index]-.02:break
                if margin(candidate)>=0:
                    low,high=previous,float(amount)
                    for _ in range(10):
                        mid=(low+high)/2;candidate[index]=reference[index]+sign*mid
                        if margin(candidate)>=0:high=mid
                        else:low=mid
                    result[index]=reference[index]+sign*high;corrections.append(high);found=True;break
                previous=float(amount)
            if not found:raise ValueError('Shoulder-only bounded projection infeasible')
        self.update(result)
        if self.minimum_margin(result)<-1e-5:raise ValueError('Coupled shoulders need a different collision-free path')
        return result,{'changed':bool(any(corrections)),'iterations':0,
            'minimum_distance_m':self.minimum_distance(result),'shoulder_roll_corrections_rad':corrections,
            'maximum_joint_correction_rad':max(corrections),
            'wrist_displacement_m':np.linalg.norm(self.data.xpos[self.wrists]-wrist_reference,axis=1).tolist()}

    def project(self,reference):
        reference=np.asarray(reference,dtype=float)
        self.update(reference)
        wrist_reference=self.data.xpos[self.wrists].copy()
        baseline_min=self.minimum_distance(reference)
        if self.minimum_margin(reference)>=0:
            return reference.copy(),{'changed':False,'minimum_distance_m':baseline_min,'iterations':0}
        lower=np.maximum(self.low+.02,reference-self.max_correction)
        upper=np.minimum(self.high-.02,reference+self.max_correction)
        if np.any(lower>=upper):raise ValueError('No bounded correction interval')
        seed=reference.copy()
        pairs=self.near_pairs(reference)
        for offset in np.arange(.04,self.max_correction+.001,.04):
            seed=reference.copy();seed[1]+=offset;seed[6]-=offset;seed=np.clip(seed,lower,upper)
            pairs|=self.near_pairs(seed)
            if self.minimum_margin(seed)>=0:break
        weights=np.array([1,1,1.5,1,2]*2,dtype=float)
        wrist_weight=20.
        def objective(q):
            self.update(q);difference=q-reference
            position=self.data.xpos[self.wrists]-wrist_reference
            value=.5*np.sum(weights*difference**2)+.5*wrist_weight*np.sum(position**2)
            gradient=weights*difference
            for body,error in zip(self.wrists,position):
                jac=np.zeros((3,self.model.nv))
                mujoco.mj_jac(self.model,self.data,jac,None,self.data.xpos[body],body)
                gradient+=wrist_weight*jac[:,self.vids].T@error
            return value,gradient
        iterations=0
        for attempt in range(3):
            ordered=sorted(pairs)
            def constraints(q):
                self.update(q)
                distances={}
                for contact in self.data.contact[:self.data.ncon]:
                    key=tuple(sorted((int(contact.geom1),int(contact.geom2))))
                    distances[key]=min(distances.get(key,float('inf')),float(contact.dist))
                return np.array([distances.get(pair,self.clearance+.005)-self.pair_clearance(pair) for pair in ordered])
            result=minimize(objective,seed,jac=True,method='SLSQP',bounds=list(zip(lower,upper)),
                constraints=[{'type':'ineq','fun':constraints}],options={'maxiter':35,'ftol':1e-8})
            iterations+=result.nit;seed=result.x
            distance=self.minimum_distance(seed)
            if self.minimum_margin(seed)>=-.0001:
                self.update(seed)
                return seed,{'changed':True,'minimum_distance_m':distance,'iterations':iterations,
                    'maximum_joint_correction_rad':float(np.max(abs(seed-reference))),
                    'optimizer_success':bool(result.success),
                    'minimum_nonlocal_distance_m':self.minimum_distance(seed,nonlocal_only=True),
                    'wrist_displacement_m':np.linalg.norm(self.data.xpos[self.wrists]-wrist_reference,axis=1).tolist()}
            new_pairs=self.near_pairs(seed)
            if new_pairs<=pairs:break
            pairs|=new_pairs
        raise ValueError(f'Bounded clearance projection failed: clearance={distance:.6f}m')


def minimum_jerk(a,b,frames):
    t=np.linspace(0,1,frames)
    weight=10*t**3-15*t**4+6*t**5
    return a[None,:]+weight[:,None]*(b-a)[None,:]


def pace_curve(interpolator,end,*,speed=.35,acceleration=.7,fps=50):
    """Conservative local time scaling; do not slow every frame for one peak.

    q_ddot = q_uu*u_dot^2 + q_u*u_ddot. Each term receives half the
    acceleration budget; forward/backward passes bound the phase acceleration.
    The final discrete commands are independently measured and, if necessary,
    uniformly slowed further. Original source time always moves forward.
    """
    u=np.linspace(0,end,int(np.ceil(end*100))+1)
    q_u=interpolator.derivative(1)(u);q_uu=interpolator.derivative(2)(u)
    max_derivative=np.max(abs(q_u),axis=1)
    max_curvature=np.max(abs(q_uu),axis=1)
    phase_speed=np.minimum(1.,np.minimum(speed/np.maximum(max_derivative,1e-9),
        np.sqrt((acceleration/2)/np.maximum(max_curvature,1e-9))))
    phase_acceleration=np.minimum(10.,acceleration/(2*np.maximum(max_derivative,1e-9)))
    square=phase_speed**2
    for i in range(1,len(u)):
        square[i]=min(square[i],square[i-1]+2*min(phase_acceleration[i-1:i+1])*(u[i]-u[i-1]))
    for i in range(len(u)-2,-1,-1):
        square[i]=min(square[i],square[i+1]+2*min(phase_acceleration[i:i+2])*(u[i+1]-u[i]))
    phase_speed=np.sqrt(square)
    t=np.r_[0,np.cumsum(2*np.diff(u)/(phase_speed[:-1]+phase_speed[1:]))]
    global_scale=1.05
    for _ in range(5):
        end_time=t[-1]*global_scale
        times=np.arange(int(np.ceil(end_time*fps))+1)/fps
        query=np.interp(np.minimum(times/global_scale,t[-1]),t,u)
        values=interpolator(query)
        velocity=np.gradient(values,1/fps,axis=0)
        accel=np.gradient(velocity,1/fps,axis=0)
        correction=max(float(np.max(abs(velocity)))/speed,np.sqrt(float(np.max(abs(accel)))/acceleration),1.)
        if correction<=1.0001:break
        global_scale*=correction*1.05
    else:raise ValueError('Pacing did not meet discrete command bounds')
    return times,query,values,{'method':'local_velocity_curvature_forward_backward_phase_scaling',
        'duration_ratio':float(times[-1]/end),'extra_global_scale':global_scale,
        'minimum_phase_speed':float(np.min(phase_speed)),
        'command_peak_speed_rad_s':float(np.max(abs(velocity))),
        'command_peak_acceleration_rad_s2':float(np.max(abs(accel)))}


def prepare_arms10_dataset(output, *, catalog_path=CATALOG, model_path=MODEL_PATH,
                         clearance=.025, reference_speed=.35, reference_acceleration=.7,
                         sigma_source=.12, transition_seconds=3., projection_hz=20, include_stop=True):
    output=Path(output);catalog_path=Path(catalog_path)
    if output.exists():raise ValueError('Dataset output exists')
    if not .005<=clearance<=.05 or not 0<reference_speed<=.5 or not 0<reference_acceleration<=2:
        raise ValueError('Invalid planning parameters')
    output.mkdir(parents=True)
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    model,model_meta,_=build_model(model_path)
    projector=ClearanceProjector(model,clearance=clearance)
    neutral=NEUTRAL_ARM
    arrays={};records=[]
    items=list(catalog['clips'])
    if include_stop:
        stop_source=next(c for c in items if c['id']=='2611280005_3')
        items.append({**stop_source,'id':'derived_stop_from_2611280005_3_f486',
            'source_capture_id':stop_source['id'],'derived_static_stop_frame':486})
    for item in items:
        started=time.monotonic()
        source=(catalog_path.parent/item['candidate_reference']).resolve()
        if not source.is_relative_to(catalog_path.parent.resolve()) or sha(source)!=item['reference_sha256']:
            raise ValueError('Source reference identity mismatch')
        reference,_=load_motion(source)
        raw=np.array([frame['joint_positions'] for frame in reference['frames']],dtype=float)[:,ARM_SDK_INDICES]
        original_frames=len(raw);raw_fps=reference['fps']
        derivation=None
        if 'derived_static_stop_frame' in item:
            source_frame=item['derived_static_stop_frame']
            held=raw[source_frame].copy();held[:5]=NEUTRAL_ARM[:5]
            raw=np.repeat(held[None,:],int(3*raw_fps)+1,axis=0)
            derivation={'kind':'captured_right_arm_pose_held_three_seconds',
                'source_capture_id':item['source_capture_id'],'source_frame':source_frame,
                'source_time_seconds':source_frame/raw_fps,'left_arm':'common_simulation_neutral',
                'new_raw_recording':False,'proposed_intent':'STOP','intent_confirmed':False}
        raw_times=np.arange(len(raw))/raw_fps
        filtered=gaussian_filter1d(raw,sigma_source*raw_fps,axis=0,mode='nearest',truncate=3.)
        times=np.linspace(0,raw_times[-1],int(np.ceil(raw_times[-1]*projection_hz))+1)
        source_at=np.stack([np.interp(times,raw_times,filtered[:,j]) for j in range(10)],axis=1)
        corrected=[];changes=[]
        for index,row in enumerate(source_at):
            projected,meta=projector.project_shoulders(row)
            corrected.append(projected);changes.append(meta)
        corrected=np.asarray(corrected)
        # An upper envelope avoids reducing a necessary shoulder correction
        # while smoothing. Other joints retain the smoothed source exactly.
        correction=corrected-source_at
        radius=int(np.ceil(.3*projection_hz))
        for index,sign in ((1,1),(6,-1)):
            positive=sign*correction[:,index]
            envelope=maximum_filter1d(positive,size=2*radius+1,mode='nearest')
            correction[:,index]=sign*gaussian_filter1d(envelope,.1*projection_hz,mode='nearest',truncate=3.)
        corrected=source_at+correction
        dt=times[-1]/(len(times)-1)
        blend_frames=max(3,int(np.ceil(transition_seconds/dt))+1)
        pad_frames=max(2,int(np.ceil(1./dt)))
        prefix=np.concatenate([np.repeat(neutral[None,:],pad_frames,axis=0),minimum_jerk(neutral,corrected[0],blend_frames)[1:]])
        suffix=np.concatenate([minimum_jerk(corrected[-1],neutral,blend_frames)[1:],np.repeat(neutral[None,:],pad_frames,axis=0)])
        joined=np.concatenate([prefix,corrected[1:],suffix])
        joined=gaussian_filter1d(joined,.08/dt,axis=0,mode='nearest',truncate=3.)
        # A collision-free endpoint does not make a joint-space transition
        # collision-free. Project the complete neutral/motion/return path too.
        joined_before=joined.copy()
        joined_projected=np.array([projector.project_shoulders(row)[0] for row in joined])
        connection_correction=joined_projected-joined
        for index,sign in ((1,1),(6,-1)):
            envelope=maximum_filter1d(sign*connection_correction[:,index],size=2*radius+1,mode='nearest')
            connection_correction[:,index]=sign*gaussian_filter1d(envelope,.1/dt,mode='nearest',truncate=3.)
        joined=joined+connection_correction
        connection_adjustment=float(np.max(abs(joined-joined_before)))
        joined=gaussian_filter1d(joined,.08/dt,axis=0,mode='nearest',truncate=3.)
        source_t=np.arange(len(joined))*dt
        interpolator=PchipInterpolator(source_t,joined,axis=0)
        final_times,query,target,pacing=pace_curve(interpolator,source_t[-1],speed=reference_speed,acceleration=reference_acceleration)
        scale=pacing['duration_ratio']
        velocities=np.gradient(target,.02,axis=0)
        accelerations=np.gradient(velocities,.02,axis=0)
        min_distance=min(projector.minimum_distance(row) for row in target)
        min_nonlocal=min(projector.minimum_distance(row,nonlocal_only=True) for row in target)
        if min_distance<0 or min_nonlocal<.005:
            raise ValueError(f'{item["id"]}: final smoothed target clearance failed: all={min_distance}, nonlocal={min_nonlocal}')
        low,high=model.jnt_range[projector.jids].T
        if np.any(target<low+.01) or np.any(target>high-.01):raise ValueError('Reference violates model limits')
        correction=corrected-source_at
        key=f'clip_{len(records)}';arrays[key]=target.astype(np.float32)
        arrays[key+'_source_phase']=np.clip((query-(len(prefix)-1)*dt)/max(times[-1],1e-8),0,1).astype(np.float32)
        projection_path=output/(item['id']+'_projection.npz')
        np.savez_compressed(projection_path,source_time=times,smoothed_source=source_at,corrected=corrected)
        record={'id':item['id'],'array_key':key,'source_phase_key':key+'_source_phase',
            'source_capture_id':item.get('source_capture_id',item['id']),'derivation':derivation,
            'source_archive_sha256':item['archive_sha256'],'source_reference_sha256':item['reference_sha256'],
            'source_fps':raw_fps,'source_frames':original_frames,'derived_reference_frames':len(raw),
            'source_duration_seconds':float((original_frames-1)/raw_fps),
            'fps':50,'frames':len(target),'duration_seconds':float(final_times[-1]),'time_scale':scale,
            'pacing':pacing,
            'neutral_transition_seconds_before_scaling':transition_seconds,
            'connection_projection_maximum_joint_change_rad':connection_adjustment,
            'motion_start_seconds':float(np.interp((len(prefix)-1)*dt,query,final_times)),
            'motion_end_seconds':float(np.interp((len(prefix)-1)*dt+times[-1],query,final_times)),
            'source_smoothing_sigma_seconds':sigma_source,
            'projection_method':'shoulder_roll_only_minimum_clearance_then_smooth_upper_envelope',
            'projection_clearance_target_m':clearance,'final_minimum_model_clearance_m':float(min_distance),
            'final_minimum_nonlocal_clearance_m':float(min_nonlocal),
            'connected_body_clearance_target_m':.001,
            'projection_frames_changed':sum(c['changed'] for c in changes),
            'projection_maximum_joint_change_rad':float(np.max(abs(correction))),
            'projection_rms_joint_change_rad':float(np.sqrt(np.mean(correction**2))),
            'projection_maximum_wrist_displacement_m':max(max(c.get('wrist_displacement_m',[0])) for c in changes),
            'reference_peak_speed_rad_s':float(np.max(abs(velocities))),
            'reference_peak_acceleration_rad_s2':float(np.max(abs(accelerations))),
            'projection_file':projection_path.name,'projection_sha256':sha(projection_path),
            'signal_intent':'unassigned','source_mapping_verified':False,
            'processing_seconds':time.monotonic()-started}
        records.append(record)
        print(json.dumps({k:record[k] for k in ('id','frames','duration_seconds','final_minimum_model_clearance_m',
            'projection_maximum_joint_change_rad','projection_maximum_wrist_displacement_m','processing_seconds')}),flush=True)
    dataset_path=output/'dataset.npz';np.savez_compressed(dataset_path,**arrays)
    report={'format':'g1_arms10_tracking_dataset/v1','profile':'g1_23_arms10','fps':50,
        'joint_names':list(ARM_NAMES),'source_catalog_sha256':sha(catalog_path),'dataset_sha256':sha(dataset_path),
        'neutral_arm_pose':neutral.tolist(),'locked_lower_body_pose':NEUTRAL[:13].tolist(),
        'model':model_meta,'clips':records,'source_files_modified':False,'source_mapping_verified':False,
        'training_performed':False,'robot_execution_allowed':False,
        'dropped_source_joint_names':[JOINT_NAMES[i] for i in (20,21,27,28)],
        'source_adaptation':'Shared named ten arm coordinates; source wrist pitch/yaw unavailable on native 23-DOF hardware',
        'scope':'Collision-adjusted source-derived reference, arms only; joint/time changes explicitly reported',
        'limits_status':'Project experiment choices, not manufacturer safety limits'}
    (output/'dataset.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def load_arms10_dataset(path):
    path=Path(path);report=json.loads((path/'dataset.json').read_text(encoding='utf-8'))
    if report.get('format')!='g1_arms10_tracking_dataset/v1' or report.get('dataset_sha256')!=sha(path/'dataset.npz'):
        raise ValueError('Arms dataset identity mismatch')
    if report.get('profile')!='g1_23_arms10' or tuple(report['joint_names'])!=ARM_NAMES or report['fps']!=50 or report.get('robot_execution_allowed') is not False:
        raise ValueError('Invalid arms dataset contract')
    with np.load(path/'dataset.npz',allow_pickle=False) as archive:
        arrays=[np.array(archive[c['array_key']],dtype=float) for c in report['clips']]
        phases=[np.array(archive[c['source_phase_key']],dtype=float) for c in report['clips']]
    for clip,q,phase in zip(report['clips'],arrays,phases):
        if q.shape!=(clip['frames'],10) or phase.shape!=(clip['frames'],) or not np.isfinite(q).all():raise ValueError('Invalid arms arrays')
        if not np.isfinite(phase).all() or np.any(np.diff(phase)<0) or np.any((phase<0)|(phase>1)):raise ValueError('Invalid source phase')
    return report,arrays,phases


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--clearance',type=float,default=.025)
    args=p.parse_args();prepare_arms10_dataset(args.output,clearance=args.clearance)
