"""Measure source-versus-conditioned and learned motion at matched capture time.

Positions are expressed in the torso frame, so suppressing source waist/root
motion is explicit rather than disguised as an arm tracking discrepancy.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.signal import find_peaks
from arms_dataset import load_arms_dataset,CATALOG
from arms_model import build_model,named_indices,MODEL_PATH,ARM_NAMES,NEUTRAL
from motion_contract import JOINT_NAMES,load_motion
from arms_evaluation import digest
from physics_model_reference import resolve_physics_model


def wrist_positions(model,data,q,names):
    jids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name) for name in names])
    qids=model.jnt_qposadr[jids]
    torso=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'torso_link')
    wrists=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_wrist_yaw_link') for s in ('left','right')]
    shoulders=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_shoulder_pitch_link') for s in ('left','right')]
    output=[]
    for row in q:
        data.qpos[qids]=row;mujoco.mj_forward(model,data)
        centre=np.mean(data.xpos[shoulders],axis=0)
        rotation=data.xmat[torso].reshape(3,3)
        output.append((data.xpos[wrists]-centre)@rotation)
    return np.array(output)


def compare_wrist_series(source,other):
    d=np.linalg.norm(source-other,axis=2)
    result={}
    for i,side in enumerate(('left','right')):
        source_range=np.ptp(source[:,i],axis=0);other_range=np.ptp(other[:,i],axis=0)
        correlations=[]
        for axis in range(3):
            a,b=source[:,i,axis],other[:,i,axis]
            correlations.append(float(np.corrcoef(a,b)[0,1]) if np.std(a)>.01 and np.std(b)>.01 else None)
        result[side]={'rms_displacement_m':float(np.sqrt(np.mean(d[:,i]**2))),
            'maximum_displacement_m':float(np.max(d[:,i])),'p95_displacement_m':float(np.percentile(d[:,i],95)),
            'source_xyz_range_m':source_range.tolist(),'candidate_xyz_range_m':other_range.tolist(),
            'xyz_temporal_correlation':correlations}
    return result


def analyze(dataset_dir,output,*,run=None):
    dataset_dir=Path(dataset_dir);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dataset,refs,phases=load_arms_dataset(dataset_dir)
    catalog=json.loads(CATALOG.read_text(encoding='utf8'));byid={c['id']:c for c in catalog['clips']}
    original=mujoco.MjModel.from_xml_path(str(MODEL_PATH));originaldata=mujoco.MjData(original)
    physics_model=dataset.get('physics_model')
    model_path=resolve_physics_model(physics_model,profile='g1_29_arms14') if physics_model is not None else MODEL_PATH
    fixed,meta,_=build_model(model_path);fixeddata=mujoco.MjData(fixed)
    reports=[]
    for clip,ref,phase in zip(dataset['clips'],refs,phases):
        item=byid[clip['source_capture_id']];path=CATALOG.parent/item['candidate_reference']
        raw,_=load_motion(path);rawq=np.array([f['joint_positions'] for f in raw['frames']])
        if clip['derivation']:
            source=rawq[clip['derivation']['source_frame']].copy();source[15:22]=NEUTRAL[15:22]
            rawq=np.repeat(source[None,:],301,axis=0)
        time=np.arange(len(ref))*.02
        mask=(time>=clip['motion_start_seconds'])&(time<=clip['motion_end_seconds'])
        query=phase[mask]*(len(rawq)-1)
        sourceq=np.stack([np.interp(query,np.arange(len(rawq)),rawq[:,j]) for j in range(29)],axis=1)
        sourcew=wrist_positions(original,originaldata,sourceq,JOINT_NAMES)
        conditionw=wrist_positions(fixed,fixeddata,ref[mask],ARM_NAMES)
        record={'id':clip['id'],'source_archive_sha256':clip['source_archive_sha256'],
            'comparison_frame':'torso rotation, origin at shoulder midpoint; source root/waist rotation removed',
            'matched_source_frames':int(mask.sum()),'conditioned_vs_raw_capture':compare_wrist_series(sourcew,conditionw),
            'max_arm_joint_difference_rad':float(np.max(abs(sourceq[:,15:]-ref[mask]))),
            'fidelity_confirmed':False,'source_sign_confirmed':False}
        save={'source_phase':phase[mask],'time':time[mask],'raw_wrist_xyz':sourcew,'conditioned_wrist_xyz':conditionw}
        if run:
            rollout_path=Path(run)/'rollouts'/(clip['id']+'.npz')
            with np.load(rollout_path,allow_pickle=False) as archive:
                actual=np.array(archive['actual_q']);commands=np.array(archive['commands'])
            if len(actual)!=len(ref):raise ValueError('Incomplete or mismatched learned rollout')
            learnedw=wrist_positions(fixed,fixeddata,actual[mask],ARM_NAMES)
            record['learned_vs_raw_capture']=compare_wrist_series(sourcew,learnedw)
            record['learned_rollout_sha256']=digest(rollout_path)
            save.update(learned_wrist_xyz=learnedw,learned_commands=commands[mask])
        np.savez_compressed(output/(clip['id']+'_aligned.npz'),**save)
        reports.append(record)
    report={'format':'g1_arms_source_fidelity/v1','dataset_sha256':digest(dataset_dir/'dataset.json'),
        'physics_model':physics_model,
        'model':meta,'clips':reports,'raw_capture_preserved':True,'source_mapping_verified':False,
        'scope':'Geometric and time-series comparison under unconfirmed GMR layout; not a crane signal label validation'}
    (output/'fidelity.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--run',type=Path)
    args=parser.parse_args();result=analyze(args.dataset,args.output,run=args.run)
    print(json.dumps([{c['id']:{side:round(c['conditioned_vs_raw_capture'][side]['maximum_displacement_m'],3) for side in ('left','right')}} for c in result['clips']]))
