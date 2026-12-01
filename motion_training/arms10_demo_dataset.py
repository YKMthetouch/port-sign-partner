# Native23 ten arm variant; source arms_demo_dataset.py SHA256 2827a2ef2fac158ecd7a56366eaffd76be8ad8532c3a3d486b1de5be4c92855b
"""A traceable shorter demonstration excerpt, never a replacement of captures.

Meaningful source windows were selected by dense hand-sign analysis. They
preserve lateral/vertical repetitions and the final overhead approach/hold.
IK correction is smoothed separately from the source gesture waveform.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.interpolate import PchipInterpolator
from arms10_dataset import CATALOG,ClearanceProjector,minimum_jerk
from arms10_pacing import pace_curve
from arms10_model import NEUTRAL,NEUTRAL_ARM,ARM_SDK_INDICES,ARM_NAMES,build_model,sha
from motion_contract import load_motion,JOINT_NAMES

CROPS={'2611280003_1':(190,740),'2611280004_2':(390,1070),
    '2611280005_3':(340,870),'2611280006_4':(250,760),
    '2611280008_6':(700,1160),'2611280009_7':(230,510)}


def read_nodes(directory,identifier,*,wait_seconds=0):
    start=time.monotonic();path=Path(directory)/(identifier+'_IK_nodes.npz');meta=path.with_suffix('.json')
    while True:
        if path.is_file() and meta.is_file():
            try:
                with np.load(path,allow_pickle=False) as archive:
                    result={key:np.array(archive[key]) for key in ('source','adapted','time')}
                json.loads(meta.read_text(encoding='utf8'))
                if any(not np.isfinite(v).all() for v in result.values()):raise ValueError('Nonfinite IK nodes')
                return result,sha(path)
            except (OSError,ValueError,EOFError):
                if time.monotonic()-start>=wait_seconds:raise
        if time.monotonic()-start>=wait_seconds:raise ValueError('IK node cache not complete: '+identifier)
        time.sleep(3)


def repair_path(planner,path,dt):
    times=np.arange(len(path))*dt;dense_t=np.linspace(0,times[-1],int(np.ceil(times[-1]*50))+1)
    dense=PchipInterpolator(times,path,axis=0)(dense_t);before=dense.copy();count=0
    for _ in range(5):
        changes=np.zeros_like(dense)
        for index,q in enumerate(dense):
            if planner.minimum_distance(q)<.001 or planner.minimum_distance(q,nonlocal_only=True)<.015:
                projected,_=planner.project_shoulders(q);changes[index]=projected-q;count+=1
        if not np.any(changes):break
        for j,sign in ((1,1),(6,-1)):
            outward=maximum_filter1d(sign*changes[:,j],size=15,mode='nearest')
            changes[:,j]=sign*gaussian_filter1d(outward,2.,mode='nearest',truncate=3.)
        dense+=changes
    return dense_t,dense,{'frames_repaired':count,'maximum_extra_shoulder_roll_rad':float(np.max(abs(dense-before)))}


def prepare(node_cache,output,*,wait_seconds=0,hold_inactive=True):
    node_cache=Path(node_cache);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    catalog=json.loads(CATALOG.read_text(encoding='utf8'));model,model_meta,_=build_model()
    cache_manifest_path=node_cache/'nodes_manifest.json'
    cache_manifest=json.loads(cache_manifest_path.read_text(encoding='utf8'))
    if (cache_manifest.get('format')!='g1_native23_wrist_priority_IK_nodes/v1'
        or cache_manifest.get('profile')!='g1_23_arms10'
        or tuple(cache_manifest.get('joint_names',[]))!=ARM_NAMES
        or cache_manifest.get('model',{}).get('derived_model_sha256')!=model_meta['derived_model_sha256']
        or cache_manifest.get('source_catalog_sha256')!=sha(CATALOG)
        or cache_manifest.get('source_sigma_seconds')!=.12
        or cache_manifest.get('projection_hz')!=20):
        raise ValueError('Native23 IK cache identity mismatch')
    cache_records={c['id']:c for c in cache_manifest['clips']}
    planner=ClearanceProjector(model,clearance=.025,max_correction=.65);neutral=NEUTRAL_ARM
    arrays={};records=[];source3=next(c for c in catalog['clips'] if c['id']=='2611280005_3')
    items=list(catalog['clips'])+[dict(source3,id='derived_stop_from_2611280005_3_f486',source_capture_id=source3['id'],stop=True)]
    for item in items:
        source_path=CATALOG.parent/item['candidate_reference']
        if sha(source_path)!=item['reference_sha256']:raise ValueError('Source reference mismatch')
        reference,_=load_motion(source_path);raw=np.array([f['joint_positions'] for f in reference['frames']])[:,ARM_SDK_INDICES]
        source_frames=len(raw);fps=reference['fps'];derivation=None;cache_sha=None
        if item.get('stop'):
            held=raw[486].copy();held[:5]=neutral[:5];source_at=np.repeat(held[None,:],61,axis=0)
            adapted=source_at.copy();times=np.arange(61)/20;first=last=486
            derivation={'kind':'captured_right_arm_pose_held_three_seconds','source_capture_id':source3['id'],
                'source_frame':486,'source_time_seconds':486/fps,'left_arm':'common_simulation_neutral',
                'new_raw_recording':False,'proposed_intent':'STOP','intent_confirmed':False}
        else:
            cached,cache_sha=read_nodes(node_cache,item['id'],wait_seconds=wait_seconds)
            cached_meta=cache_records[item['id']]
            if (cache_sha!=cached_meta['nodes_sha256']
                or cached_meta['source_reference_sha256']!=item['reference_sha256']
                or sha(node_cache/(item['id']+'_IK_nodes.json'))!=cached_meta['diagnostics_sha256']):
                raise ValueError('Native23 IK cache content mismatch')
            full_times=np.arange(len(raw))/fps
            expected=gaussian_filter1d(raw,.12*fps,axis=0,mode='nearest',truncate=3.)
            expected=np.stack([np.interp(cached['time'],full_times,expected[:,j]) for j in range(10)],axis=1)
            if not np.allclose(expected,cached['source'],atol=1e-10,rtol=0):raise ValueError('Cached IK source does not match original')
            first,last=CROPS[item['id']]
            absolute=np.linspace(first/fps,last/fps,int(np.ceil((last-first)/fps*20))+1)
            source_at=np.stack([np.interp(absolute,cached['time'],cached['source'][:,j]) for j in range(10)],axis=1)
            corrected=np.stack([np.interp(absolute,cached['time'],cached['adapted'][:,j]) for j in range(10)],axis=1)
            # Filter the IK correction rather than attenuating repetitions in
            # the captured wrist/arm waveform a second time.
            correction=gaussian_filter1d(corrected-source_at,.25*20,axis=0,mode='nearest',truncate=3.)
            adapted=source_at+correction;times=absolute-absolute[0]
        inactive=None
        if hold_inactive and item['id'] in tuple(CROPS)[:4]:
            # This is a disclosed excerpt adaptation: the non-signalling left
            # arm holds the median of its own captured/rest-adapted posture.
            adapted[:,:5]=np.median(adapted[:,:5],axis=0)
            inactive={'side':'left','method':'hold_componentwise_median_of_IK_adapted_excerpt',
                'pose':adapted[0,:5].tolist(),'source_arm_still_available_in_original':True}
        dt=times[-1]/(len(times)-1);blend=int(np.ceil(2./dt))+1;pad=max(2,int(np.ceil(.4/dt)))
        prefix=np.concatenate([np.repeat(neutral[None,:],pad,axis=0),minimum_jerk(neutral,adapted[0],blend)[1:]])
        suffix=np.concatenate([minimum_jerk(adapted[-1],neutral,blend)[1:],np.repeat(neutral[None,:],pad,axis=0)])
        path=np.concatenate([prefix,adapted[1:],suffix])
        dense_t,dense,repair=repair_path(planner,path,dt)
        interpolator=PchipInterpolator(dense_t,dense,axis=0)
        final_times,query,targets,pacing=pace_curve(interpolator,dense_t[-1],speed=.4,acceleration=.7)
        distance=min(planner.minimum_distance(q) for q in targets)
        remote=min(planner.minimum_distance(q,nonlocal_only=True) for q in targets)
        if distance<0 or remote<.005 or np.any(targets<planner.low+.015) or np.any(targets>planner.high-.015):
            np.savez_compressed(output/(item['id']+'_failed.npz'),targets=targets,query=query)
            raise ValueError(f'{item["id"]}: demo path violates clearance/limits: {distance}, {remote}')
        key='clip_'+str(len(records));arrays[key]=targets.astype(np.float32)
        local=np.clip((query-(len(prefix)-1)*dt)/max(times[-1],1e-9),0,1)
        arrays[key+'_source_phase']=(local if item.get('stop') else (first+local*(last-first))/(source_frames-1)).astype(np.float32)
        projection=output/(item['id']+'_projection.npz')
        np.savez_compressed(projection,source_time=times+first/fps,smoothed_source=source_at,corrected=adapted)
        velocity=np.diff(targets,axis=0)*50;acceleration=np.diff(velocity,axis=0)*50
        record={'id':item['id'],'source_capture_id':item.get('source_capture_id',item['id']),
            'array_key':key,'source_phase_key':key+'_source_phase','derivation':derivation,
            'source_archive_sha256':item['archive_sha256'],'source_reference_sha256':item['reference_sha256'],
            'IK_node_sha256':cache_sha,'source_excerpt_frames':[first,last],
            'source_fps':fps,'source_frames':source_frames,'source_duration_seconds':(source_frames-1)/fps,
            'derived_reference_frames':len(source_at),'fps':50,'frames':len(targets),'duration_seconds':float(final_times[-1]),
            'inactive_arm_adaptation':inactive,'pacing':pacing,'dense_path_repair':repair,
            'motion_start_seconds':float(np.interp((len(prefix)-1)*dt,query,final_times)),
            'motion_end_seconds':float(np.interp((len(prefix)-1)*dt+times[-1],query,final_times)),
            'final_minimum_model_clearance_m':distance,'final_minimum_nonlocal_clearance_m':remote,
            'reference_peak_speed_rad_s':float(np.max(abs(velocity))),
            'reference_peak_acceleration_rad_s2':float(np.max(abs(acceleration))),
            'projection_file':projection.name,'projection_sha256':sha(projection),
            'source_mapping_verified':False,'signal_intent':'unassigned'}
        records.append(record)
        print(json.dumps({k:record[k] for k in ('id','frames','duration_seconds','dense_path_repair')}),flush=True)
    arraypath=output/'dataset.npz';np.savez_compressed(arraypath,**arrays)
    report={'format':'g1_arms10_tracking_dataset/v1','profile':'g1_23_arms10','fps':50,'joint_names':list(ARM_NAMES),
        'source_catalog_sha256':sha(CATALOG),'dataset_sha256':sha(arraypath),'neutral_arm_pose':neutral.tolist(),
        'IK_cache_manifest_sha256':sha(cache_manifest_path),
        'locked_lower_body_pose':NEUTRAL[:13].tolist(),'model':model_meta,'clips':records,
        'dropped_source_joint_names':[JOINT_NAMES[i] for i in (20,21,27,28)],
        'source_adaptation':'Native23 shared ten arm joints; distal wrist pitch/yaw and orientation unavailable',
        'source_files_modified':False,'source_mapping_verified':False,'training_performed':False,'robot_execution_allowed':False,
        'scope':'Explicit source excerpts, smoothed wrist-priority IK corrections, optional held inactive arm, collision-reviewed neutral transitions; physics RL still required'}
    (output/'dataset.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--node-cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--wait-seconds',type=int,default=0)
    parser.add_argument('--retain-inactive-motion',action='store_true');args=parser.parse_args()
    prepare(args.node_cache,args.output,wait_seconds=args.wait_seconds,hold_inactive=not args.retain_inactive_motion)
