"""Prepare source-wrist-priority references, then pace for physical learning."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.interpolate import PchipInterpolator
from arms_dataset import CATALOG,ClearanceProjector,minimum_jerk,pace_curve
from arms_model import NEUTRAL,ARM_NAMES,build_model,sha
from arms_ik import WristPriorityProjector
from motion_contract import load_motion


def prepare(output,*,clearance=.020,source_sigma=.12,projection_hz=20,crops=None,node_cache=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    catalog=json.loads(CATALOG.read_text(encoding='utf8'));model,model_meta,_=build_model()
    planner=WristPriorityProjector(model,clearance=clearance);neutral=NEUTRAL[15:]
    items=list(catalog['clips']);source3=next(c for c in items if c['id']=='2611280005_3')
    items.append({**source3,'id':'derived_stop_from_2611280005_3_f486','source_capture_id':source3['id'],'derived_static_stop_frame':486})
    arrays={};records=[]
    for item in items:
        started=time.monotonic();source=CATALOG.parent/item['candidate_reference']
        if sha(source)!=item['reference_sha256']:raise ValueError('Source hash mismatch')
        recording,_=load_motion(source);raw=np.array([f['joint_positions'] for f in recording['frames']])[:,15:]
        source_frames=len(raw);fps=recording['fps'];derivation=None;source_first=0;source_last=len(raw)-1
        if 'derived_static_stop_frame' in item:
            held=raw[item['derived_static_stop_frame']].copy();held[:7]=neutral[:7]
            raw=np.repeat(held[None,:],int(3*fps)+1,axis=0)
            derivation={'kind':'captured_right_arm_pose_held_three_seconds','source_capture_id':source3['id'],
                'source_frame':486,'source_time_seconds':486/fps,'left_arm':'common_simulation_neutral',
                'new_raw_recording':False,'proposed_intent':'STOP','intent_confirmed':False}
        elif crops and item['id'] in crops:
            source_first,source_last=crops[item['id']]
            if not 0<=source_first<source_last<source_frames:raise ValueError('Invalid source excerpt')
            raw=raw[source_first:source_last+1]
        times_raw=np.arange(len(raw))/fps
        smoothed=gaussian_filter1d(raw,source_sigma*fps,axis=0,mode='nearest',truncate=3.)
        times=np.linspace(0,times_raw[-1],int(np.ceil(times_raw[-1]*projection_hz))+1)
        source_at=np.stack([np.interp(times,times_raw,smoothed[:,j]) for j in range(14)],axis=1)
        adapted=[];metas=[];previous=None;last_source=None
        cache=Path(node_cache)/(item['id']+'_IK_nodes.npz') if node_cache else None
        if cache and cache.is_file():
            with np.load(cache,allow_pickle=False) as values:
                if not np.array_equal(values['source'],source_at) or not np.array_equal(values['time'],times):raise ValueError('IK node cache source mismatch')
                adapted=np.array(values['adapted'])
            if adapted.shape!=source_at.shape or not np.isfinite(adapted).all():raise ValueError('IK node cache shape mismatch')
            metas=json.loads(cache.with_suffix('.json').read_text(encoding='utf8'))
            if len(metas)!=len(source_at):raise ValueError('IK cache diagnostic mismatch')
        else:
            for index,row in enumerate(source_at):
                seed=None if previous is None else previous+row-last_source
                q,meta=planner.project_wrist_priority(row,previous=seed)
                adapted.append(q);metas.append(meta);previous=q;last_source=row
                if index%50==0:
                    progress={'id':item['id'],'frame':index,'total':len(source_at),'elapsed_seconds':round(time.monotonic()-started,2)}
                    (output/'progress.json').write_text(json.dumps(progress,indent=2),encoding='utf8')
                    print(json.dumps(progress),flush=True)
        adapted=np.asarray(adapted)
        # Persist solver output before path checks so a rejected interpolation
        # remains inspectable, without pretending it is a valid dataset.
        np.savez_compressed(output/(item['id']+'_IK_nodes.npz'),source=source_at,adapted=adapted,time=times)
        (output/(item['id']+'_IK_nodes.json')).write_text(json.dumps(metas,indent=2,allow_nan=False)+'\n',encoding='utf8')
        adapted=gaussian_filter1d(adapted,.08*projection_hz,axis=0,mode='nearest',truncate=3.)
        # Smoothing must be rechecked; only deficient points are replanned.
        repaired=0
        for index,q in enumerate(adapted.copy()):
            if planner.minimum_margin(q)<-.001:
                adapted[index],_=planner.project_wrist_priority(source_at[index],previous=q);repaired+=1
        dt=times[-1]/(len(times)-1);blend=int(np.ceil(2./dt))+1;pad=max(2,int(np.ceil(.5/dt)))
        prefix=np.concatenate([np.repeat(neutral[None,:],pad,axis=0),minimum_jerk(neutral,adapted[0],blend)[1:]])
        suffix=np.concatenate([minimum_jerk(adapted[-1],neutral,blend)[1:],np.repeat(neutral[None,:],pad,axis=0)])
        path=np.concatenate([prefix,adapted[1:],suffix]);before=path.copy()
        # Connection paths are not source motion, but still require clearance.
        connection_count=0
        for index,q in enumerate(path.copy()):
            if index<len(prefix) or index>=len(prefix)+len(adapted)-1:
                if planner.minimum_margin(q)<0:
                    path[index],_=planner.project_wrist_priority(q);connection_count+=1
        # Smooth only connection joins lightly, then inspect every paced frame.
        path=gaussian_filter1d(path,.04/dt,axis=0,mode='nearest',truncate=3.)
        source_t=np.arange(len(path))*dt;interpolator=PchipInterpolator(source_t,path,axis=0)
        # Feasible isolated IK nodes can connect through the body. Inspect
        # dense interpolated configurations, repair only the shoulder rolls,
        # and retain a smoothed outward envelope of these additional repairs.
        dense_t=np.linspace(0,source_t[-1],int(np.ceil(source_t[-1]*50))+1)
        dense=interpolator(dense_t);dense_before=dense.copy();repair_count=0
        for repair_round in range(3):
            repairs=np.zeros_like(dense)
            for index,q in enumerate(dense):
                if planner.minimum_distance(q)<0 or planner.minimum_distance(q,nonlocal_only=True)<.012:
                    projected,_=planner.project_shoulders(q);repairs[index]=projected-q;repair_count+=1
            if not np.any(repairs):break
            for joint,sign in ((1,1),(8,-1)):
                envelope=maximum_filter1d(sign*repairs[:,joint],size=11,mode='nearest')
                repairs[:,joint]=sign*gaussian_filter1d(envelope,1.5,mode='nearest',truncate=3.)
            dense+=repairs
        interpolator=PchipInterpolator(dense_t,dense,axis=0)
        final_times,query,targets,pacing=pace_curve(interpolator,source_t[-1],speed=.4,acceleration=.7)
        distances=np.array([planner.minimum_distance(q) for q in targets])
        remote=np.array([planner.minimum_distance(q,nonlocal_only=True) for q in targets])
        if np.min(distances)<0 or np.min(remote)<.005:
            np.savez_compressed(output/(item['id']+'_failed_path.npz'),targets=targets,distances=distances,remote=remote,query=query)
            raise ValueError(f'{item["id"]}: interpolated clearance failed: {min(distances):.6f}, {min(remote):.6f}')
        if np.any(targets<planner.low+.015) or np.any(targets>planner.high-.015):raise ValueError('Final IK path violates joint margins')
        key='clip_'+str(len(records));arrays[key]=targets.astype(np.float32)
        local_phase=np.clip((query-(len(prefix)-1)*dt)/max(times[-1],1e-8),0,1)
        phase=local_phase if derivation else (source_first+local_phase*(source_last-source_first))/(source_frames-1)
        arrays[key+'_source_phase']=phase.astype(np.float32)
        projection=output/(item['id']+'_projection.npz')
        np.savez_compressed(projection,source_time=times+source_first/fps,smoothed_source=source_at,corrected=adapted)
        diagnostics=output/(item['id']+'_IK.json');diagnostics.write_text(json.dumps(metas,indent=2,allow_nan=False)+'\n',encoding='utf8')
        velocity=np.diff(targets,axis=0)*50;acceleration=np.diff(velocity,axis=0)*50
        correction=adapted-source_at
        record={'id':item['id'],'source_capture_id':item.get('source_capture_id',item['id']),'derivation':derivation,
            'array_key':key,'source_phase_key':key+'_source_phase','source_archive_sha256':item['archive_sha256'],
            'source_reference_sha256':item['reference_sha256'],'source_fps':fps,'source_frames':source_frames,
            'source_duration_seconds':(source_frames-1)/fps,'derived_reference_frames':len(raw),
            'source_excerpt_frames':[source_first,source_last] if not derivation else None,
            'fps':50,'frames':len(targets),'duration_seconds':float(final_times[-1]),'pacing':pacing,
            'source_smoothing_sigma_seconds':source_sigma,'projection_method':'wrist_priority_multi_joint_collision_constrained_IK',
            'projection_clearance_target_m':clearance,'final_minimum_model_clearance_m':float(np.min(distances)),
            'final_minimum_nonlocal_clearance_m':float(np.min(remote)),'connected_body_clearance_target_m':.001,
            'projection_maximum_joint_change_rad':float(np.max(abs(correction))),
            'projection_rms_joint_change_rad':float(np.sqrt(np.mean(correction**2))),
            'projection_maximum_wrist_displacement_m':max(max(v['wrist_error_m']) for v in metas),
            'projection_fallback_frames':sum(v['method']=='shoulder_feasible_seed' for v in metas),
            'projection_smoothing_repair_frames':repaired,'connection_adjusted_frames':connection_count,
            'interpolated_path_repair_frames':repair_count,
            'interpolated_path_max_extra_roll_rad':float(np.max(abs(dense-dense_before))),
            'connection_projection_maximum_joint_change_rad':float(np.max(abs(path-before))),
            'reference_peak_speed_rad_s':float(np.max(abs(velocity))),
            'reference_peak_acceleration_rad_s2':float(np.max(abs(acceleration))),
            'motion_start_seconds':float(np.interp((len(prefix)-1)*dt,query,final_times)),
            'motion_end_seconds':float(np.interp((len(prefix)-1)*dt+times[-1],query,final_times)),
            'projection_file':projection.name,'projection_sha256':sha(projection),
            'IK_diagnostics_file':diagnostics.name,'IK_diagnostics_sha256':sha(diagnostics),
            'signal_intent':'unassigned','source_mapping_verified':False,'processing_seconds':time.monotonic()-started}
        records.append(record)
        print(json.dumps({k:record[k] for k in ('id','frames','duration_seconds','projection_maximum_wrist_displacement_m','projection_fallback_frames','processing_seconds')}),flush=True)
    arraypath=output/'dataset.npz';np.savez_compressed(arraypath,**arrays)
    report={'format':'g1_arms_tracking_dataset/v2','profile':'g1_29_arms14','fps':50,'joint_names':list(ARM_NAMES),
        'source_catalog_sha256':sha(CATALOG),'dataset_sha256':sha(arraypath),'neutral_arm_pose':neutral.tolist(),
        'locked_lower_body_pose':NEUTRAL[:15].tolist(),'model':model_meta,'clips':records,
        'source_files_modified':False,'source_mapping_verified':False,'training_performed':False,'robot_execution_allowed':False,
        'scope':'New wrist-priority IK references; all source archives untouched; subsequent physics RL required',
        'limits_status':'Project screening values, not manufacturer safe limits'}
    (output/'dataset.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--crops',type=Path);parser.add_argument('--node-cache',type=Path);args=parser.parse_args()
    prepare(args.output,crops=json.loads(args.crops.read_text(encoding='utf8')) if args.crops else None,node_cache=args.node_cache)
