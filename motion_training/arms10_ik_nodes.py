"""Native23 source wrist-roll preserving IK nodes for later physical RL.

This is geometric planning only; it never creates a deployment approval.
The six provided recordings remain untouched. Native wrist pitch/yaw do not
exist and are not synthesized as though present on 23-DOF hardware.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from arms10_dataset import CATALOG
from arms10_model import ARM_NAMES, ARM_SDK_INDICES, build_model, sha
from arms10_ik import WristPriorityProjector
from motion_contract import load_motion


def prepare(output: Path, *, projection_hz=20, source_sigma=.12):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    catalog=json.loads(CATALOG.read_text(encoding='utf8'))
    model,model_meta,_=build_model()
    planner=WristPriorityProjector(model,clearance=.020,max_correction=.65)
    records=[]
    for item in catalog['clips']:
        started=time.monotonic(); source=CATALOG.parent/item['candidate_reference']
        if sha(source)!=item['reference_sha256']: raise ValueError('Source reference hash mismatch')
        reference,_=load_motion(source)
        raw=np.array([f['joint_positions'] for f in reference['frames']])[:,ARM_SDK_INDICES]
        fps=reference['fps']; source_times=np.arange(len(raw))/fps
        smooth=gaussian_filter1d(raw,source_sigma*fps,axis=0,mode='nearest',truncate=3.)
        times=np.linspace(0,source_times[-1],int(np.ceil(source_times[-1]*projection_hz))+1)
        sampled=np.stack([np.interp(times,source_times,smooth[:,j]) for j in range(10)],axis=1)
        rows=[]; diagnostics=[]; previous=None; last_source=None
        for i,row in enumerate(sampled):
            seed=None if previous is None else previous+row-last_source
            result,meta=planner.project_wrist_priority(row,previous=seed)
            if result.shape!=(10,) or not np.isfinite(result).all(): raise ValueError('Invalid IK result')
            rows.append(result); diagnostics.append(meta); previous=result; last_source=row
            if i%50==0:
                progress={'id':item['id'],'frame':i,'total':len(sampled),'elapsed_seconds':round(time.monotonic()-started,2)}
                (output/'progress.json').write_text(json.dumps(progress,indent=2),encoding='utf8')
                print(json.dumps(progress),flush=True)
        path=output/(item['id']+'_IK_nodes.npz')
        np.savez_compressed(path,source=sampled,adapted=np.asarray(rows),time=times)
        path.with_suffix('.json').write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+'\n',encoding='utf8')
        record={'id':item['id'],'source_archive_sha256':item['archive_sha256'],
                'source_reference_sha256':item['reference_sha256'],'nodes_sha256':sha(path),
                'diagnostics_sha256':sha(path.with_suffix('.json')),'frames':len(rows),
                'elapsed_seconds':time.monotonic()-started,
                'maximum_wrist_roll_origin_error_m':max(max(d['wrist_error_m']) for d in diagnostics),
                'fallback_frames':sum(d['method']=='shoulder_feasible_seed' for d in diagnostics)}
        records.append(record); print(json.dumps(record),flush=True)
    report={'format':'g1_native23_wrist_priority_IK_nodes/v1','profile':'g1_23_arms10',
            'joint_names':list(ARM_NAMES),'model':model_meta,'source_catalog_sha256':sha(CATALOG),
            'source_sigma_seconds':source_sigma,'projection_hz':projection_hz,'clips':records,
            'source_mapping_verified':False,'source_sign_verified':False,'training_performed':False,
            'robot_commands_sent':False,'robot_execution_allowed':False,
            'scope':'Native23 wrist-roll origin preservation; four distal source wrist axes omitted; physical RL still required'}
    (output/'nodes_manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); prepare(args.output)
