"""Generate independent IK node caches without requiring whole-path pacing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from arms_dataset import CATALOG
from arms_model import build_model,sha
from arms_ik import WristPriorityProjector
from motion_contract import load_motion


def generate(identifier,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    target=output/(identifier+'_IK_nodes.npz')
    if target.exists():raise ValueError('IK cache already exists; source is never overwritten')
    catalog=json.loads(CATALOG.read_text(encoding='utf8'));item=next(c for c in catalog['clips'] if c['id']==identifier)
    source=CATALOG.parent/item['candidate_reference']
    if sha(source)!=item['reference_sha256']:raise ValueError('Source reference mismatch')
    recording,_=load_motion(source);fps=recording['fps'];raw=np.array([f['joint_positions'] for f in recording['frames']])[:,15:]
    rawtime=np.arange(len(raw))/fps;filtered=gaussian_filter1d(raw,.12*fps,axis=0,mode='nearest',truncate=3.)
    times=np.linspace(0,rawtime[-1],int(np.ceil(rawtime[-1]*20))+1)
    source_at=np.stack([np.interp(times,rawtime,filtered[:,j]) for j in range(14)],axis=1)
    model,_,_=build_model();planner=WristPriorityProjector(model);q=[];meta=[];previous=last_source=None;started=time.monotonic()
    for index,row in enumerate(source_at):
        seed=None if previous is None else previous+row-last_source
        adapted,diagnostic=planner.project_wrist_priority(row,previous=seed)
        q.append(adapted);meta.append(diagnostic);previous=adapted;last_source=row
        if index%30==0:print(json.dumps({'id':identifier,'frame':index,'frames':len(source_at),'elapsed':time.monotonic()-started}),flush=True)
    temp=target.with_name(target.stem+'.tmp.npz');np.savez_compressed(temp,source=source_at,adapted=np.array(q),time=times)
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf8');temp.replace(target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(generate(args.id,args.output))
