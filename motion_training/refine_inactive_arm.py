"""Test continuous, position-priority repair of clip 1's non-signalling arm.

Unlike averaging joint branches, Cartesian targets are smoothed from raw FK.
The active right arm is held exactly at the already reviewed excerpt nodes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from arms_model import build_model,sha
from arms_ik import WristPriorityProjector
from arms_dataset import CATALOG
from motion_contract import load_motion


def refine(dataset,output,*,continuity_weight=40.):
    dataset=Path(dataset);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    identifier='2611280003_1';projection=dataset/(identifier+'_projection.npz')
    with np.load(projection,allow_pickle=False) as values:
        source=np.array(values['smoothed_source']);base=np.array(values['corrected']);times=np.array(values['source_time'])
    item=next(c for c in json.loads(CATALOG.read_text(encoding='utf8'))['clips'] if c['id']==identifier)
    recording,_=load_motion(CATALOG.parent/item['candidate_reference'])
    raw=np.array([f['joint_positions'] for f in recording['frames']])[:,15:];fps=recording['fps']
    class LeftOnlyPlanner(WristPriorityProjector):
        def pair_clearance(self,pair):
            margin=super().pair_clearance(pair)
            names=[self.model.body(int(self.model.geom_bodyid[g])).name for g in pair]
            arm=lambda name,side:name.startswith(side+'_') and any(part in name for part in ('shoulder','elbow','wrist'))
            # The fixed right node already belongs to a separately validated
            # whole path. Do not move it merely to increase its clearance.
            if margin==self.clearance and any(arm(n,'right') for n in names) and not any(arm(n,'left') for n in names):return .005
            return margin
    model,model_meta,_=build_model();planner=LeftOnlyPlanner(model,clearance=.025,max_correction=1.2)
    wrist_raw=[]
    for q in raw:
        planner.update(q);wrist_raw.append(planner.data.xpos[planner.wrists].copy())
    smooth=gaussian_filter1d(np.array(wrist_raw),.12*fps,axis=0,mode='nearest',truncate=3.)
    targetleft=np.stack([np.interp(times,np.arange(len(raw))/fps,smooth[:,0,j]) for j in range(3)],axis=1)
    result=[];metas=[];previous=None;started=time.monotonic()
    for index,(row,active,goal) in enumerate(zip(source,base,targetleft)):
        reference=row.copy();reference[7:]=active[7:]
        planner.update(reference);targets=planner.data.xpos[planner.wrists].copy();targets[0]=goal
        if previous is not None:previous[7:]=reference[7:]
        q,meta=planner.project_wrist_priority(reference,previous=previous,iterations=100,
            correction_bounds=[1.2]*7+[0.]*7,wrist_orientation_weights=[.02,.5],
            joint_weights=[.5]*4+[.1]*3+[4.]*7,wrist_targets=targets,continuity_weight=continuity_weight)
        result.append(q);metas.append(meta);previous=q.copy()
        if index%20==0:print(json.dumps({'frame':index,'frames':len(source),'elapsed':time.monotonic()-started}),flush=True)
    result=np.array(result)
    if not np.array_equal(result[:,7:],base[:,7:]):raise ValueError('Active arm changed during inactive refinement')
    path=output/'refined_nodes.npz';np.savez_compressed(path,source_time=times,source=source,base=base,refined=result,cartesian_left_target=targetleft)
    report={'format':'inactive_arm_position_refinement/v1','reference_id':identifier,
        'source_archive_sha256':item['archive_sha256'],'source_projection_sha256':sha(projection),
        'model':model_meta,'continuity_weight':continuity_weight,'right_arm_unchanged':True,
        'non_signalling_left_wrist_orientation_relaxed':True,'joint_bounds_maximum_change_rad':1.2,
        'maximum_node_left_wrist_error_m':max(v['wrist_error_m'][0] for v in metas),
        'node_cache_sha256':sha(path),'details':metas,'training_performed':False,'robot_commands_sent':False}
    (output/'refinement.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'max_wrist_error':report['maximum_node_left_wrist_error_m'],'elapsed':time.monotonic()-started}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--continuity',type=float,default=40.);args=parser.parse_args();refine(args.dataset,args.output,continuity_weight=args.continuity)
