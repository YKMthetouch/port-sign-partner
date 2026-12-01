"""Inspect source wrist points and source meshes against fixed-body geometry.

Containment is geometric evidence only. The closest feasible whole-arm pose
is not solved here, and this cannot prove a particular adaptation is optimal.
"""
from __future__ import annotations
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from arms_model import build_model,named_indices,ROOT
from arms_dataset import CATALOG
from motion_contract import load_motion


def inspect_cases(cases):
    model,meta,_=build_model();data=mujoco.MjData(model);_,qids,_,_=named_indices(model)
    catalog=json.loads(CATALOG.read_text(encoding='utf8'));byid={c['id']:c for c in catalog['clips']};hulls={};records=[]
    for g in range(model.ngeom):
        body=model.body(int(model.geom_bodyid[g])).name
        if not model.geom_contype[g] or any(part in body for part in ('shoulder','elbow','wrist','hand')):continue
        if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
        mesh=int(model.geom_dataid[g]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
        hulls[g]=ConvexHull(model.mesh_vert[start:start+count].astype(float)).equations.copy()
    for identifier,frame,side in cases:
        item=byid[identifier];recording,_=load_motion(CATALOG.parent/item['candidate_reference'])
        data.qpos[qids]=np.array(recording['frames'][frame]['joint_positions'])[15:];mujoco.mj_forward(model,data)
        wrist=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link');point=data.xpos[wrist].copy()
        contained=[];near=[]
        for g,equations in hulls.items():
            local=data.geom_xmat[g].reshape(3,3).T@(point-data.geom_xpos[g])
            plane=float(np.max(equations[:,:3]@local+equations[:,3]))
            info={'body':model.body(int(model.geom_bodyid[g])).name,'geom_id':g,
                'maximum_convex_halfspace_value_m':plane}
            if plane<=0:contained.append({**info,'interior_depth_lower_bound_m':-plane})
            elif plane<.05:near.append(info)
        contacts=[]
        for c in data.contact[:data.ncon]:
            names=[model.body(int(model.geom_bodyid[g])).name for g in (c.geom1,c.geom2)]
            if any(name.startswith(side+'_') and any(part in name for part in ('shoulder','elbow','wrist')) for name in names):
                contacts.append({'pair':sorted(names),'distance_m':float(c.dist)})
        records.append({'reference_id':identifier,'source_frame':frame,'source_time_seconds':frame/recording['fps'],
            'source_archive_sha256':item['archive_sha256'],'side':side,'source_wrist_origin_world_m':point.tolist(),
            'wrist_origin_inside_nonarm_collision_hulls':contained,'nearby_nonarm_hulls':near,
            'source_arm_collision_pairs':contacts})
    return {'format':'g1_source_wrist_intrusion_diagnostic/v1','model':meta,'cases':records,
        'reference_scope':'source arm angles with base/legs/waist fixed at the declared simulation neutral',
        'optimal_retargeting_proven':False,'hardware_geometry_measured':False,'robot_commands_sent':False}


if __name__=='__main__':
    report=inspect_cases([('2611280003_1',263,'left'),('2611280006_4',859,'right')])
    output=ROOT/'motion_training/runs/arms14_demo_ik_v5/source_intrusion.json'
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report['cases']))
