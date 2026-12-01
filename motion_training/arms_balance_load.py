"""Static support geometry and inverse-dynamics load; no balance safety claim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from arms_model import build_model,named_indices,NEUTRAL
from motion_contract import JOINT_NAMES
from arms_evaluation import digest
from physics_model_reference import resolve_physics_model


class BalanceLoadProbe:
    def __init__(self,*,model_path=None):
        self.model,self.meta,_=build_model(fixed_chest=False,ground=False,**({'path':model_path} if model_path is not None else {}))
        self.data=mujoco.MjData(self.model);_,self.qids,self.vids,_=named_indices(self.model,JOINT_NAMES)
        self.pelvis=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
        self.data.qpos[self.qids]=NEUTRAL;mujoco.mj_forward(self.model,self.data)
        feet=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,s+'_ankle_roll_link') for s in ('left','right')]
        points=[self.data.geom_xpos[g,:2].copy() for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] in feet and self.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE
            and self.model.geom_contype[g]]
        points=np.array(points);hull=ConvexHull(points)
        self.support=points[hull.vertices];self.equations=hull.equations.copy()
        self.neutral_com=self.data.subtree_com[self.pelvis].copy()
    def margin(self,point):
        return float(np.min(-(self.equations[:,:2]@np.asarray(point)+self.equations[:,2])))
    def step(self,arms,velocity=None,acceleration=None):
        arms=np.asarray(arms,dtype=float)
        if arms.shape!=(14,) or not np.isfinite(arms).all():raise ValueError('Invalid probe arm state')
        self.data.qpos[self.qids]=NEUTRAL;self.data.qpos[self.qids[15:]]=arms
        self.data.qvel[:]=0;self.data.qacc[:]=0
        if velocity is not None:self.data.qvel[self.vids[15:]]=velocity
        if acceleration is not None:self.data.qacc[self.vids[15:]]=acceleration
        mujoco.mj_inverse(self.model,self.data)
        com=self.data.subtree_com[self.pelvis].copy();wrench=self.data.qfrc_inverse[:6].copy()
        # With identity free-base orientation, qfrc_inverse free forces are
        # world xyz forces followed by root-origin xyz moments. Translate the
        # required moment to ground origin to obtain the nominal ZMP.
        force=wrench[:3];moment=wrench[3:]+np.cross(self.data.qpos[:3],force)
        zmp=np.array([-moment[1]/force[2],moment[0]/force[2]]) if force[2]>1 else np.full(2,np.nan)
        return com,wrench,zmp


def evaluate(run,output):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads((run/'config.json').read_text(encoding='utf8'));physics_model=config.get('physics_model')
    model_path=resolve_physics_model(physics_model,profile='g1_29_arms14') if physics_model is not None else None
    probe=BalanceLoadProbe(model_path=model_path);records=[]
    for path in sorted((run/'rollouts').glob('*.npz')):
        with np.load(path,allow_pickle=False) as values:
            q=np.array(values['actual_q']);available='actual_dq' in values and 'actual_ddq' in values
            dq=np.array(values['actual_dq']) if available else np.gradient(q,.02,axis=0)
            ddq=np.array(values['actual_ddq']) if available else np.gradient(dq,.02,axis=0)
        com=[];wrenches=[];zmp=[]
        for qi,vi,ai in zip(q,dq,ddq):
            c,w,z=probe.step(qi,vi,ai);com.append(c);wrenches.append(w);zmp.append(z)
        com=np.array(com);wrenches=np.array(wrenches);zmp=np.array(zmp)
        com_margin=np.array([probe.margin(c[:2]) for c in com]);zmp_margin=np.array([probe.margin(z) for z in zmp])
        record={'reference_id':path.stem,'rollout_sha256':digest(path),
            'minimum_static_COM_support_margin_m':float(np.min(com_margin)),
            'maximum_COM_horizontal_shift_from_neutral_m':float(np.max(np.linalg.norm(com[:,:2]-probe.neutral_com[:2],axis=1))),
            'COM_xyz_range_m':np.ptp(com,axis=0).tolist(),
            'minimum_nominal_dynamic_ZMP_support_margin_m':float(np.min(zmp_margin)),
            'peak_required_base_force_xyz_N':np.max(abs(wrenches[:,:3]),axis=0).tolist(),
            'peak_required_base_moment_xyz_Nm':np.max(abs(wrenches[:,3:]),axis=0).tolist(),
            'derivative_source':'MuJoCo 50Hz sampled qvel/qacc' if available else 'finite difference of 50Hz sampled actual q; approximate load only',
            'base_and_lowerbody_assumed_stationary':True,'support_contacts_assumed_two_flat_feet':True,
            'balance_controller_validated':False}
        np.savez_compressed(output/(path.stem+'_balance_load.npz'),com=com,base_wrench=wrenches,zmp=zmp,
            com_support_margin=com_margin,zmp_support_margin=zmp_margin)
        records.append(record)
        print(json.dumps({k:record[k] for k in ('reference_id','minimum_static_COM_support_margin_m',
            'maximum_COM_horizontal_shift_from_neutral_m','minimum_nominal_dynamic_ZMP_support_margin_m')}),flush=True)
    report={'format':'g1_arm_motion_balance_load/v1','model':probe.meta,'support_polygon_xy_m':probe.support.tolist(),
        'physics_model':physics_model,
        'neutral_COM_xyz_m':probe.neutral_com.tolist(),'clips':records,'firmware_balance_simulated':False,
        'standing_safety_validated':False,'robot_commands_sent':False,
        'scope':'Geometry and inverse dynamics with fixed base/lower-body state, using an otherwise free-base model. This is not a standing rollout.',
        'limitations':['Both foot support and no slipping are assumptions, not verified contacts.',
            'Substep impact peaks are not represented in a 50Hz sampled state.',
            'Positive COM/ZMP margins are not a controller stability or hardware safety proof.']}
    (output/'balance_load.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();evaluate(args.run,args.output)
