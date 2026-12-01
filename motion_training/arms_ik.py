"""Source-wrist-priority collision-constrained kinematic adaptation.

This planner is not RL and is not a deployment artifact. It constructs a
new reference for subsequent physical learning, preserving every source file.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.optimize import minimize
from arms_dataset import ClearanceProjector
from arms_model import build_model,ARM_NAMES


class WristPriorityProjector(ClearanceProjector):
    def __init__(self,model,*,clearance=.020,max_correction=.65):
        super().__init__(model,clearance=clearance,max_correction=max_correction)
        # Contact distances are only accurate to the CCD tolerance. SLSQP's
        # default ~1e-8 finite difference would differentiate numerical noise.
        self.model.opt.ccd_tolerance=1e-9
        self.elbows=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,s+'_elbow_link') for s in ('left','right')]

    def project_wrist_priority(self,reference,*,previous=None,iterations=80,correction_bounds=None,
                              wrist_orientation_weights=None,joint_weights=None,wrist_targets=None,continuity_weight=2.):
        reference=np.asarray(reference,dtype=float)
        if not np.isfinite(continuity_weight) or not 0<=continuity_weight<=1000:raise ValueError('Invalid continuity weight')
        self.update(reference)
        source_wrists=self.data.xpos[self.wrists].copy();source_elbows=self.data.xpos[self.elbows].copy()
        current_wrists=source_wrists.copy()
        if wrist_targets is not None:
            source_wrists=np.asarray(wrist_targets,dtype=float)
            if source_wrists.shape!=(2,3) or not np.isfinite(source_wrists).all():raise ValueError('Invalid Cartesian wrist targets')
        source_rotations=self.data.xmat[self.wrists].reshape(2,3,3).copy()
        source_min=self.minimum_distance(reference)
        if self.minimum_margin(reference)>=0 and np.max(abs(current_wrists-source_wrists))<1e-7:
            return reference.copy(),{'changed':False,'source_minimum_clearance_m':source_min,
                'minimum_clearance_m':source_min,'wrist_error_m':[0.,0.],'method':'unchanged_feasible_source','iterations':0}
        seed,seed_meta=self.project_shoulders(reference)
        self.update(seed);seed_target_error=np.linalg.norm(self.data.xpos[self.wrists]-source_wrists,axis=1).tolist()
        bounds=np.minimum(np.array([.65,.65,.65,.65,.25,.25,.25]*2),self.max_correction) if correction_bounds is None else np.asarray(correction_bounds,dtype=float)
        if bounds.shape!=(14,) or not np.isfinite(bounds).all() or np.any(bounds<0) or np.any(bounds>1.2):raise ValueError('Invalid IK correction bounds')
        low=np.maximum(self.low+.02,reference-bounds);high=np.minimum(self.high-.02,reference+bounds)
        violation=np.maximum(low-seed,seed-high)
        if np.any(violation>1e-10):raise ValueError('Seed exceeds IK correction bounds at '+str(np.flatnonzero(violation>1e-10).tolist()))
        seed=np.clip(seed,low,high)
        pairs=self.near_pairs(reference)|self.near_pairs(seed)
        weights=np.array([1.,.5,.5,.5,4,4,4]*2) if joint_weights is None else np.asarray(joint_weights,dtype=float)
        orientation_weights=np.full(2,.5) if wrist_orientation_weights is None else np.asarray(wrist_orientation_weights,dtype=float)
        if weights.shape!=(14,) or orientation_weights.shape!=(2,) or not np.isfinite(weights).all() or not np.isfinite(orientation_weights).all() or np.any(weights<0) or np.any(orientation_weights<0):raise ValueError('Invalid IK weights')
        wrist_weight=2000.;elbow_weight=20.
        def objective(q):
            self.update(q);error=q-reference
            cost=.5*np.sum(weights*error**2);gradient=weights*error
            if previous is not None:
                # previous is advanced by the source increment by the caller;
                # this regularizes correction changes, not source motion.
                change=q-previous;cost+=.5*continuity_weight*np.sum(change**2);gradient+=continuity_weight*change
            for bodies,positions,weight in ((self.wrists,source_wrists,wrist_weight),(self.elbows,source_elbows,elbow_weight)):
                for body,position in zip(bodies,positions):
                    delta=self.data.xpos[body]-position;jac=np.zeros((3,self.model.nv))
                    mujoco.mj_jac(self.model,self.data,jac,None,self.data.xpos[body],body)
                    cost+=.5*weight*np.dot(delta,delta);gradient+=weight*jac[:,self.vids].T@delta
            for body,rotation,orientation_weight in zip(self.wrists,source_rotations,orientation_weights):
                current=self.data.xmat[body].reshape(3,3);delta=current-rotation
                jac=np.zeros((3,self.model.nv));mujoco.mj_jacBody(self.model,self.data,None,jac,body)
                cost+=.5*orientation_weight*np.sum(delta**2)
                error=np.sum(np.cross(current.T,rotation.T),axis=0)
                gradient-=orientation_weight*jac[:,self.vids].T@error
            return cost,gradient
        def constraint_builder(ordered):
            def constraints(q):
                self.update(q);distances={}
                for contact in self.data.contact[:self.data.ncon]:
                    pair=tuple(sorted((int(contact.geom1),int(contact.geom2))))
                    distances[pair]=min(distances.get(pair,float('inf')),float(contact.dist))
                return np.array([distances.get(pair,self.clearance+.005)-self.pair_clearance(pair) for pair in ordered])
            return constraints
        candidates=[(seed,False,0,'shoulder_feasible_seed')]
        seeds=[seed]
        if previous is not None:
            previous=np.clip(previous,low,high)
            if self.minimum_margin(previous)>=-.001:seeds.insert(0,previous);pairs|=self.near_pairs(previous)
        attempts=[]
        for initial in seeds:
            for attempt in range(3):
                ordered=sorted(pairs)
                result=minimize(objective,initial,jac=True,method='SLSQP',bounds=list(zip(low,high)),
                    constraints=[{'type':'ineq','fun':constraint_builder(ordered)}],
                    options={'maxiter':iterations,'ftol':1e-8,'eps':1e-4})
                margin=self.minimum_margin(result.x) if np.isfinite(result.x).all() else float('-inf')
                attempts.append({'status':int(result.status),'success':bool(result.success),'margin_m':margin,
                    'objective':float(result.fun),'iterations':int(result.nit)})
                if margin>=-1e-4:
                    candidates.append((result.x.copy(),bool(result.success),int(result.nit),'wrist_priority_IK'));break
                new_pairs=self.near_pairs(result.x)
                if new_pairs<=pairs:break
                pairs|=new_pairs;initial=result.x.copy()
        selected=min(candidates,key=lambda item:objective(item[0])[0]);q,success,count,method=selected
        self.update(q);distance=self.minimum_distance(q)
        return q,{'changed':True,'source_minimum_clearance_m':source_min,'minimum_clearance_m':distance,
            'minimum_margin_m':self.minimum_margin(q),'wrist_error_m':np.linalg.norm(self.data.xpos[self.wrists]-source_wrists,axis=1).tolist(),
            'shoulder_seed_wrist_error_m':seed_target_error,
            'maximum_joint_change_rad':float(np.max(abs(q-reference))),
            'optimizer_success':success,'iterations':count,'method':method,'solver_attempts':attempts}


def probe(dataset,output,stride=20):
    dataset=Path(dataset);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report=json.loads((dataset/'dataset.json').read_text(encoding='utf8'));model,meta,_=build_model()
    projector=WristPriorityProjector(model);clips=[]
    for clip in report['clips']:
        with np.load(dataset/clip['projection_file'],allow_pickle=False) as values:
            source=np.array(values['smoothed_source']);times=np.array(values['source_time'])
        indices=sorted(set([0,len(source)-1,*range(0,len(source),stride)]));rows=[];metas=[];started=time.monotonic()
        for i in indices:
            q,diagnostic=projector.project_wrist_priority(source[i]);rows.append(q);metas.append(diagnostic)
        np.savez_compressed(output/(clip['id']+'_probe.npz'),source=source[indices],adapted=np.array(rows),time=times[indices])
        record={'id':clip['id'],'frames':len(indices),'elapsed_seconds':time.monotonic()-started,
            'maximum_wrist_error_m':max(max(m['wrist_error_m']) for m in metas),
            'maximum_seed_wrist_error_m':max(max(m.get('shoulder_seed_wrist_error_m',[0])) for m in metas),
            'fallback_frames':sum(m['method']=='shoulder_feasible_seed' for m in metas),
            'details':metas};clips.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='details'}),flush=True)
    result={'format':'arms_wrist_priority_IK_probe/v1','model':meta,'clips':clips,'training_performed':False,'robot_commands_sent':False}
    (output/'probe.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--stride',type=int,default=20)
    args=parser.parse_args();probe(args.dataset,args.output,args.stride)
