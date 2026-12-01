"""Rev1 transfer with one physical ground plane; original assets unchanged."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import arms_model
import arms_standing
import arms_standing_hold_sweep as sweep
from arms_standing_gain_probe import LowerGainStanding
from arms_evaluation import digest


MODEL_AUDITS=[]

def single_floor(path,*,fixed_chest=False,ground=True,**kwargs):
    if fixed_chest or not ground:raise ValueError('Only free-base ground probe supported')
    _,meta,xml=arms_model.build_model(path,fixed_chest=False,ground=True,**kwargs)
    tree=ET.fromstring(xml)
    planes=[g for g in tree.findall('./worldbody/geom') if g.get('type')=='plane']
    if sorted(g.get('name') for g in planes)!=['floor','ground']:raise ValueError('Expected exact source floor + added ground')
    original=next(g for g in planes if g.get('name')=='floor')
    if original.get('pos','0 0 0').split()!=['0','0','0']:raise ValueError('Source floor offset differs')
    next(w for w in tree.findall('worldbody') if original in list(w)).remove(original)
    derived=ET.tostring(tree,encoding='unicode');model=mujoco.MjModel.from_xml_string(derived)
    model.opt.timestep=.002;model.opt.gravity[:]=[0,0,-9.81];model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if sum(int(t)==int(mujoco.mjtGeom.mjGEOM_PLANE) for t in model.geom_type)!=1:raise ValueError('Ground count mismatch')
    meta.update(derived_model_sha256=hashlib.sha256(derived.encode()).hexdigest(),duplicate_floor_removed=True,
        modification='Removed original coincident floor from derived XML only; retained single canonical ground plane.',ground_plane_count=1)
    MODEL_AUDITS.append(meta)
    return model,meta,derived


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--all29',action='store_true');a=p.parse_args()
    folder='model_full29_inherited_motor' if a.all29 else 'model_inherited_motor'
    specification=Path('motion_training/runs/official_rev1_transfer_20261129/arms14')/folder/'physics_model.json'
    spec=json.loads(specification.read_text(encoding='utf8'));original_loader=sweep.load_arms_dataset
    def explicit_model(folder):
        data,refs,source=original_loader(folder);data=deepcopy(data);data['physics_model']=deepcopy(spec)
        return data,refs,source
    arms_standing.build_model=single_floor
    sweep.load_arms_dataset=explicit_model;sweep.ControlledStanding=LowerGainStanding
    config={'name':'rev1_single_floor_leg1.4','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_bias':[0,0,-.05],'lowerbody_pd_scale':1.4}
    output=Path('motion_training/runs/arms14_standing_rev1_single_floor_'+('full29' if a.all29 else 'arms14')+'_v2')
    report=sweep.evaluate('motion_training/runs/arms14_demo_hand_v4','motion_training/runs/arms14_ppo_hand_v1',output,[config],all_clips=True)
    report['revision_transfer']={'model_revision':'official_rev_1_0','source_spec_sha256':digest(specification),
      'compiled_model':MODEL_AUDITS[-1],'motor_dynamics_inheritance':'all29' if a.all29 else 'arms14_only',
      'frozen_arm_targets_unchanged':True,'source_assets_not_modified':True,'implementation_sha256':digest(Path(__file__)),
      'scope':'Direct rev1 free-base replay with one ground plane. Explicit legacy motor-dynamics inheritance is a simulation assumption, not target-revision measurement. Substitute lower-body control, not firmware.'}
    (output/'standing_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
