"""Rev1 geometry with explicitly assumed legacy motor dynamics for all29 joints.

Separate diagnostic only. No existing model, artifact or deployment is changed.
"""
from copy import deepcopy
import json
from pathlib import Path
import arms_standing_hold_sweep as sweep
from arms_standing_gain_probe import LowerGainStanding
from arms_evaluation import digest
from arms_model import build_model
from physics_model_reference import resolve_physics_model

def main():
    specification=Path('motion_training/runs/official_rev1_transfer_20261129/arms14/model_full29_inherited_motor/physics_model.json')
    spec=json.loads(specification.read_text(encoding='utf8'))
    path=resolve_physics_model(spec,profile='g1_29_arms14')
    model,meta,_=build_model(path,fixed_chest=False,ground=True)
    original_loader=sweep.load_arms_dataset
    def explicit_model(folder):
        data,refs,source=original_loader(folder);data=deepcopy(data);data['physics_model']=deepcopy(spec)
        return data,refs,source
    sweep.load_arms_dataset=explicit_model;sweep.ControlledStanding=LowerGainStanding
    config={'name':'rev1_full29_p2_pitch-0.05_leg1.4','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_bias':[0,0,-.05],'lowerbody_pd_scale':1.4}
    output=Path('motion_training/runs/arms14_standing_rev1_full29_nominal_v1')
    report=sweep.evaluate('motion_training/runs/arms14_demo_hand_v4','motion_training/runs/arms14_ppo_hand_v1',output,[config],all_clips=True)
    report['revision_transfer']={'model_revision':'official_rev_1_0','source_spec_sha256':digest(specification),
      'compiled_model':meta,'nq':model.nq,'nv':model.nv,'nu':model.nu,'assumed_full29_motor_dynamics':spec.get('motor_dynamics'),
      'frozen_arm_targets_unchanged':True,'source_dataset_not_modified':True,'implementation_sha256':digest(Path(__file__)),
      'scope':'Direct rev1 free-base/ground replay. Official rev1 inertia/geometry; all29 motor dynamics explicitly inherited from legacy simulation, not measured. Substitute lower-body controller, not firmware.'}
    (output/'standing_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
