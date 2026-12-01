"""Separate sensitivity probe for lower-body PD gain in the surrogate only."""
import argparse
import json
from pathlib import Path
import numpy as np
import arms_standing_hold_sweep as sweep
from arms_evaluation import digest


class LowerGainStanding(sweep.ControlledStanding):
    def __init__(self,path,config):
        super().__init__(path,config)
        scale=config.get('lowerbody_pd_scale',1.)
        self.kp[:15]*=scale
        self.kd[:15]*=np.sqrt(scale)
        # Arm interface remains the frozen 60/1.5 controller.
        if not np.array_equal(self.kp[15:],np.repeat(60.,14)) or not np.array_equal(self.kd[15:],np.repeat(1.5,14)):
            raise ValueError('Arm gain changed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--all',action='store_true');p.add_argument('--scale',type=float);a=p.parse_args()
    configs=[]
    for scale in [a.scale] if a.scale else [1.1,1.2]:
        configs.append({'name':f'p2_pitch-0.05_leg{scale:g}','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_bias':[0,0,-.05],'lowerbody_pd_scale':scale})
    # In this process only. No deployment module is changed.
    sweep.ControlledStanding=LowerGainStanding
    report=sweep.evaluate('motion_training/runs/arms14_demo_hand_v4','motion_training/runs/arms14_ppo_hand_v1',a.output,configs,
       all_clips=a.all,domains=sweep.DOMAINS if a.all else [{'name':'nominal'},{'name':'mass_plus_10pct','mass':1.1}])
    report['lowerbody_gain_probe']={'implementation_sha256':digest(Path(__file__)),'arm_pd_unchanged':True,'only_lowerbody_gains_scaled':True}
    (a.output/'standing_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
