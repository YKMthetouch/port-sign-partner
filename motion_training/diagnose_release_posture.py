"""No transport: distinguish rest-pose release from mid-motion release.

Uses the current transport-free controller and the exact collision-enabled
training model. The torque-off condition is a counterfactual, not G1 firmware.
"""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import mujoco
from arms_handoff import run_handoff
from arms_model import build_model,named_indices,ARM_NAMES
from physics_model_reference import resolve_physics_model


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a new output directory')
    args.output.mkdir(parents=True)
    config=json.loads((args.run/'config.json').read_text(encoding='utf8'))
    path=resolve_physics_model(config['physics_model'],profile='g1_29_arms14')
    model,meta,_=build_model(path);_,qids,_,_=named_indices(model);data=mujoco.MjData(model)
    records=[]
    for source in sorted((args.run/'rollouts').glob('*.npz')):
        with np.load(source,allow_pickle=False) as z:commands=np.array(z['commands'])
        for name,fraction,assumption in [('normal_torque_off',None,'torque_off')]:
            result,arrays=run_handoff(commands,rest_assumption=assumption,cancel_fraction=fraction,model_path=path)
            # Finite differences and contacts below have 20ms sampling. The
            # original run_handoff metrics remain the authoritative 2ms peaks.
            release=np.flatnonzero((arrays['weights'][1:]<arrays['weights'][:-1]-1e-8))
            release_start=int(release[0]) if len(release) else None
            first=None
            for frame in range(release_start or 0,len(arrays['actual_q'])):
                data.qpos[qids]=arrays['actual_q'][frame];mujoco.mj_forward(model,data)
                contacts=[{'pair':[model.body(int(model.geom_bodyid[g])).name for g in (c.geom1,c.geom2)],'distance_m':float(c.dist)} for c in data.contact[:data.ncon]]
                if contacts:
                    first={'sample_frame':frame,'seconds_from_fade_start':None if release_start is None else (frame-release_start)*.02,
                        'weight':float(arrays['weights'][frame]),'contacts':contacts,
                        'q':arrays['actual_q'][frame].tolist(),
                        'wrist_world_xyz':{side:data.xpos[model.body(side+'_wrist_yaw_link').id].tolist() for side in ('left','right')}}
                    break
            row={'reference_id':source.stem,'case':name,'result':result,
                'release_start_sample_frame':release_start,'first_contact_reconstructed_at_20ms':first,
                'initial_rest_target':commands[0].tolist(),'final_target':commands[-1].tolist()}
            np.savez_compressed(args.output/(source.stem+'_'+name+'.npz'),**arrays)
            records.append(row)
            report={'format':'g1_release_posture_diagnostic/v1','physics_model':config['physics_model'],
                'scope':'Current controller normal completion at training rest under hypothetical total torque removal; fixed chest.',
                'cases':records,'robot_commands_sent':False,'hardware_verified':False,
                'firmware_weight_blending_known':False,'physical_motion_completed':False,
                'joint_names':list(ARM_NAMES),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            (args.output/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
            print(json.dumps({'id':source.stem,'passed_under_assumption':result['passed_under_this_assumption'],
                'contact_substeps':result['contact_substeps'],'peak_speed':result['peak_actual_speed_rad_s'],
                'first_contact_after_fade_seconds':None if first is None else first['seconds_from_fade_start']}),flush=True)


if __name__=='__main__':main()
