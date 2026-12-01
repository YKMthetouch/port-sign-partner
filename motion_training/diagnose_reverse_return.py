"""Offline-only normal-interruption candidates; never exports a robot manifest.

Brake along the supplied target polyline, then retrace it at at most half
its original phase speed. Every generated target must still satisfy the
production position, speed and acceleration contract. This does not model
firmware release, nor authorize continuation after stale telemetry or E-stop.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DT=.02


def sample(rows,phase):
    i=min(len(rows)-2,max(0,int(np.floor(phase))))
    u=float(np.clip(phase-i,0.,1.))
    return rows[i]*(1-u)+rows[i+1]*u


def feasible_phase(rows,phase,current,velocity,minimum,maximum,desired):
    """Intersect each polyline segment with next-target contract boxes."""
    low=np.maximum(current-.5*DT,current+velocity*DT-1.*DT*DT)
    high=np.minimum(current+.5*DT,current+velocity*DT+1.*DT*DT)
    candidates=[]
    for i in range(max(0,int(np.floor(minimum))),min(len(rows)-2,int(np.floor(maximum)))+1):
        lo=max(minimum,float(i));hi=min(maximum,float(i+1))
        a=rows[i];b=rows[i+1]-a
        for j in range(len(a)):
            if abs(b[j])<1e-13:
                if a[j]<low[j]-1e-12 or a[j]>high[j]+1e-12:lo,hi=1.,0.;break
            else:
                left=i+(low[j]-a[j])/b[j];right=i+(high[j]-a[j])/b[j]
                lo=max(lo,min(left,right));hi=min(hi,max(left,right))
        if lo<=hi+1e-10:
            p=float(np.clip(desired,lo,max(lo,hi)))
            if np.max(abs((sample(rows,p)-current)/DT-velocity))/DT<=1.000001:
                candidates.append(p)
    if not candidates:return None
    return min(candidates,key=lambda p:abs(p-desired))


def reverse_candidate(rows,cut,*,tangent_brake=False):
    rows=np.asarray(rows,dtype=float)
    if rows.ndim!=2 or rows.shape[1]!=14 or not np.isfinite(rows).all():raise ValueError('Expected finite Nx14 targets')
    if not 1<=cut<len(rows)-2:raise ValueError('Cut outside source interior')
    current=rows[cut].copy();velocity=(rows[cut]-rows[cut-1])/DT
    phase=float(cut);phases=[];out=[];brake=True;brake_frames=None
    tangent_endpoint=None
    if tangent_brake:
        # New local cancellation path, not a claim that the PPO path covers it.
        # Discrete, per-joint braking keeps the existing acceleration bound.
        while np.max(abs(velocity))>1e-10:
            velocity=np.sign(velocity)*np.maximum(0.,abs(velocity)-.5*DT)
            current=current+velocity*DT
            out.append(current.copy());phases.append(float('nan'))
        brake_frames=len(out)
        tangent_endpoint=current.copy()
        from onsite_alignment import connection
        connector=np.asarray(connection(current.tolist(),rows[cut].tolist()))
        out.extend(connector[1:]);phases.extend([float('nan')]*(len(connector)-1))
        current=rows[cut].copy();velocity=np.zeros(14);brake=False
    for step in range(18000):
        if brake:
            p=feasible_phase(rows,phase,current,velocity,phase,min(len(rows)-1.,phase+1.),phase)
        else:
            p=feasible_phase(rows,phase,current,velocity,max(0.,phase-.5),phase,max(0.,phase-.5))
        if p is None:raise ValueError(f'No bounded polyline continuation at step {step}, phase {phase:.6f}')
        target=sample(rows,p);velocity=(target-current)/DT
        out.append(target.copy());phases.append(p)
        if brake and np.max(abs(velocity))<1e-9:
            brake=False;brake_frames=len(out)
        current=target;phase=p
        if not brake and phase<1e-10:
            # End needs the same bounded deceleration as every other target.
            if np.max(abs(velocity))<=1.*DT+1e-8:
                out.append(rows[0].copy());phases.append(0.);break
    else:raise ValueError('Return exceeded bounded horizon')
    combined=np.vstack([rows[:cut+1],out,np.repeat(rows[:1],20,axis=0)])
    from arms_replay import validate_command_rows
    validate_command_rows(combined)
    v=np.diff(combined,axis=0)/DT;a=np.diff(np.vstack([np.zeros((1,14)),v]),axis=0)/DT
    return combined,{'cut_frame':cut,'brake_frames':brake_frames,'brake_seconds':brake_frames*DT,
        'forward_phase_overshoot_frames':max(0.,max([p for p in phases if np.isfinite(p)])-cut),'return_frames':len(out),
        'return_seconds':len(out)*DT,'peak_target_speed_rad_s':float(abs(v).max()),
        'peak_target_acceleration_rad_s2':float(abs(a).max()),
        'source_prefix_exact':bool(np.array_equal(combined[:cut+1],rows[:cut+1])),
        'source_polyline_retraced':not tangent_brake,
        'tangent_brake_and_local_connector':tangent_brake,
        'tangent_endpoint_max_displacement_rad':None if tangent_endpoint is None else float(abs(tangent_endpoint-rows[cut]).max()),
        'phase_path':phases}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--physics',action='store_true')
    parser.add_argument('--tangent-brake',action='store_true')
    parser.add_argument('--fractions',type=float,nargs='+',default=[.25,.5,.75]);args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a new output path')
    args.output.mkdir(parents=True)
    config=json.loads((args.run/'config.json').read_text(encoding='utf8'))
    cases=[]
    for path in sorted((args.run/'rollouts').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:rows=np.array(z['commands'])
        for fraction in args.fractions:
            cut=int((len(rows)-1)*fraction);record={'reference_id':path.stem,'fraction':fraction}
            try:
                candidate,plan=reverse_candidate(rows,cut,tangent_brake=args.tangent_brake)
                phases=plan.pop('phase_path');record.update(planning_passed=True,plan=plan)
                np.savez_compressed(args.output/f'{path.stem}_{fraction:g}.npz',commands=candidate,return_source_phase=phases)
                if args.physics:
                    from physics_model_reference import resolve_physics_model
                    from onsite_alignment import replay
                    model_path=resolve_physics_model(config['physics_model'],profile='g1_29_arms14')
                    record['physics']=replay(candidate.tolist(),{'name':'nominal_reverse_return','offset':0.,'gain':1.,'mass':1.},model_path=model_path)
            except Exception as error:record.update(planning_passed=False,error=type(error).__name__+': '+str(error))
            cases.append(record)
            print(json.dumps({k:v for k,v in record.items() if k!='physics'},allow_nan=False),flush=True)
            report={'format':'g1_reverse_return_diagnostic/v1','run':str(args.run),'cases':cases,
                'physics_model':config.get('physics_model'),'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'source_rollouts_modified':False,'robot_commands_sent':False,'robot_execution_allowed':False,
                'firmware_release_validated':False,'hardware_verified':False,
                'scope':'New offline candidates only. Production cancel still fades weight; no core or manifest changes.',
                'limitations':['Normal interruption candidate only; never continue under stale telemetry, lost lease or E-stop.',
                    'Reverse direction is separately simulated; source forward validation does not prove it.',
                    'Torso and legs fixed; no standing or real firmware balance proof.',
                    'Measured rest requires its own measured-rest prefix; these runs use synthetic training rest.',
                    'Return cannot prevent gravity drop if real firmware truly removes all holding torque.']}
            (args.output/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':main()
