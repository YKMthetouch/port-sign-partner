"""Pure numerical candidate planner for a future normal interruption.

No files, SDK, transport, controller state, MuJoCo, or manifest access. A plan
only establishes target bounds. Its new braking/connector path and reverse
PD tracking require separate physics review. It is not an emergency stop,
does not verify firmware release, and is not integrated into live control.
"""
from __future__ import annotations
import math
import numpy as np

PERIOD=.02
SPEED_BOUND=.5
ACCELERATION_BOUND=1.


def _matrix(value,name):
    raw=np.asarray(value)
    if raw.dtype.kind not in 'iuf':raise ValueError(name+' must contain real numbers')
    data=np.array(raw,dtype=float,copy=True)
    if data.ndim!=2 or not np.isfinite(data).all():raise ValueError(name+' must be a finite matrix')
    return data


def validate_sequence(targets,joint_limits):
    """Validate the complete rest-to-rest target sequence, without clipping."""
    rows=_matrix(targets,'targets');limits=_matrix(joint_limits,'joint_limits')
    if not 2<=len(rows)<=18000 or not 1<=rows.shape[1]<=32:raise ValueError('Target shape outside bounds')
    if limits.shape!=(rows.shape[1],2) or np.any(limits[:,0]>=limits[:,1]):raise ValueError('Joint-limit shape or order mismatch')
    if np.any(rows<limits[:,0]+.015) or np.any(rows>limits[:,1]-.015):raise ValueError('Target exceeds joint margin')
    if np.max(abs(rows[-1]-rows[0]))>1e-6:raise ValueError('Sequence does not return to its start')
    velocity=np.diff(rows,axis=0)/PERIOD
    acceleration=np.diff(np.vstack([np.zeros((1,rows.shape[1])),velocity]),axis=0)/PERIOD
    if float(abs(velocity).max())>SPEED_BOUND+5e-8:raise ValueError('Target speed exceeds bound')
    if float(abs(acceleration).max())>ACCELERATION_BOUND+1e-5:raise ValueError('Target acceleration exceeds bound')
    if np.max(abs(velocity[-1]))/PERIOD>ACCELERATION_BOUND+1e-5:raise ValueError('End is not stationary')
    return rows,limits,{'peak_target_speed_rad_s':float(abs(velocity).max()),
        'peak_target_acceleration_rad_s2':float(abs(acceleration).max())}


def _sample(rows,phase):
    i=min(len(rows)-2,max(0,int(np.floor(phase))))
    u=float(np.clip(phase-i,0.,1.))
    return rows[i]*(1-u)+rows[i+1]*u


def _feasible_phase(rows,phase,current,velocity,minimum,maximum,desired):
    low=np.maximum(current-SPEED_BOUND*PERIOD,current+velocity*PERIOD-ACCELERATION_BOUND*PERIOD**2)
    high=np.minimum(current+SPEED_BOUND*PERIOD,current+velocity*PERIOD+ACCELERATION_BOUND*PERIOD**2)
    candidates=[]
    for i in range(max(0,int(np.floor(minimum))),min(len(rows)-2,int(np.floor(maximum)))+1):
        lo=max(minimum,float(i));hi=min(maximum,float(i+1));a=rows[i];b=rows[i+1]-a
        for j in range(len(a)):
            if abs(b[j])<1e-13:
                if a[j]<low[j]-1e-12 or a[j]>high[j]+1e-12:lo,hi=1.,0.;break
            else:
                left=i+(low[j]-a[j])/b[j];right=i+(high[j]-a[j])/b[j]
                lo=max(lo,min(left,right));hi=min(hi,max(left,right))
        if lo<=hi+1e-10:
            p=float(np.clip(desired,lo,max(lo,hi)))
            if np.max(abs((_sample(rows,p)-current)/PERIOD-velocity))/PERIOD<=ACCELERATION_BOUND+1e-6:candidates.append(p)
    return min(candidates,key=lambda p:abs(p-desired)) if candidates else None


def _connection(start,end):
    delta=float(np.max(abs(end-start)))
    duration=max(1.5,1.875*delta/.25,math.sqrt(5.773502692*delta/.5))
    intervals=math.ceil(duration*50)
    if intervals>3000:raise ValueError('Local connector would exceed 60 seconds')
    t=np.linspace(0,1,intervals+1);blend=t**3*(10+t*(-15+6*t))
    rows=start[None,:]+blend[:,None]*(end-start)[None,:]
    rows[0]=start;rows[-1]=end
    return rows


def plan_normal_return(targets,cut_frame,*,joint_limits):
    """Brake at 0.5rad/s², reconnect locally, retrace at <=half phase speed.

    The returned targets contain the unchanged prefix through cut_frame. They
    are offline candidates only; submitting the whole array to an active
    controller would repeat the prefix and is expressly not supported.
    None in return_source_phase marks the newly introduced local path.
    """
    rows,limits,_=validate_sequence(targets,joint_limits)
    if type(cut_frame) is not int or not 1<=cut_frame<len(rows)-2:raise ValueError('Cut outside source interior')
    current=rows[cut_frame].copy();velocity=(rows[cut_frame]-rows[cut_frame-1])/PERIOD
    out=[];phases=[]
    while np.max(abs(velocity))>1e-10:
        velocity=np.sign(velocity)*np.maximum(0.,abs(velocity)-.5*PERIOD)
        current=current+velocity*PERIOD
        out.append(current.copy());phases.append(None)
    brake_frames=len(out);endpoint=current.copy()
    connector=_connection(current,rows[cut_frame])
    out.extend(connector[1:]);phases.extend([None]*(len(connector)-1))
    current=rows[cut_frame].copy();velocity=np.zeros(rows.shape[1]);phase=float(cut_frame)
    reverse_start=len(out)
    for _ in range(18000):
        p=_feasible_phase(rows,phase,current,velocity,max(0.,phase-.5),phase,max(0.,phase-.5))
        if p is None:raise ValueError('No bounded reverse continuation')
        target=_sample(rows,p);velocity=(target-current)/PERIOD
        out.append(target.copy());phases.append(p)
        current=target;phase=p
        if phase<1e-10 and np.max(abs(velocity))<=ACCELERATION_BOUND*PERIOD+1e-8:
            out.append(rows[0].copy());phases.append(0.);break
    else:raise ValueError('Return exceeded bounded horizon')
    combined=np.vstack([rows[:cut_frame+1],out,np.repeat(rows[:1],20,axis=0)])
    _,_,bounds=validate_sequence(combined,limits)
    return {'format':'normal_return_candidate/v1','targets':combined,'return_source_phase':phases,
        'cut_frame':cut_frame,'return_frame_start':cut_frame+1,'brake_frames':brake_frames,
        'brake_seconds':brake_frames*PERIOD,'connector_frames':len(connector)-1,
        'reverse_frame_start':cut_frame+1+reverse_start,'return_frames':len(out),
        'return_seconds':len(out)*PERIOD,'tangent_endpoint_max_displacement_rad':float(abs(endpoint-rows[cut_frame]).max()),
        'source_prefix_exact':bool(np.array_equal(combined[:cut_frame+1],rows[:cut_frame+1])),
        **bounds,'source_polyline_retraced':False,'new_local_path_requires_physics_validation':True,
        'physical_validation_performed':False,'firmware_release_validated':False,
        'robot_execution_allowed':False,'live_controller_integration':False}
