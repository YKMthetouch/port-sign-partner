"""Independent phase-acceleration pacer; no hardware calls."""
# arms_dataset.py SHA256 a35c68559742d443b7e327f52da8d3d64126f283b05a2c1987fdd3ad1f7ed602
import numpy as np

def pace_curve(interpolator,end,*,speed=.35,acceleration=.7,fps=50):
    """Conservative local time scaling; do not slow every frame for one peak.

    q_ddot = q_uu*u_dot^2 + q_u*u_ddot. Each term receives half the
    acceleration budget; forward/backward passes bound the phase acceleration.
    The final discrete commands are independently measured and, if necessary,
    uniformly slowed further. Original source time always moves forward.
    """
    u=np.linspace(0,end,int(np.ceil(end*100))+1)
    q_u=interpolator.derivative(1)(u);q_uu=interpolator.derivative(2)(u)
    max_derivative=np.max(abs(q_u),axis=1)
    max_curvature=np.max(abs(q_uu),axis=1)
    phase_speed=np.minimum(1.,np.minimum(speed/np.maximum(max_derivative,1e-9),
        np.sqrt((acceleration/2)/np.maximum(max_curvature,1e-9))))
    phase_acceleration=np.minimum(10.,acceleration/(2*np.maximum(max_derivative,1e-9)))
    square=phase_speed**2
    square[0]=square[-1]=0.
    for i in range(1,len(u)):
        square[i]=min(square[i],square[i-1]+2*min(phase_acceleration[i-1:i+1])*(u[i]-u[i-1]))
    for i in range(len(u)-2,-1,-1):
        square[i]=min(square[i],square[i+1]+2*min(phase_acceleration[i:i+2])*(u[i+1]-u[i]))
    phase_speed=np.sqrt(square)
    t=np.r_[0,np.cumsum(2*np.diff(u)/(phase_speed[:-1]+phase_speed[1:]))]
    global_scale=1.05
    for _ in range(5):
        end_time=t[-1]*global_scale
        times=np.arange(int(np.ceil(end_time*fps))+1)/fps
        # The phase speed passes imply constant acceleration on each segment.
        # Linear interpolation of phase in time would instead jump velocities
        # at every grid boundary and create artificial acceleration spikes.
        phase_t=np.minimum(times/global_scale,t[-1])
        segment=np.clip(np.searchsorted(t,phase_t,side='right')-1,0,len(t)-2)
        elapsed=phase_t-t[segment]
        phase_a=(phase_speed[segment+1]-phase_speed[segment])/(t[segment+1]-t[segment])
        query=u[segment]+phase_speed[segment]*elapsed+.5*phase_a*elapsed**2
        query=np.clip(query,0,u[-1])
        values=interpolator(query)
        velocity=np.diff(values,axis=0)*fps
        accel=np.diff(np.vstack([np.zeros((1,values.shape[1])),velocity,np.zeros((1,values.shape[1]))]),axis=0)*fps
        correction=max(float(np.max(abs(velocity)))/speed,np.sqrt(float(np.max(abs(accel)))/acceleration),1.)
        if correction<=1.0001:break
        global_scale*=correction*1.05
    else:raise ValueError('Pacing did not meet discrete command bounds')
    return times,query,values,{'method':'local_velocity_curvature_forward_backward_phase_scaling',
        'duration_ratio':float(times[-1]/end),'extra_global_scale':global_scale,
        'minimum_phase_speed':float(np.min(phase_speed)),
        'command_peak_speed_rad_s':float(np.max(abs(velocity))),
        'command_peak_acceleration_rad_s2':float(np.max(abs(accel)))}


