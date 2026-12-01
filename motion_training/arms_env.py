"""MuJoCo arms-only residual PPO with a hardware-shaped position interface.

The candidate interface is q targets at 50Hz, kp=60, kd=1.5, dq=tau=0.
Those are official example values, not evidence that a borrowed G1 is tuned
identically. Base, legs and waist are fixed only in this training experiment.
"""
from __future__ import annotations
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from arms_model import ARM_NAMES, MODEL_PATH, build_model, named_indices
from arms_dataset import load_arms_dataset
from physics_model_reference import resolve_physics_model


class TargetLimiter:
    """Position command limiter; stateful speed/acceleration constraints."""
    def __init__(self,low,high,*,dt=.02,speed=.5,acceleration=1.):
        self.low=np.asarray(low,dtype=float);self.high=np.asarray(high,dtype=float)
        if self.low.shape!=self.high.shape or np.any(self.low>=self.high):raise ValueError('Invalid limiter bounds')
        if not all(np.isfinite(v) and v>0 for v in (dt,speed,acceleration)):raise ValueError('Invalid limiter rates')
        self.dt,self.speed,self.acceleration=float(dt),float(speed),float(acceleration)
        self.position=self.velocity=None
    def reset(self,position):
        q=np.asarray(position,dtype=float)
        if q.shape!=self.low.shape or not np.isfinite(q).all() or np.any(q<self.low) or np.any(q>self.high):raise ValueError('Invalid initial command')
        self.position=q.copy();self.velocity=np.zeros_like(q)
    def step(self,desired):
        desired=np.asarray(desired,dtype=float)
        if desired.shape!=self.low.shape or not np.isfinite(desired).all() or self.position is None:raise ValueError('Invalid desired command')
        desired=np.clip(desired,self.low,self.high)
        delta=desired-self.position
        # Start braking early for the requested target and the model bounds.
        desired_v=np.sign(delta)*np.minimum(abs(delta)/self.dt,np.sqrt(2*self.acceleration*abs(delta)))
        half_step=.5*self.acceleration*self.dt
        max_positive=np.minimum(self.speed,np.sqrt(half_step**2+2*self.acceleration*np.maximum(0,self.high-self.position))-half_step)
        max_negative=np.minimum(self.speed,np.sqrt(half_step**2+2*self.acceleration*np.maximum(0,self.position-self.low))-half_step)
        desired_v=np.clip(desired_v,-max_negative,max_positive)
        velocity=np.clip(desired_v,self.velocity-self.acceleration*self.dt,self.velocity+self.acceleration*self.dt)
        velocity=np.clip(velocity,-self.speed,self.speed)
        position=self.position+velocity*self.dt
        # Any boundary enforcement is measured, never hidden as an acceleration pass.
        clipped=np.clip(position,self.low,self.high)
        velocity=(clipped-self.position)/self.dt
        acceleration=(velocity-self.velocity)/self.dt
        self.position,self.velocity=clipped,velocity
        return clipped.copy(),velocity.copy(),acceleration.copy()


class G1ArmsEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':50}
    def __init__(self,dataset_dir,*,model_path=None,horizon=500,training=True,
                 action_scale=.12,command_speed=.5,command_acceleration=1.,
                 gain_scale=1.,mass_scale=1.,disturbance_scale=1.,render_mode=None):
        super().__init__()
        self.dataset,self.clips,self.source_phases=load_arms_dataset(dataset_dir)
        declared_model=self.dataset.get('physics_model')
        declared_path=resolve_physics_model(declared_model,profile='g1_29_arms14') if declared_model is not None else None
        model_path=model_path if model_path is not None else (declared_path or MODEL_PATH)
        self.model,self.model_meta,self.model_xml=build_model(model_path)
        if declared_model is not None:
            self.model_meta['physics_model']=declared_model
            self.model_meta['explicit_model_override_used']=str(model_path)!=str(declared_path)
        self.data=mujoco.MjData(self.model)
        self.jids,self.qids,self.vids,self.aids=named_indices(self.model)
        self.low,self.high=self.model.jnt_range[self.jids].T.copy()
        self.torque_limits=np.max(abs(self.model.actuator_ctrlrange[self.aids]),axis=1)
        if not 0<gain_scale<=2 or not .5<=mass_scale<=2:raise ValueError('Invalid test-domain multiplier')
        moving=np.flatnonzero(self.model.body_dofnum>0)
        self.model.body_mass[moving]*=mass_scale;self.model.body_inertia[moving]*=mass_scale
        mujoco.mj_setConst(self.model,self.data)
        self.kp=np.full(14,60.*gain_scale);self.kd=np.full(14,1.5*gain_scale)
        self.horizon=int(horizon);self.training=training;self.action_scale=action_scale
        self.disturbance_scale=disturbance_scale;self.dt=.02;self.substeps=10
        self.render_mode=render_mode;self.renderer=None
        self.action_space=spaces.Box(-1.,1.,shape=(14,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(114,),dtype=np.float32)
        self.limiter=TargetLimiter(self.low+.01,self.high-.01,dt=self.dt,speed=command_speed,acceleration=command_acceleration)
        self.last_action=np.zeros(14);self.disturbance=np.zeros(14)
        self.clip_index=self.frame=self.steps=0;self._warnings=0
        self.last_desired=np.zeros(14);self.last_command=np.zeros(14)
        self.last_info={}
        for q in self.clips:
            if np.any(q<self.low+.01) or np.any(q>self.high-.01):raise ValueError('Reference outside model margins')

    def target(self,offset=0):return self.clips[self.clip_index][min(len(self.clips[self.clip_index])-1,max(0,self.frame+offset))]
    def target_velocity(self):return (self.target(1)-self.target(-1))/(2*self.dt)
    def target_acceleration(self):return (self.target(1)-2*self.target()+self.target(-1))/self.dt**2
    def _obs(self):
        phase=self.source_phases[self.clip_index][self.frame]*2*np.pi
        return np.concatenate([(self.target()-self.data.qpos[self.qids])*10,
            self.data.qvel[self.vids]/2,self.target()/3,self.target_velocity(),self.target_acceleration()/2,
            self.last_action,(self.limiter.position-self.target())*10,self.limiter.velocity,
            [np.sin(phase),np.cos(phase)]]).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);options=options or {};mujoco.mj_resetData(self.model,self.data)
        self.clip_index=int(options.get('clip_index',self.np_random.integers(len(self.clips))))
        n=len(self.clips[self.clip_index])
        self.frame=int(options.get('start_frame',self.np_random.integers(max(1,n-self.horizon))))
        if not 0<=self.clip_index<len(self.clips) or not 0<=self.frame<n-1:raise ValueError('Invalid episode start')
        noise=float(options.get('initial_noise',.006 if self.training else 0.))
        self.data.qpos[self.qids]=np.clip(self.target()+self.np_random.uniform(-noise,noise,14),self.low+.01,self.high-.01)
        self.data.qvel[:]=0;self.last_action[:]=0
        self.limiter.reset(self.data.qpos[self.qids])
        self.last_desired=self.target().copy();self.last_command=self.limiter.position.copy()
        strength=.05*self.disturbance_scale
        self.disturbance=self.np_random.uniform(-strength,strength,14)
        self.steps=0;self._warnings=0;self.physics_step_count=0
        mujoco.mj_forward(self.model,self.data)
        return self._obs(),{'clip_index':self.clip_index,'frame':self.frame}

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(14,) or not np.isfinite(action).all():raise ValueError('Invalid arm policy action')
        action=np.clip(action,-1,1)
        target=self.target(1).copy()
        # Preserve an explicit common start/end command. The learned residual
        # fades only near neutral, and this transition is part of evaluation.
        neutral=np.array(self.dataset['neutral_arm_pose'])
        residual_weight=min(1.,float(np.max(abs(target-neutral)))/.1)
        desired=target+self.action_scale*action*residual_weight
        desired=np.clip(desired,self.low+.01,self.high-.01)
        command,command_velocity,command_acceleration=self.limiter.step(desired)
        self.last_desired=desired.copy();self.last_command=command.copy()
        return self._physics_step(command,target,action,command_velocity,command_acceleration)

    def step_command(self,command):
        """Replay an exported learned q target without running the policy."""
        command=np.asarray(command,dtype=float)
        if command.shape!=(14,) or not np.isfinite(command).all() or np.any(command<self.low) or np.any(command>self.high):
            raise ValueError('Invalid replay command')
        velocity=(command-self.limiter.position)/self.dt
        acceleration=(velocity-self.limiter.velocity)/self.dt
        self.limiter.position=command.copy();self.limiter.velocity=velocity.copy()
        self.last_desired=command.copy();self.last_command=command.copy()
        return self._physics_step(command,self.target(1).copy(),np.zeros(14),velocity,acceleration)

    def _physics_step(self,command,target,action,command_velocity,command_acceleration):
        peak_speed=peak_accel=peak_torque=depth=0.;contact_pairs=set();contact_substeps=0
        previous_velocity=self.data.qvel[self.vids].copy()
        for _ in range(self.substeps):
            torque=self.kp*(command-self.data.qpos[self.qids])-self.kd*self.data.qvel[self.vids]
            torque=np.clip(torque,-self.torque_limits,self.torque_limits)
            self.data.ctrl[self.aids]=torque;self.data.qfrc_applied[self.vids]=self.disturbance
            mujoco.mj_step(self.model,self.data)
            self.physics_step_count+=1
            velocity=self.data.qvel[self.vids].copy()
            peak_speed=max(peak_speed,float(np.max(abs(velocity))))
            peak_accel=max(peak_accel,float(np.max(abs(velocity-previous_velocity)))/self.model.opt.timestep)
            peak_torque=max(peak_torque,float(np.max(abs(torque/self.torque_limits))))
            previous_velocity=velocity
            if self.data.ncon:contact_substeps+=1
            for contact in self.data.contact[:self.data.ncon]:
                depth=max(depth,-float(contact.dist))
                names=sorted(self.model.body(int(self.model.geom_bodyid[g])).name for g in (contact.geom1,contact.geom2))
                contact_pairs.add(' / '.join(names))
        self.frame=min(self.frame+1,len(self.clips[self.clip_index])-1);self.steps+=1
        error=target-self.data.qpos[self.qids]
        finite=np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        warnings=sum(int(w.number) for w in self.data.warning)
        terminated=bool(not finite or warnings>self._warnings or np.max(abs(error))>.6 or depth>.015)
        self._warnings=warnings
        reward=(float(np.exp(-np.mean(error**2)/.0016)+.2*np.exp(-np.max(error**2)/.01)
            -.01*np.mean(action**2)-.01*np.mean((action-self.last_action)**2)
            -.002*np.mean((command_acceleration/self.limiter.acceleration)**2)
            -100*depth-.05*contact_substeps/self.substeps) if finite else -10.)
        truncated=bool(self.steps>=self.horizon or self.frame>=len(self.clips[self.clip_index])-1)
        self.last_action=action.copy()
        info={'position_rmse_rad':float(np.sqrt(np.mean(error**2))),'peak_abs_error_rad':float(np.max(abs(error))),
            'peak_actual_speed_rad_s':peak_speed,'peak_actual_acceleration_rad_s2':peak_accel,
            'peak_command_speed_rad_s':float(np.max(abs(command_velocity))),
            'peak_command_acceleration_rad_s2':float(np.max(abs(command_acceleration))),
            'peak_torque_fraction':peak_torque,'contact_substeps':contact_substeps,
            'contact_pairs':sorted(contact_pairs),'maximum_penetration_m':depth,
            'joint_limit_violation_rad':max(0.,float(np.max(np.maximum(self.low-self.data.qpos[self.qids],self.data.qpos[self.qids]-self.high)))),
            'clip_index':self.clip_index,'reference_frame':self.frame,'numerical_warnings':warnings,
            'physics_steps':self.physics_step_count,'robot_commands_sent':False}
        self.last_info=info
        return self._obs(),reward,terminated,truncated,info

    def render(self):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,height=600,width=800)
        camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.9];camera.distance=2.6;camera.azimuth=160;camera.elevation=-8
        self.renderer.update_scene(self.data,camera=camera);return self.renderer.render()
    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None
