"""Actual MuJoCo dynamics and PD torques; reset is the only qpos assignment.

This initial experiment fixes the pelvis, tracks 17 waist/arm joints and holds
the legs. It does not learn free-standing balance or connect to robot hardware.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from motion_contract import JOINT_NAMES
from tracking_dataset import CONTROLLED, load_dataset


def fixed_model(model_path):
    path=Path(model_path).resolve()
    root=ET.fromstring(path.read_bytes())
    compiler=root.find('compiler')
    compiler.set('meshdir',str((path.parent/compiler.get('meshdir','')).resolve()))
    base=root.find('worldbody/body')
    if base is None or base.get('name')!='pelvis': raise ValueError('Expected G1 pelvis root')
    removed=0
    for child in list(base):
        if child.tag=='freejoint' or (child.tag=='joint' and child.get('type')=='free'):
            base.remove(child);removed+=1
    if removed!=1: raise ValueError('Expected one floating base to fix')
    for keyframe in list(root.findall('keyframe')):root.remove(keyframe)
    # Fixed at its authored height; the official collision geometries remain.
    xml=ET.tostring(root,encoding='unicode')
    model=mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep=.002
    model.opt.gravity[:]=[0,0,-9.81]
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if model.nq!=29 or model.nv!=29 or model.nu!=29:raise ValueError('Expected 29 hinge coordinates and motors')
    return model, hashlib.sha256(path.read_bytes()).hexdigest(), hashlib.sha256(xml.encode()).hexdigest()


class G1TrackingEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':50}

    def __init__(self, model_path, dataset_dir, *, horizon=400, training=True, render_mode=None):
        super().__init__()
        self.dataset,self.clips=load_dataset(dataset_dir)
        self.model,self.source_model_sha256,self.fixed_model_sha256=fixed_model(model_path)
        self.data=mujoco.MjData(self.model)
        self.horizon=int(horizon);self.training=training;self.render_mode=render_mode;self.renderer=None
        self.jids=np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINT_NAMES])
        if np.any(self.jids<0):raise ValueError('Missing named G1 joints')
        self.qids=self.model.jnt_qposadr[self.jids];self.vids=self.model.jnt_dofadr[self.jids]
        self.aids=np.array([int(np.flatnonzero(self.model.actuator_trnid[:,0]==j)[0]) for j in self.jids])
        self.low,self.high=self.model.jnt_range[self.jids].T.copy()
        self.torque_limit=np.max(np.abs(self.model.actuator_ctrlrange[self.aids]),axis=1)
        if np.any(self.torque_limit<=0):raise ValueError('Missing actuator torque limits')
        self.kp=np.array([70.]*12+[35.]*3+[25.,25.,20.,20.,7.,5.,5.]*2)
        self.kd=np.array([3.]*12+[2.]*3+[1.5,1.5,1.,1.,.35,.25,.25]*2)
        self.controlled=np.array(CONTROLLED)
        self.action_scale=.25
        self.action_space=spaces.Box(-1.,1.,shape=(17,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(87,),dtype=np.float32)
        self.dt=.02;self.substeps=10
        for clip in self.clips:
            if np.any(clip<self.low-1e-5) or np.any(clip>self.high+1e-5):
                raise ValueError('A conditioned target exceeds official model limits; no implicit target clipping')
        self.last_action=np.zeros(17);self.clip_index=0;self.frame=0;self.steps=0
        self.disturbance=np.zeros(29);self._warn_count=0

    def _target(self, future=0):return self.clips[self.clip_index][min(len(self.clips[self.clip_index])-1,self.frame+future)]

    def _target_velocity(self):return (self._target(1)-self._target())/self.dt

    def _obs(self):
        indices=self.controlled
        phase=self.frame/max(1,len(self.clips[self.clip_index])-1)*2*np.pi
        return np.concatenate(((self._target()-self.data.qpos[self.qids])[indices]*5,
            self.data.qvel[self.vids][indices]/5,self._target()[indices]/3,
            self._target_velocity()[indices]/2,self.last_action,[np.sin(phase),np.cos(phase)])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed);options=options or {}
        mujoco.mj_resetData(self.model,self.data)
        self.clip_index=int(options.get('clip_index',self.np_random.integers(len(self.clips))))
        n=len(self.clips[self.clip_index])
        self.frame=int(options.get('start_frame',self.np_random.integers(max(1,n-self.horizon))))
        if not 0<=self.frame<n-1:raise ValueError('Invalid reference start')
        q=self._target().copy()
        noise=float(options.get('initial_noise',.03 if self.training else .02))
        q[self.controlled]+=self.np_random.uniform(-noise,noise,17)
        self.data.qpos[self.qids]=np.clip(q,self.low+.001,self.high-.001)
        self.data.qvel[:]=0
        self.disturbance[:]=0
        self.disturbance[self.controlled]=self.np_random.uniform(-.15,.15,17)
        self.steps=0;self.last_action[:]=0;self._warn_count=0
        mujoco.mj_forward(self.model,self.data)
        return self._obs(),{'clip_index':self.clip_index,'frame':self.frame}

    def step(self, action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(17,) or not np.isfinite(action).all():raise ValueError('Invalid policy action')
        action=np.clip(action,-1,1)
        target=self._target(1).copy();velocity=self._target_velocity().copy()
        desired=target.copy();desired[self.controlled]+=self.action_scale*action
        desired=np.clip(desired,self.low+.001,self.high-.001)
        torque=np.zeros(29)
        for _ in range(self.substeps):
            torque=self.kp*(desired-self.data.qpos[self.qids])+self.kd*(velocity-self.data.qvel[self.vids])
            torque=np.clip(torque,-self.torque_limit,self.torque_limit)
            self.data.ctrl[self.aids]=torque
            self.data.qfrc_applied[self.vids]=self.disturbance
            mujoco.mj_step(self.model,self.data)
        self.frame=min(self.frame+1,len(self.clips[self.clip_index])-1);self.steps+=1
        error=(target-self.data.qpos[self.qids])[self.controlled]
        velocity_error=(velocity-self.data.qvel[self.vids])[self.controlled]
        finite=np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        warnings=sum(int(item.number) for item in self.data.warning)
        terminated=bool(not finite or warnings>self._warn_count or np.max(np.abs(error))>1.2)
        self._warn_count=warnings
        rmse=float(np.sqrt(np.mean(error**2)))
        reward=float(np.exp(-np.mean(error**2)/.01)+.15*np.exp(-np.mean(velocity_error**2)/4)
                     -.003*np.mean(action**2)-.002*np.mean((action-self.last_action)**2)) if finite else -10.
        self.last_action=action.copy()
        truncated=bool(self.steps>=self.horizon or self.frame>=len(self.clips[self.clip_index])-1)
        info={'position_rmse_rad':rmse,'peak_abs_error_rad':float(np.max(np.abs(error))),
              'peak_joint_speed_rad_s':float(np.max(np.abs(self.data.qvel[self.vids][self.controlled]))),
              'peak_motor_fraction':float(np.max(np.abs(torque/self.torque_limit))),
              'contact_count':int(self.data.ncon),'clip_index':self.clip_index,'reference_frame':self.frame,
              'physics_steps':self.steps*self.substeps,'numerical_warnings':warnings,
              'robot_commands_sent':False}
        return self._obs(),reward,terminated,truncated,info

    def render(self):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,height=480,width=640)
        camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.85];camera.distance=2.6;camera.azimuth=135;camera.elevation=-10
        self.renderer.update_scene(self.data,camera=camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
