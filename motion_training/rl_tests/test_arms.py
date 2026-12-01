"""Offline physical/model/command invariants for the arms-only experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'motion_training'))
from arms_model import ARM_NAMES, MODEL_PATH, NEUTRAL, build_model, named_indices
from motion_contract import JOINT_NAMES
from arms_dataset import load_arms_dataset, minimum_jerk, pace_curve
from arms_env import G1ArmsEnv, TargetLimiter
from scipy.interpolate import PchipInterpolator

DATASET=ROOT/'motion_training/runs/arms14_dataset_v3'


class ModelTests(unittest.TestCase):
    def test_locked_model_retains_reference_geometry_at_the_named_stance(self):
        original=mujoco.MjModel.from_xml_path(str(MODEL_PATH));old=mujoco.MjData(original)
        joints=[original.joint(name).id for name in JOINT_NAMES]
        old.qpos[original.jnt_qposadr[joints]]=NEUTRAL;mujoco.mj_forward(original,old)
        model,metadata,_=build_model();data=mujoco.MjData(model)
        _,qids,_,_=named_indices(model);data.qpos[qids]=NEUTRAL[15:];mujoco.mj_forward(model,data)
        self.assertEqual((model.nq,model.nv,model.nu),(14,14,14))
        self.assertFalse(metadata['simulates_robot_balance_firmware'])
        for body in ('pelvis','left_hip_roll_link','right_ankle_roll_link','torso_link','left_wrist_yaw_link','right_wrist_yaw_link'):
            np.testing.assert_allclose(data.body(body).xpos,old.body(body).xpos,atol=1e-7)
            np.testing.assert_allclose(data.body(body).xmat,old.body(body).xmat,atol=1e-7)
        for name in JOINT_NAMES[:15]:self.assertEqual(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name),-1)
        self.assertEqual(model.ngeom,original.ngeom)
        np.testing.assert_array_equal(model.opt.gravity,[0,0,-9.81])
    def test_floating_model_has_base_ground_and_all_joints(self):
        model,metadata,_=build_model(fixed_chest=False,ground=True)
        self.assertEqual((model.nq,model.nv,model.nu),(36,35,29))
        self.assertTrue(metadata['ground_present']);self.assertFalse(metadata['fixed_chest'])
        self.assertGreaterEqual(model.geom('ground').id,0)


class LimiterTests(unittest.TestCase):
    def test_extreme_reversals_obey_speed_acceleration_and_bounds(self):
        limiter=TargetLimiter(np.full(3,-1.),np.full(3,1.));limiter.reset(np.zeros(3))
        for i in range(1600):
            target=np.array([5 if i%600<300 else -5,np.sin(i*.12)*2,np.cos(i*.08)*3])
            q,v,a=limiter.step(target)
            self.assertLessEqual(float(np.max(abs(v))),.50000001)
            self.assertLessEqual(float(np.max(abs(a))),1.00000001)
            self.assertTrue(np.all(abs(q)<=1))
    def test_local_pacing_preserves_endpoints_and_monotonic_phase(self):
        t=np.arange(101)/20
        q=np.column_stack([np.tanh((t-2.5)*6),np.sin(t)])
        curve=PchipInterpolator(t,q,axis=0)
        times,phase,values,report=pace_curve(curve,t[-1])
        self.assertTrue(np.all(np.diff(phase)>=0))
        np.testing.assert_allclose(values[[0,-1]],q[[0,-1]],atol=1e-8)
        self.assertLessEqual(report['command_peak_speed_rad_s'],.3501)
        self.assertLessEqual(report['command_peak_acceleration_rad_s2'],.7001)


class ArmsPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.report,cls.clips,cls.phases=load_arms_dataset(DATASET)
    def env(self,**kwargs):
        env=G1ArmsEnv(DATASET,**kwargs);self.addCleanup(env.close);return env
    def test_dataset_covers_six_recordings_and_explicit_derived_stop(self):
        self.assertEqual(len(self.clips),7)
        self.assertFalse(self.report['source_mapping_verified']);self.assertFalse(self.report['robot_execution_allowed'])
        for record,q in zip(self.report['clips'],self.clips):
            np.testing.assert_allclose(q[0],NEUTRAL[15:],atol=1e-6)
            np.testing.assert_allclose(q[-1],NEUTRAL[15:],atol=1e-6)
            self.assertGreater(record['final_minimum_model_clearance_m'],0)
            self.assertLessEqual(record['reference_peak_speed_rad_s'],.351)
            self.assertLessEqual(record['reference_peak_acceleration_rad_s2'],.701)
        self.assertEqual(self.report['clips'][-1]['derivation']['source_frame'],486)
        self.assertFalse(self.report['clips'][-1]['derivation']['new_raw_recording'])
    def test_step_changes_state_only_through_physics(self):
        env=self.env(training=False)
        env.reset(seed=2,options={'clip_index':3,'start_frame':800})
        q=env.data.qpos.copy()
        with patch('arms_env.mujoco.mj_step',return_value=None) as step:
            env.step(np.ones(14)*.2)
        self.assertEqual(step.call_count,10);np.testing.assert_array_equal(q,env.data.qpos)
        self.assertEqual(env.data.time,0)
        env.reset(seed=2,options={'clip_index':3,'start_frame':800})
        env.step(np.ones(14)*.2)
        self.assertAlmostEqual(env.data.time,.02)
        self.assertGreater(np.max(abs(env.data.qpos-q)),1e-7)
    def test_fixed_contract_and_substep_metrics(self):
        env=self.env(training=False);obs,_=env.reset(seed=1,options={'clip_index':6,'start_frame':200})
        self.assertEqual(obs.shape,(114,));self.assertEqual(env.action_space.shape,(14,))
        np.testing.assert_array_equal(env.kp,np.full(14,60.));np.testing.assert_array_equal(env.kd,np.full(14,1.5))
        for _ in range(80):
            _,reward,terminated,_,info=env.step(np.zeros(14))
            self.assertFalse(terminated);self.assertTrue(np.isfinite(reward));self.assertFalse(info['robot_commands_sent'])
            self.assertLessEqual(info['peak_torque_fraction'],1.00001)
            self.assertLessEqual(info['peak_command_speed_rad_s'],.500001)
            self.assertLessEqual(info['peak_command_acceleration_rad_s2'],1.000001)
    def test_invalid_action_does_not_step_physics(self):
        env=self.env();env.reset(seed=1)
        for action in (np.zeros(13),np.full(14,np.nan),np.full(14,np.inf)):
            before=env.data.qpos.copy();time=env.data.time
            with self.assertRaises(ValueError):env.step(action)
            np.testing.assert_array_equal(before,env.data.qpos);self.assertEqual(time,env.data.time)


if __name__=='__main__':unittest.main()
