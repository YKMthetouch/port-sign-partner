"""Native 23-DOF model and actual ten-arm dynamics; never robot transport."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'motion_training'))
sys.path.insert(0,str(ROOT/'gesture_lab'))
from arms10_model import build_model,named_indices,ARM_NAMES,MODEL_PATH,NEUTRAL_ARM,DUMMY_NAMES
from arms10_dataset import load_arms10_dataset
from arms10_env import G1Arms10Env
from learned_arm_contract import get_profile

DATASET=ROOT/'motion_training/runs/arms10_dataset_v1'


class NativeModelTests(unittest.TestCase):
    def test_native_geometry_inertia_and_sdk_arm_order(self):
        model,meta,xml=build_model()
        self.assertEqual((model.nq,model.nv,model.nu),(10,10,10))
        self.assertEqual(ARM_NAMES,get_profile('g1_23_arms10').joint_names)
        self.assertEqual(meta['native_free_base_joint_count'],23)
        self.assertTrue(meta['native_23dof_geometry_and_inertia'])
        self.assertTrue(meta['not_29dof_wrist_zero_substitution'])
        self.assertEqual(set(meta['removed_detached_index_padding_bodies_at_z20m']),set(DUMMY_NAMES))
        self.assertFalse(meta['simulates_robot_balance_firmware'])
        source=ET.fromstring(MODEL_PATH.read_bytes())
        for name in ('left_wrist_roll_rubber_hand','right_wrist_roll_rubber_hand','torso_link','pelvis'):
            authored=source.find(".//body[@name='"+name+"']/inertial")
            self.assertAlmostEqual(model.body(name).mass,float(authored.get('mass')),places=9)
        for name in DUMMY_NAMES:self.assertEqual(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name),-1)
        _,qids,_,_=named_indices(model);data=mujoco.MjData(model);data.qpos[qids]=NEUTRAL_ARM
        mujoco.mj_forward(model,data)
        self.assertEqual(data.ncon,0)
        self.assertLess(np.max(data.xpos[:,2]),3.)

    def test_modified_native_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            altered=Path(tmp)/'g1_23dof.xml';altered.write_bytes(MODEL_PATH.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Pinned 23-DOF model changed'):build_model(altered)


class NativePhysicsTests(unittest.TestCase):
    def env(self,**kwargs):
        value=G1Arms10Env(DATASET,**kwargs);self.addCleanup(value.close);return value

    def test_source_trace_and_exact_ten_arrays(self):
        report,clips,phases=load_arms10_dataset(DATASET)
        self.assertEqual(report['profile'],'g1_23_arms10')
        self.assertEqual(len(clips),7)
        self.assertEqual(len(report['dropped_source_joint_names']),4)
        self.assertFalse(report['source_files_modified']);self.assertFalse(report['robot_execution_allowed'])
        for info,clip,phase in zip(report['clips'],clips,phases):
            self.assertEqual(clip.shape,(info['frames'],10))
            np.testing.assert_allclose(clip[[0,-1]],np.repeat(NEUTRAL_ARM[None,:],2,axis=0),atol=1e-6)
            self.assertTrue(np.all(np.diff(phase)>=0))
            self.assertEqual(len(info['source_archive_sha256']),64)
            self.assertGreater(info['final_minimum_model_clearance_m'],0)

    def test_mj_step_is_the_only_runtime_position_update(self):
        env=self.env(training=False);options={'clip_index':3,'start_frame':800}
        env.reset(seed=14,options=options);before=env.data.qpos.copy()
        with patch('arms10_env.mujoco.mj_step',return_value=None) as step:
            env.step(np.ones(10)*.2)
        self.assertEqual(step.call_count,10);np.testing.assert_array_equal(before,env.data.qpos)
        self.assertEqual(env.data.time,0)
        env.reset(seed=14,options=options);env.step(np.ones(10)*.2)
        self.assertAlmostEqual(env.data.time,.02)
        self.assertGreater(np.max(abs(env.data.qpos-before)),1e-7)

    def test_seed_reset_command_shape_and_contract_are_deterministic(self):
        env=self.env(training=False);options={'clip_index':6,'start_frame':200,'initial_noise':.01}
        first,_=env.reset(seed=27,options=options);q=env.data.qpos.copy()
        second,_=env.reset(seed=27,options=options)
        np.testing.assert_array_equal(first,second);np.testing.assert_array_equal(q,env.data.qpos)
        self.assertEqual(first.shape,(82,));self.assertEqual(env.action_space.shape,(10,))
        np.testing.assert_array_equal(env.kp,np.full(10,60));np.testing.assert_array_equal(env.kd,np.full(10,1.5))
        for _ in range(60):
            _,reward,done,_,info=env.step(np.zeros(10))
            self.assertFalse(done);self.assertTrue(np.isfinite(reward));self.assertFalse(info['robot_commands_sent'])
            self.assertEqual(info['contact_substeps'],0)
            self.assertLessEqual(info['peak_command_speed_rad_s'],.500001)
            self.assertLessEqual(info['peak_command_acceleration_rad_s2'],1.000001)

    def test_invalid_action_fails_without_physics_or_source_change(self):
        env=self.env();env.reset(seed=1)
        before=hashlib.sha256((DATASET/'dataset.npz').read_bytes()).hexdigest()
        for action in (np.zeros(14),np.full(10,np.nan),np.full(10,np.inf)):
            q=env.data.qpos.copy();t=env.data.time
            with self.assertRaises(ValueError):env.step(action)
            np.testing.assert_array_equal(q,env.data.qpos);self.assertEqual(t,env.data.time)
        self.assertEqual(before,hashlib.sha256((DATASET/'dataset.npz').read_bytes()).hexdigest())

    def test_physics_clock_counts_actual_variable_hold_substeps(self):
        env=self.env(training=False);env.reset(seed=12,options={'clip_index':0,'start_frame':0})
        total=0
        for hold in (10,12,11,12,10):
            env.substeps=hold
            _,_,_,_,info=env.step_command(env.target())
            total+=hold
            self.assertEqual(info['physics_steps'],total)
            self.assertEqual(env.physics_step_count,total)
            self.assertAlmostEqual(env.data.time,total*.002,places=10)
        env.reset(seed=12,options={'clip_index':0,'start_frame':0})
        self.assertEqual(env.physics_step_count,0)


if __name__=='__main__':unittest.main()
