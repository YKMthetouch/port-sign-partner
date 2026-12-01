"""The standing surrogate must preserve learned arm commands physically."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arms_standing_hold_sweep import ControlledStanding
from arms_dataset import load_arms_dataset
from physics_model_reference import resolve_physics_model

ROOT=Path(__file__).resolve().parents[2]


class StandingDiagnosticContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset,_,_=load_arms_dataset(ROOT/'motion_training/runs/arms14_demo_hand_v4')
        cls.model_path=resolve_physics_model(dataset['physics_model'],profile='g1_29_arms14')

    def env(self):
        return ControlledStanding(self.model_path,{'name':'test','kp':2.,'kd':.8,'yaw_kp':3.,'yaw_kd':.6,'waist_bias':[0,0,-.05]})

    def test_masked_policy_observation_does_not_replace_physical_arm_state(self):
        env=self.env();env.reset()
        env.data.qpos[env.qids[15:]]+=np.linspace(-.04,.04,14)
        env.data.qvel[env.vids[15:]]=np.linspace(-.02,.02,14)
        mujoco.mj_forward(env.model,env.data)
        physical_q=env.data.qpos.copy();physical_dq=env.data.qvel.copy()
        _,_,_,q,dq=env._policy_inputs()
        self.assertTrue(np.array_equal(q[env.policy_arm],env.policy.default_positions[env.policy_arm]))
        self.assertTrue(np.array_equal(dq[env.policy_arm],np.zeros(14)))
        self.assertTrue(np.array_equal(env.data.qpos,physical_q))
        self.assertTrue(np.array_equal(env.data.qvel,physical_dq))

    def test_applied_pd_torque_uses_original_float64_learned_arm_array(self):
        env=self.env();env.reset()
        path=ROOT/'motion_training/runs/arms14_ppo_hand_v1/rollouts/2611280005_3.npz'
        with np.load(path,allow_pickle=False) as a:
            commands=a['commands'];request=commands[int(np.argmax(np.max(abs(commands),axis=1)))].copy()
        before=request.copy()
        expected=np.clip(env.kp[15:]*(request-env.data.qpos[env.qids[15:]])-env.kd[15:]*env.data.qvel[env.vids[15:]],-env.limits[15:],env.limits[15:])
        original=mujoco.mj_step;sent=[]
        def observe(model,data):
            sent.append(data.ctrl[env.aids[15:]].copy());original(model,data)
        with patch('arms_standing.mujoco.mj_step',side_effect=observe):env.step(request)
        self.assertTrue(np.array_equal(request,before))
        self.assertTrue(np.array_equal(env.last_effective_targets[15:],request))
        np.testing.assert_allclose(sent[0],expected,rtol=0,atol=1e-12)
        self.assertEqual(len(sent),10)
        self.assertTrue(np.array_equal(env.kp[15:],np.repeat(60.,14)))
        self.assertTrue(np.array_equal(env.kd[15:],np.repeat(1.5,14)))


if __name__=='__main__':unittest.main()
