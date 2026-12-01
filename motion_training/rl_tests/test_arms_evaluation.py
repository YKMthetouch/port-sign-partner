import sys
import unittest
from pathlib import Path
import numpy as np
import mujoco

TRAINING=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TRAINING))
from arms_evaluation import checkpoint_score,targets_digest
from arms_model import build_model,NEUTRAL
from arms_ik import WristPriorityProjector
from arms_standing import StandingExperiment
from arms_replay import validate_command_rows
from arms_replay import replay_episode
from arms_env import G1ArmsEnv
from arms_balance_load import BalanceLoadProbe
from arms_handoff import run_handoff


class EvaluationContractTests(unittest.TestCase):
    def test_incomplete_or_contacting_rollout_cannot_win_by_low_error(self):
        def report(rmse,completed=True,contacts=0):
            return {'position_rmse_rad':rmse,'episodes':[{'completed':completed,'numerical_warnings':0,
                'joint_limit_violation_rad':0.,'contact_substeps':contacts,'peak_abs_error_rad':.1}]}
        clean=checkpoint_score(report(.04))
        self.assertLess(clean,checkpoint_score(report(.001,completed=False)))
        self.assertLess(clean,checkpoint_score(report(.001,contacts=1)))
    def test_target_hash_changes_with_order_and_value(self):
        a=[[0.,1.],[2.,3.]]
        self.assertEqual(targets_digest(a),targets_digest([[0.,1.],[2.,3.]]))
        self.assertNotEqual(targets_digest(a),targets_digest(list(reversed(a))))
        self.assertNotEqual(targets_digest(a),targets_digest([[0.,1.],[2.,3.0001]]))
        with self.assertRaises(ValueError):targets_digest([[float('nan')]])
    def test_real_backend_rejects_acceleration_and_nonreturn(self):
        neutral=NEUTRAL[15:];valid=np.repeat(neutral[None,:],5,axis=0)
        validate_command_rows(valid)
        bad=valid.copy();bad[2,0]+=.005
        with self.assertRaises(ValueError):validate_command_rows(bad)
        bad=valid.copy();bad[-1,0]+=.0001
        with self.assertRaises(ValueError):validate_command_rows(bad)
    def test_jitter_replay_counts_real_substeps_and_reports_wall_time(self):
        env=G1ArmsEnv(TRAINING/'runs/arms14_dataset_v3',training=False,horizon=20000)
        try:
            commands=np.repeat(NEUTRAL[15:][None,:],31,axis=0)
            result,_=replay_episode(env,0,commands,hold_substeps='jitter')
            self.assertEqual(result['target_hold_milliseconds_range'],[20.,24.])
            self.assertAlmostEqual(result['physical_elapsed_seconds'],result['physics_steps']*.002,places=9)
            self.assertGreater(result['physics_steps'],300)
            self.assertLess(result['physics_steps'],360)
            self.assertEqual(result['target_velocity_with_actual_period_rad_s'],0.)
        finally:env.close()


class WristIKTests(unittest.TestCase):
    def test_feasible_neutral_is_not_changed(self):
        model,_,_=build_model();projector=WristPriorityProjector(model)
        q,meta=projector.project_wrist_priority(NEUTRAL[15:])
        np.testing.assert_array_equal(q,NEUTRAL[15:]);self.assertFalse(meta['changed'])
    def test_invasive_capture_pose_is_adapted_with_bounded_joint_change(self):
        path=TRAINING/'runs/arms14_dataset_v3/2611280009_7_projection.npz'
        with np.load(path,allow_pickle=False) as values:source=np.array(values['smoothed_source'][30])
        model,_,_=build_model();projector=WristPriorityProjector(model)
        projected,meta=projector.project_wrist_priority(source)
        self.assertGreaterEqual(projector.minimum_margin(projected),-1e-4)
        self.assertLessEqual(np.max(abs(projected-source)),.650001)
        self.assertTrue(np.isfinite(projected).all())
        if 'shoulder_seed_wrist_error_m' in meta:
            self.assertLessEqual(max(meta['wrist_error_m']),max(meta['shoulder_seed_wrist_error_m'])+.001)


class StandingTests(unittest.TestCase):
    def test_initial_floor_gap_and_free_base_dynamics(self):
        env=StandingExperiment();env.reset()
        bottom=env.data.geom_xpos[env.foot_geoms,2]-env.model.geom_size[env.foot_geoms,0]
        self.assertAlmostEqual(float(np.min(bottom)),.002,places=8)
        q=env.data.qpos.copy();info=env.step(NEUTRAL[15:])
        self.assertFalse(np.array_equal(q,env.data.qpos))
        self.assertAlmostEqual(env.data.time,.02,places=9)
        self.assertTrue(np.isfinite(env.data.qvel).all())
        self.assertFalse(env.meta['simulates_robot_balance_firmware'])
    def test_static_inverse_wrench_zmp_matches_com_projection(self):
        probe=BalanceLoadProbe();com,wrench,zmp=probe.step(NEUTRAL[15:])
        np.testing.assert_allclose(zmp,com[:2],atol=1e-10)
        self.assertGreater(probe.margin(com[:2]),0.)
        self.assertLess(probe.margin([2.,2.]),0.)
        self.assertGreater(wrench[2],300.)
    def test_controller_handoff_runs_physics_but_is_explicitly_hypothetical(self):
        commands=np.repeat(NEUTRAL[15:][None,:],21,axis=0)
        result,arrays=run_handoff(commands,fade_seconds=1.)
        self.assertEqual(result['final_phase'],'completed_unverified')
        self.assertTrue(result['passed_under_this_assumption'])
        self.assertFalse(result['firmware_weight_blending_known'])
        self.assertTrue(result['synthetic_telemetry'])
        self.assertGreater(result['physics_steps'],500)
        self.assertEqual(arrays['weights'][-1],0.)

if __name__=='__main__':unittest.main()
