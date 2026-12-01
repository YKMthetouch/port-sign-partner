"""Candidate-only planning checks. No SDK, network or robot execution."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'motion_training'))
from normal_return_planner import plan_normal_return,validate_sequence


def fixture():
    t=np.linspace(0,1,201);q=.12*(t**3*(10+t*(-15+6*t)))
    return np.r_[q,q[-2::-1]][:,None]


class NormalReturnPlannerTests(unittest.TestCase):
    def test_returns_to_rest_without_mutating_input_or_authorizing_execution(self):
        rows=fixture();before=rows.copy();result=plan_normal_return(rows,100,joint_limits=[[-1,1]])
        self.assertTrue(np.array_equal(rows,before))
        self.assertTrue(np.array_equal(result['targets'][:101],rows[:101]))
        self.assertTrue(np.array_equal(result['targets'][-1],rows[0]))
        self.assertLessEqual(result['peak_target_speed_rad_s'],.500001)
        self.assertLessEqual(result['peak_target_acceleration_rad_s2'],1.00001)
        self.assertFalse(result['physical_validation_performed'])
        self.assertFalse(result['robot_execution_allowed'])
        self.assertFalse(result['live_controller_integration'])
        self.assertTrue(result['new_local_path_requires_physics_validation'])
        phases=[p for p in result['return_source_phase'] if p is not None]
        self.assertTrue(all(a>=b for a,b in zip(phases,phases[1:])))
        self.assertEqual(phases[-1],0.)

    def test_rejects_bad_source_limits_nonfinite_and_invalid_cut(self):
        rows=fixture()
        for cut in [True,-1,0,len(rows)-1,1.5]:
            with self.subTest(cut=cut),self.assertRaises(ValueError):plan_normal_return(rows,cut,joint_limits=[[-1,1]])
        for bad in [np.full_like(rows,np.nan),rows.astype(bool),rows.astype(str)]:
            with self.assertRaises(ValueError):plan_normal_return(bad,100,joint_limits=[[-1,1]])
        for limits in [[[1,-1]],[[0,.1]],[[float('nan'),1]],[[0,1],[0,1]]]:
            with self.assertRaises(ValueError):plan_normal_return(rows,100,joint_limits=limits)

    def test_rejects_discontinuous_source_or_nonrest_finish(self):
        rows=fixture();rows[1]=.005
        with self.assertRaisesRegex(ValueError,'acceleration'):validate_sequence(rows,[[-1,1]])
        rows=fixture();rows[-1]=.001
        with self.assertRaisesRegex(ValueError,'return to its start'):validate_sequence(rows,[[-1,1]])

    def test_rejects_braking_path_outside_joint_margin(self):
        # Source obeys 1rad/s² but the slower candidate brake requires more
        # distance. A tight admissible joint envelope must reject that path.
        velocity=np.r_[np.arange(1,21)*.02,np.arange(19,-1,-1)*.02]
        forward=np.r_[0.,np.cumsum(velocity)*.02]
        rows=np.r_[forward,forward[-2::-1]][:,None]
        candidate=plan_normal_return(rows,20,joint_limits=[[-1.,1.]])
        self.assertGreater(float(candidate['targets'].max()),float(rows.max())+.01)
        tight=[[-1.,float(rows.max())+.015000001]]
        validate_sequence(rows,tight)
        with self.assertRaisesRegex(ValueError,'joint margin'):plan_normal_return(rows,20,joint_limits=tight)

    def test_all_21_candidates_exactly_match_separately_simulated_arrays(self):
        sys.path.insert(0,str(ROOT/'gesture_lab'))
        from learned_arm_contract import get_profile
        from learned_arm_backend import validate_trajectory
        profile=get_profile('g1_29_arms14')
        run=ROOT/'motion_training/runs';report=json.loads((run/'reverse_return_20261129_tangent_v2/diagnostic.json').read_text())
        self.assertEqual(len(report['cases']),21)
        for case in report['cases']:
            with self.subTest(reference=case['reference_id'],fraction=case['fraction']):
                with np.load(run/'arms14_ppo_hand_v1/rollouts'/(case['reference_id']+'.npz'),allow_pickle=False) as archive:rows=np.array(archive['commands'])
                result=plan_normal_return(rows,case['plan']['cut_frame'],joint_limits=profile.limits)
                with np.load(run/'reverse_return_20261129_tangent_v2'/f"{case['reference_id']}_{case['fraction']:g}.npz",allow_pickle=False) as archive:
                    np.testing.assert_array_equal(result['targets'],archive['commands'])
                self.assertTrue(case['physics']['passed'])
                self.assertEqual(case['physics']['contact_substeps'],0)
                artifact={'format':'learned_arm_motion/v1','profile':profile.name,'joint_names':list(profile.joint_names),
                    'fps':50,'controller':{'kp':60,'kd':1.5,'dq':0,'tau':0},'frames':result['targets'].tolist()}
                validate_trajectory(artifact)


if __name__=='__main__':unittest.main()
