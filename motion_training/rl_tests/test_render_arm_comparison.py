"""Saved-array alignment/identity tests; no display, dynamics, or hardware."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from render_arm_comparison import matched_source, validate_saved_rollout, frame_schedule, load_run, build_recorded_model
from arms_model import NEUTRAL


class ComparisonTests(unittest.TestCase):
    def test_declared_hand_collision_model_uses_its_exact_xml_and_meshes(self):
        path=Path(__file__).resolve().parents[1]/'runs/arms14_ppo_hand_v1/config.json'
        if not path.exists():self.skipTest('Hand-collision run configuration absent')
        meta=json.loads(path.read_text())['model']
        model,actual,_=build_recorded_model(meta)
        self.assertEqual(actual['derived_model_sha256'],meta['derived_model_sha256'])
        self.assertEqual(model.nq,14)
        changed=deepcopy(meta);changed['physics_model']['sha256']='0'*64
        with self.assertRaises(ValueError):build_recorded_model(changed)
        changed=deepcopy(meta);changed.pop('physics_model')
        with self.assertRaises(ValueError):build_recorded_model(changed)

    def test_source_queries_preserve_full_recording_phase_when_cropped(self):
        raw=np.repeat(np.arange(101)[:,None],29,axis=1).astype(float)
        q,indices=matched_source(raw,np.array([.2,.33,.8]),None)
        np.testing.assert_allclose(indices,[20,33,80])
        np.testing.assert_allclose(q[:,0],[20,33,80])

    def test_stop_uses_fixed_source_frame_and_neutral_left_arm(self):
        raw=np.arange(101*29,dtype=float).reshape(101,29)/1000
        before=raw.copy()
        q,indices=matched_source(raw,np.array([0,.5,1]),{'source_frame':48})
        np.testing.assert_allclose(indices,[48]*3)
        np.testing.assert_allclose(q[:,7:],np.repeat(raw[48,22:][None,:],3,axis=0))
        np.testing.assert_allclose(q[:,:7],np.repeat(NEUTRAL[15:22][None,:],3,axis=0))
        np.testing.assert_array_equal(raw,before)

    def test_derived_frame_is_not_clamped_or_guessed(self):
        for frame in (-1,101,1.5,True,None):
            with self.assertRaises(ValueError):matched_source(np.zeros((101,29)),np.zeros(3),{'source_frame':frame})

    def test_rollout_requires_equal_finite_shape_and_monotonic_phase(self):
        good={k:np.zeros((10,14)) for k in ('commands','actual_q','reference')}
        good['source_phase']=np.linspace(0,1,10)
        validate_saved_rollout(good,10)
        for field,bad in [('commands',np.zeros((9,14))),('actual_q',np.full((10,14),np.nan)),
                          ('reference',np.zeros((10,29))),('source_phase',np.linspace(1,0,10)),
                          ('source_phase',np.linspace(0,1.1,10))]:
            data=deepcopy(good);data[field]=bad
            with self.assertRaises(ValueError):validate_saved_rollout(data,10)

    def test_time_schedule_keeps_original_rollout_indices_and_final_frame(self):
        frames=frame_schedule(200,700,fps=15,speed=1)
        self.assertEqual(frames[0],200);self.assertEqual(frames[-1],700)
        self.assertTrue(np.all(np.diff(frames)>=0));self.assertEqual(len(frames),151)
        self.assertEqual(frame_schedule(200,700,fps=15,speed=2)[-1],700)

    def test_saved_velocity_and_acceleration_are_optional_but_strictly_validated(self):
        good={k:np.zeros((10,14)) for k in ('commands','actual_q','reference','actual_dq','actual_ddq')}
        good['source_phase']=np.linspace(0,1,10)
        validated=validate_saved_rollout(good,10)
        self.assertIn('actual_dq',validated)
        for field,bad in [('actual_dq',np.zeros((10,13))),('actual_ddq',np.full((10,14),np.inf)),('unexpected',np.zeros(1))]:
            data=deepcopy(good);data[field]=bad
            with self.assertRaises(ValueError):validate_saved_rollout(data,10)

    def test_real_ik_rollouts_keep_original_crop_phase(self):
        run=Path(__file__).resolve().parents[1]/'runs/arms14_ppo_ik_v1'
        if not (run/'fidelity/fidelity.json').exists():self.skipTest('IK artifacts absent')
        *_,clips=load_run(run)
        self.assertEqual(len(clips),7)
        down=next(c for c in clips if c['id']=='2611280006_4')
        self.assertEqual(down['meta']['source_excerpt_frames'],[250,760])
        self.assertAlmostEqual(down['source_indices'][down['first']],250,delta=2)
        self.assertAlmostEqual(down['source_indices'][down['last']],760,delta=2)
        self.assertIn('actual_dq',down['arrays'])

    def test_invalid_timing_is_rejected(self):
        for args in [(-1,100,15,1),(1,1,15,1),(1,100,0,1),(1,100,15,0),(1,100,31,1)]:
            with self.assertRaises(ValueError):frame_schedule(*args)

    def test_real_benchmark_rollouts_match_hash_bound_source_and_training(self):
        run=Path(__file__).resolve().parents[1]/'runs/arms14_ppo_v1'
        if not run.exists():self.skipTest('benchmark artifacts absent')
        _,_,config,evaluation,_,clips=load_run(run)
        self.assertTrue(evaluation['parameters_changed'])
        self.assertEqual(len(clips),7)
        self.assertEqual(config['control_hz'],50)
        for clip in clips:
            n=clip['meta']['frames']
            for name in ('raw','reference','commands','actual_q'):
                self.assertEqual(clip['arrays'][name].shape,(n,14))
            self.assertGreater(clip['last'],clip['first'])
            self.assertLess(clip['last'],n)


if __name__=='__main__':unittest.main()
