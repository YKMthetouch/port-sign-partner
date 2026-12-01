"""Frozen reference comparison and explicit hand geometry in new physics env."""
from pathlib import Path
import unittest
import numpy as np
from arms_dataset import load_arms_dataset
from arms_env import G1ArmsEnv
from arms_model import ROOT


class HandAwareReferenceTests(unittest.TestCase):
    def test_only_clip1_inactive_shoulder_changes_and_all_source_phases_remain(self):
        base, old, old_phase = load_arms_dataset(ROOT/'motion_training/runs/arms14_demo_ik_v5')
        new, updated, phase = load_arms_dataset(ROOT/'motion_training/runs/arms14_demo_hand_v4')
        self.assertEqual([c['id'] for c in base['clips']], [c['id'] for c in new['clips']])
        for index, (a, b, p, q) in enumerate(zip(old, updated, old_phase, phase)):
            np.testing.assert_array_equal(p, q)
            if index:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_array_equal(a[:, 2:], b[:, 2:])
                np.testing.assert_array_equal(a[[0,-1]], b[[0,-1]])
                self.assertLessEqual(float(np.max(abs(a-b))), .106)
                self.assertGreater(float(np.max(abs(a-b))), .1)

    def test_new_environment_has_both_hand_collisions_enabled(self):
        env = G1ArmsEnv(ROOT/'motion_training/runs/arms14_demo_hand_v4', training=False)
        try:
            self.assertFalse(env.model_meta['explicit_model_override_used'])
            count=0
            for g in range(env.model.ngeom):
                mid=int(env.model.geom_dataid[g])
                if mid>=0 and env.model.mesh(mid).name in ('left_rubber_hand','right_rubber_hand'):
                    self.assertEqual(int(env.model.geom_contype[g]), 1)
                    self.assertEqual(int(env.model.geom_conaffinity[g]), 1)
                    count+=1
            self.assertEqual(count,2)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
