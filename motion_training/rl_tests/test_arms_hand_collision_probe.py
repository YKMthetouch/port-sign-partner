"""Checks the added hand screen's physical effect and unchanged inertia."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from arms_model import build_model, NEUTRAL
from arms_hand_collision_probe import make_probe_model, pose_contacts


class RubberHandCollisionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / 'rubber_hand_probe.xml'
        cls.model, cls.metadata = make_probe_model(cls.path)
        cls.original, _, _ = build_model()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_exactly_two_hand_masks_change_without_inertial_change(self):
        self.assertEqual(len(self.metadata['changed_geom_ids']), 2)
        self.assertTrue(all(self.metadata['invariants_unchanged'].values()))
        self.assertEqual(self.metadata['total_mass_kg_before'], self.metadata['total_mass_kg_after'])
        self.assertEqual(self.metadata['additional_mass_kg'], 0.)
        self.assertEqual({r['mesh'] for r in self.metadata['hand_geometry']},
                         {'left_rubber_hand', 'right_rubber_hand'})

    def test_known_frozen_actual_pose_exposes_previously_ignored_hand_contact(self):
        # Frozen 14-arm PPO clip1 actual_q frame712. This is a geometric
        # regression fixture, not a command to execute or a safety certificate.
        q = np.array([-.2798461722039652, .40651501022241227, -1.6785451608042843,
                      1.046141033187841, -1.8510441995403963, -.014112806523005433,
                      .1134221365617553, -1.3030280789871267, -.4398181239775218,
                      1.4845210925290604, 1.621011202014128, 1.8422314590144686,
                      -.06589994487419087, -7.214567076486675e-06])
        old, _ = pose_contacts(self.original, [q])
        extra, _ = pose_contacts(self.model, [q])
        self.assertEqual(old['contact_frames'], 0)
        self.assertEqual(extra['contact_frames'], 1)
        self.assertGreater(extra['maximum_penetration_m'], .01)
        self.assertTrue(any(p['hand_involved'] and 'left_hip_roll_link' in p['bodies']
                            for p in extra['pairs']))

    def test_common_neutral_does_not_create_spurious_contact(self):
        result, _ = pose_contacts(self.model, [NEUTRAL[15:]])
        self.assertEqual(result['contact_frames'], 0)

    def test_previous_probe_is_not_overwritten(self):
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            make_probe_model(self.path)
        self.assertEqual(before, self.path.read_bytes())


if __name__ == '__main__':
    unittest.main()
