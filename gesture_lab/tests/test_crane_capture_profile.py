"""Provided robot FK projected into pose landmarks, not human camera accuracy.

These source-bound tests protect the recording's gesture distinctions and
event contract. They do not establish the unconfirmed motion labels, GMR
interpretation, real-person detection quality, or permission to move a robot.
"""
from copy import deepcopy
import json
from pathlib import Path
import random
import unittest

from crane_vision import CraneRecognizer, REFERENCE_IDS, REFERENCE_INTENTS, validate_reference_config
from capture_pose_fixture import load_preview, projected_pose, sample_preview

ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT/'motion_training/runs/capsules_20261128_v2'
SOURCES = {
    '2611280003_1': ('MOVE_LEFT', 'b81b618cfc33b96119f74509870fbc321e557ac950ddb31d873dc7c8208d77f9'),
    '2611280004_2': ('MOVE_RIGHT', 'c04fed08b9f418fb9efbb04dfbc6195052129343f86cf4500c9a21a8b631c597'),
    '2611280005_3': ('HOIST_UP', '9048a54d747920e6bb2af3d1f1eaea22a80ed37daf6b56cba1cb00aeaf722c7c'),
    '2611280006_4': ('HOIST_DOWN', 'a699095a20d2c958545884e86a3b5e9eb268e053f38996612462cf78daf8f3ed'),
    '2611280008_6': ('EMERGENCY_STOP', 'ce28b56d17a4bb1af4236ef166affd7a069ef1c855105c352fde760e71e9d31c'),
    '2611280009_7': ('WORK_COMPLETE', 'a9f07f8a07536487dcff00370102192fd3308f00c9c8490b7b023286b2ebacf8'),
}


def events(recognizer, samples):
    output = []
    for at, _, pose in samples:
        result = recognizer.update(pose, at)
        if result['candidate_event']:
            output.append(result)
        assert result['execution_allowed'] is False
        assert result['robot_action'] is None
    return output


class RecordingProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.captures = {key: load_preview(CAPTURES/key/'body_preview.json') for key in SOURCES}

    def test_all_six_recordings_keep_reference_and_intent_across_view_and_speed(self):
        for reference, data in self.captures.items():
            for yaw in (0, -30, 30):
                for speed in (.75, 1., 1.25):
                    with self.subTest(reference=reference, yaw=yaw, speed=speed):
                        found = events(CraneRecognizer(), sample_preview(data, yaw_degrees=yaw, speed=speed))
                        self.assertEqual([(r['reference_id'], r['candidate']) for r in found],
                                         [(reference, SOURCES[reference][0])])
                        self.assertEqual(found[0]['latest_event']['reference_id'], reference)
                        self.assertFalse(found[0]['label_assignment_confirmed'])
                        self.assertFalse(found[0]['evidence']['source_interpretation_confirmed'])

    def test_source_interpretation_and_provenance_are_explicit(self):
        for reference, data in self.captures.items():
            self.assertEqual(data['profile_applies_to_recording'], 'unconfirmed')
            self.assertEqual(data['assumed_profile'], 'gmr_g1_29dof_xyzw')
            self.assertEqual(len(data['archive_sha256']), 64)
            expected = SOURCES[reference][1]
            if expected:
                self.assertEqual(data['archive_sha256'], expected)
            self.assertEqual(data['frame_count'], len(data['frames']))

    def test_actual_label_config_has_seven_canonical_refs_and_no_confirmed_claim(self):
        path = ROOT/'gesture_lab/config/crane_reference_labels.json'
        options = validate_reference_config(json.loads(path.read_text(encoding='utf8')))
        self.assertEqual(options['reference_intents'], REFERENCE_INTENTS)
        self.assertFalse(options['labels_confirmed'])

    def test_swapping_direction_assignment_changes_label_not_observed_reference(self):
        mapping = dict(REFERENCE_INTENTS)
        mapping[REFERENCE_IDS['provided_1']] = 'MOVE_RIGHT'
        mapping[REFERENCE_IDS['provided_2']] = 'MOVE_LEFT'
        for ref in ('2611280003_1', '2611280004_2'):
            found = events(CraneRecognizer(reference_intents=mapping), sample_preview(self.captures[ref]))
            self.assertEqual([(r['reference_id'], r['candidate']) for r in found], [(ref, mapping[ref])])

    def test_invalid_label_config_is_rejected_instead_of_guessing_a_mapping(self):
        base = {'version': 1, 'profile': 'provided_recordings_v1', 'labels_confirmed': False,
                'labels': dict(REFERENCE_INTENTS)}
        variants = []
        for key, value in [('version', True), ('labels_confirmed', 'false'), ('profile', 'wrong')]:
            v = deepcopy(base); v[key] = value; variants.append(v)
        for value in ({}, {'provided_1': 'MOVE_LEFT'}, {**REFERENCE_INTENTS, 'x': 'STOP'},
                      {**REFERENCE_INTENTS, '2611280003_1': ['MOVE_LEFT']},
                      {**REFERENCE_INTENTS, '2611280003_1': 'MOVE_RIGHT'}):
            v = deepcopy(base); v['labels'] = value; variants.append(v)
        for value in variants:
            with self.assertRaises(ValueError):
                validate_reference_config(value)

    def test_derived_stop_is_the_raised_hold_from_clip_three_frame_486(self):
        data = self.captures['2611280005_3']
        neutral = projected_pose(data['frames'][0])
        raised = projected_pose(data['frames'][486])
        # Left shoulder/elbow/wrist remain at the common neutral posture.
        for i in (11, 13, 15):
            raised[i] = deepcopy(neutral[i])
        samples = [(i/30, 0, deepcopy(neutral if i < 30 else raised)) for i in range(150)]
        found = events(CraneRecognizer(), samples)
        self.assertEqual([(r['reference_id'], r['candidate']) for r in found],
                         [(REFERENCE_IDS['derived_stop'], 'STOP')])

    def test_fixed_raised_poses_cannot_supply_repeated_motion_or_convergence(self):
        for ref, source_frame in [('2611280003_1', 450), ('2611280004_2', 700),
                                  ('2611280008_6', 790), ('2611280009_7', 400)]:
            data = self.captures[ref]
            pose = projected_pose(data['frames'][source_frame])
            found = events(CraneRecognizer(), [(i/30, source_frame, pose) for i in range(120)])
            self.assertEqual(found, [], ref)

    def test_small_landmark_noise_and_camera_roll_do_not_exchange_six_and_seven(self):
        for ref in ('2611280008_6', '2611280009_7'):
            rng = random.Random(31)
            samples = []
            for at, i, pose in sample_preview(self.captures[ref], yaw_degrees=20, roll_degrees=8):
                for p in pose:
                    for axis in ('x', 'y', 'z'):
                        p[axis] += rng.uniform(-.0005, .0005)
                samples.append((at, i, pose))
            found = events(CraneRecognizer(), samples)
            self.assertEqual([r['candidate'] for r in found], [SOURCES[ref][0]])

    def test_occlusion_does_not_rearm_a_still_held_stop_pose(self):
        data = self.captures['2611280005_3']
        neutral, pose = (projected_pose(data['frames'][i]) for i in (0, 486))
        samples = [(i/30, 0, deepcopy(neutral if i < 30 else pose)) for i in range(150)]
        samples[80] = (80/30, 486, None)
        found = events(CraneRecognizer(), samples)
        self.assertEqual([r['candidate'] for r in found], ['STOP'])

    def test_downward_demo_crop_preserves_repetition_before_original_return(self):
        data = self.captures['2611280006_4']
        for yaw in (0, -30, 30):
            for speed in (.75, 1., 1.25):
                with self.subTest(yaw=yaw, speed=speed):
                    neutral = projected_pose(data['frames'][0], yaw_degrees=yaw)
                    samples = [(i/30, 0, neutral) for i in range(24)]
                    for i in range(int(5.1/speed*30)+1):
                        source_frame = min(760, 250+round(i/30*100*speed))
                        samples.append((.8+i/30, source_frame,
                                        projected_pose(data['frames'][source_frame], yaw_degrees=yaw)))
                    found = events(CraneRecognizer(), samples)
                    self.assertEqual([(r['reference_id'], r['candidate']) for r in found],
                                     [('2611280006_4', 'HOIST_DOWN')])


if __name__ == '__main__':
    unittest.main()
