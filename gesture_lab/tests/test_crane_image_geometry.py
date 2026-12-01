"""Native camera aspect ratios and an actual CPU pose-model image regression.

The bundled human photo is a static pose, not hand-sign accuracy data. No camera,
microphone, network, robot transport or motion output is opened by these tests.
"""
from copy import deepcopy
from pathlib import Path
import unittest

import cv2

from crane_vision import CraneRecognizer, _normalize
from test_crane_vision import frame
from test_crane_ergonomics import natural_rest, sign_pose


ROOT = Path(__file__).resolve().parents[1]


def square_pose():
    pose = deepcopy(frame('neutral'))
    # Keep the same visible body inside both landscape and square frame bounds.
    for point in pose:
        point.x = .5 + (point.x-.5)*.65
        point.y = .28 + (point.y-.45)*.65
        point.z *= .65
    return pose


class ImageAspectGeometryTests(unittest.TestCase):
    def test_native_rectangular_coordinates_preserve_body_geometry_and_arming(self):
        square = square_pose()
        expected = _normalize(square, 0, require_nose=False)
        self.assertIsNotNone(expected)
        for aspect in (.5625, .6671875, .75, 1., 1.25):
            with self.subTest(height_over_width=aspect):
                native = deepcopy(square)
                for point in native:
                    point.y /= aspect
                actual = _normalize(native, 0, require_nose=False, image_aspect=aspect)
                self.assertIsNotNone(actual)
                for index in expected['body_points']:
                    for a, b in zip(actual['body_points'][index], expected['body_points'][index]):
                        self.assertAlmostEqual(a, b, places=12)
                recognizer = CraneRecognizer()
                for i in range(7):
                    state = recognizer.update(native, i*.05, image_aspect=aspect)
                self.assertTrue(state['armed'])
                self.assertFalse(state['candidate_event'])

    def test_square_default_is_unchanged(self):
        pose = square_pose()
        self.assertEqual(_normalize(pose, 0, require_nose=False),
                         _normalize(pose, 0, require_nose=False, image_aspect=1.))

    def test_frame_bounds_are_checked_before_coordinate_conversion(self):
        pose = square_pose()
        pose[16].y = 1.1  # Scaling first would incorrectly bring this inside.
        self.assertIsNone(_normalize(pose, 0, require_nose=False, image_aspect=.5))
        result = CraneRecognizer().update(pose, 0, image_aspect=.5)
        self.assertTrue(result['dropped'])
        self.assertFalse(result['candidate_event'])

    def test_invalid_aspect_cannot_arm_or_keep_an_event(self):
        for aspect in (None, True, 0, -.1, float('nan'), float('inf'), 100):
            with self.subTest(aspect=aspect):
                result = CraneRecognizer().update(square_pose(), 0, image_aspect=aspect)
                self.assertIn('invalid_image_aspect', result['reasons'])
                self.assertFalse(result['armed'])
                self.assertFalse(result['event_valid'])


class ImagePlaneCameraRecognitionTests(unittest.TestCase):
    @staticmethod
    def native(pose, aspect=.75):
        value = deepcopy(pose)
        for point in value:
            point.y /= aspect
        return value

    def test_seven_camera_signs_work_once_with_depth_estimation_noise(self):
        expected = {'left':'MOVE_LEFT','right':'MOVE_RIGHT','up':'HOIST_UP','down':'HOIST_DOWN',
                    'stop':'STOP','emergency':'EMERGENCY_STOP','complete':'WORK_COMPLETE'}
        for kind, intent in expected.items():
            with self.subTest(sign=kind):
                recognizer = CraneRecognizer()
                for i in range(11):
                    recognizer.update(self.native(natural_rest()), i/30, image_aspect=.75, image_plane=True)
                # A human moves into the gesture. Teleporting both wrists from
                # rest to overhead between sparse frames is intentionally rejected.
                first = sign_pose(kind, 0, natural_other=kind not in ('emergency','complete'))
                rest = natural_rest()
                for i in range(1,13):
                    transition = deepcopy(rest)
                    for j,p in enumerate(transition):
                        for axis in ('x','y','z'):
                            setattr(p,axis,getattr(rest[j],axis)+(getattr(first[j],axis)-getattr(rest[j],axis))*i/12)
                    recognizer.update(self.native(transition), .35+i/30, image_aspect=.75, image_plane=True)
                events = []
                for i in range(181):
                    pose = self.native(sign_pose(kind, i/30, natural_other=kind not in ('emergency','complete')))
                    # Finite image-depth estimates must not alter visible geometry.
                    pose[15].z = 1.4 if i % 2 else -.8
                    pose[16].z = -.9 if i % 2 else 1.3
                    result = recognizer.update(pose, .8+i/30, image_aspect=.75, image_plane=True)
                    if result['candidate_event']:
                        events.append(result['candidate'])
                    self.assertFalse(result['execution_allowed'])
                self.assertEqual(events, [intent])

    def test_impossible_image_geometry_and_missing_joints_remain_invalid(self):
        for problem in ('zero_forearm','missing_wrist','clipped_hip','low_visibility'):
            pose = self.native(natural_rest())
            if problem == 'zero_forearm':
                pose[16].x, pose[16].y = pose[14].x, pose[14].y
            elif problem == 'missing_wrist':
                pose[16] = None
            elif problem == 'clipped_hip':
                pose[23].y = 1.1
            else:
                pose[15].visibility = .2
            result = CraneRecognizer().update(pose, 0, image_aspect=.75, image_plane=True)
            self.assertTrue(result['dropped'], problem)
            self.assertFalse(result['candidate_event'])

    def test_changing_geometry_discards_previous_temporal_evidence(self):
        recognizer = CraneRecognizer()
        for i in range(11):
            result = recognizer.update(natural_rest(), i/30)
        self.assertTrue(result['armed'])
        result = recognizer.update(self.native(natural_rest()), .4, image_aspect=.75, image_plane=True)
        self.assertEqual(result['reasons'], ['image_geometry_changed'])
        self.assertFalse(result['armed'])
        self.assertFalse(result['event_valid'])

    def test_diagram_profile_does_not_silently_switch_geometry(self):
        from crane_vision import PROFILE
        result = CraneRecognizer(profile=PROFILE['id']).update(natural_rest(), 0, image_plane=True)
        self.assertEqual(result['reasons'], ['image_plane_requires_recording_profile'])


class ActualHumanImageGeometryTests(unittest.TestCase):
    def test_lite_and_full_models_accept_visible_human_geometry_at_native_aspect(self):
        from runtime import make_landmarker, prepare_image
        raw = cv2.imread(str(ROOT/'assets/pose.jpg'))
        self.assertIsNotNone(raw)
        prepared, image = prepare_image(raw)
        aspect = prepared.shape[0]/prepared.shape[1]
        self.assertNotEqual(aspect, 1.)
        for variant in ('lite', 'full'):
            with self.subTest(model=variant), make_landmarker(variant) as model:
                detected = model.detect(image)
                self.assertEqual(len(detected.pose_landmarks), 1)
                pose = detected.pose_landmarks[0]
                self.assertIsNotNone(_normalize(pose, 0, require_nose=False, image_aspect=aspect))
                state = CraneRecognizer().update(pose, 0, image_aspect=aspect)
                self.assertFalse(state['dropped'])
                self.assertFalse(state['candidate_event'])
                camera_state = CraneRecognizer().update(pose, 0, image_aspect=aspect, image_plane=True)
                self.assertFalse(camera_state['dropped'])
                self.assertFalse(camera_state['candidate_event'])


if __name__ == '__main__':
    unittest.main()
