"""Behavioral tests for the custom demo gestures, using no ML dependencies."""

import copy
import math
from types import SimpleNamespace
import unittest

from vision import UPPER_BODY_CONNECTIONS, classify_pose


def pose(left="DOWN", right="DOWN"):
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.98,
                                 presence=0.96) for _ in range(33)]
    coordinates = {11: (0.62, 0.36), 12: (0.38, 0.36),
                   23: (0.60, 0.69), 24: (0.40, 0.69)}
    shapes = {
        "DOWN": ((0.02, 0.15), (0.03, 0.30)),
        "UP": ((0.02, -0.16), (0.03, -0.30)),
        "HORIZONTAL": ((0.15, 0.0), (0.32, 0.0)),
    }
    for shoulder, elbow, wrist, shape, direction in (
        (11, 13, 15, left, 1), (12, 14, 16, right, -1),
    ):
        sx, sy = coordinates[shoulder]
        for index, (dx, dy) in zip((elbow, wrist), shapes[shape]):
            coordinates[index] = (sx + direction * dx, sy + dy)
    for index, (x, y) in coordinates.items():
        landmarks[index].x, landmarks[index].y = x, y
    return landmarks


class ClassifyPoseTests(unittest.TestCase):
    def test_three_deliberate_signals(self):
        for left, right, expected in (
            ("DOWN", "UP", "CALL"),
            ("HORIZONTAL", "HORIZONTAL", "HOLD"),
            ("UP", "UP", "DONE"),
        ):
            with self.subTest(expected=expected):
                label, confidence = classify_pose(pose(left, right))
                self.assertEqual(label, expected)
                self.assertGreaterEqual(confidence, 0.6)

    def test_neutral_is_explicitly_confident_for_gate_reset(self):
        self.assertEqual(classify_pose(pose()), ("UNKNOWN", 0.96))

    def test_anatomical_left_arm_does_not_trigger_call(self):
        self.assertEqual(classify_pose(pose("UP", "DOWN")), ("UNKNOWN", 0.0))

    def test_reflected_coordinates_preserve_anatomical_signal(self):
        landmarks = pose("DOWN", "UP")
        for landmark in landmarks:
            landmark.x = 1.0 - landmark.x
        self.assertEqual(classify_pose(landmarks)[0], "CALL")

    def test_scale_translation_and_small_camera_roll(self):
        # The same body should survive a different camera distance/location.
        for left, right, expected in (
            ("DOWN", "UP", "CALL"),
            ("HORIZONTAL", "HORIZONTAL", "HOLD"),
            ("UP", "UP", "DONE"),
        ):
            landmarks = pose(left, right)
            angle = math.radians(9)
            for landmark in landmarks:
                x, y = (landmark.x - 0.5) * 0.78, (landmark.y - 0.5) * 0.78
                landmark.x = 0.53 + x * math.cos(angle) - y * math.sin(angle)
                landmark.y = 0.48 + x * math.sin(angle) + y * math.cos(angle)
            with self.subTest(expected=expected):
                self.assertEqual(classify_pose(landmarks)[0], expected)

    def test_small_landmark_jitter_is_tolerated(self):
        landmarks = pose("HORIZONTAL", "HORIZONTAL")
        landmarks[13].y += 0.012
        landmarks[14].y -= 0.010
        landmarks[15].y -= 0.008
        landmarks[16].y += 0.011
        self.assertEqual(classify_pose(landmarks)[0], "HOLD")

    def test_wrist_alone_above_head_is_not_enough(self):
        landmarks = pose("DOWN", "UP")
        landmarks[14].y = 0.47  # elbow still down; wrist remains high
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_bent_arms_are_not_horizontal_hold(self):
        landmarks = pose("HORIZONTAL", "HORIZONTAL")
        landmarks[13].y += 0.13
        landmarks[14].y += 0.13
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_mixed_or_partial_signal_is_not_confident_neutral(self):
        landmarks = pose("DOWN", "DOWN")
        landmarks[16].y -= 0.14
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))
        self.assertEqual(classify_pose(pose("UP", "HORIZONTAL")), ("UNKNOWN", 0.0))

    def test_missing_or_short_input(self):
        for landmarks in (None, [], pose()[:24]):
            with self.subTest(landmarks=landmarks):
                self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))
        landmarks = pose()
        landmarks[15] = None
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_low_visibility_or_presence_on_any_required_joint(self):
        for joint in (11, 12, 13, 14, 15, 16, 23, 24):
            for attribute in ("visibility", "presence"):
                landmarks = pose("UP", "UP")
                setattr(landmarks[joint], attribute, 0.3)
                with self.subTest(joint=joint, attribute=attribute):
                    self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_presence_is_optional_but_visibility_is_required(self):
        landmarks = pose("DOWN", "UP")
        for landmark in landmarks:
            del landmark.presence
        self.assertEqual(classify_pose(landmarks), ("CALL", 0.98))
        landmarks[13].presence = None
        self.assertEqual(classify_pose(landmarks), ("CALL", 0.98))
        del landmarks[13].visibility
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_nan_and_infinite_observations_are_unknown(self):
        for attribute in ("x", "y", "z", "visibility", "presence"):
            for invalid in (float("nan"), float("inf")):
                landmarks = pose("DOWN", "UP")
                setattr(landmarks[14], attribute, invalid)
                with self.subTest(attribute=attribute, invalid=invalid):
                    self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_clipped_arm_is_not_accepted(self):
        for x, y in ((-0.1, 0.06), (0.5, 0.0), (1.0, 0.4), (0.5, 1.2)):
            landmarks = pose("DOWN", "UP")
            landmarks[16].x, landmarks[16].y = x, y
            with self.subTest(x=x, y=y):
                self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_degenerate_torso_is_unknown(self):
        landmarks = pose("UP", "UP")
        landmarks[12].x = landmarks[11].x
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))
        landmarks = pose("UP", "UP")
        landmarks[23].y = landmarks[24].y = 0.37
        self.assertEqual(classify_pose(landmarks), ("UNKNOWN", 0.0))

    def test_unneeded_lower_body_landmarks_do_not_block_upper_body(self):
        landmarks = pose("DOWN", "UP")
        landmarks[31].visibility = 0.0
        landmarks[31].y = 1.2
        self.assertEqual(classify_pose(landmarks)[0], "CALL")

    def test_does_not_mutate_input(self):
        landmarks = pose("DOWN", "UP")
        before = copy.deepcopy(landmarks)
        classify_pose(landmarks)
        self.assertEqual(landmarks, before)

    def test_connections_are_only_valid_upper_body_pairs(self):
        self.assertTrue(UPPER_BODY_CONNECTIONS)
        self.assertTrue(all(a != b and a in {11, 12, 13, 14, 15, 16, 23, 24}
                            and b in {11, 12, 13, 14, 15, 16, 23, 24}
                            for a, b in UPPER_BODY_CONNECTIONS))


if __name__ == "__main__":
    unittest.main()
