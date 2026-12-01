"""Synthetic temporal evidence tests; no camera/model/robot or accuracy claim."""
import copy
import math
import random
from types import SimpleNamespace
import unittest
from functools import partial

from crane_vision import CraneRecognizer as BaseCraneRecognizer, INTENTS, PROFILE

CraneRecognizer = partial(BaseCraneRecognizer, profile=PROFILE['id'])


def frame(kind="neutral", t=0., *, side="right", mirror=False):
    """Construct plausible visible upper limbs in anatomical body coordinates."""
    coordinates = {0: (0, -.6), 11: (-.44, 0), 12: (.44, 0),
                   23: (-.4, 1.12), 24: (.4, 1.12),
                   13: (-.50, .45), 15: (-.52, .9),
                   14: (.50, .45), 16: (.52, .9)}
    elbow, wrist, sign = (14, 16, 1) if side == "right" else (13, 15, -1)
    wave = math.sin(2 * math.pi * 1.5 * t)
    if kind == "move":
        coordinates[elbow] = (sign * 1.12, 0)
        coordinates[wrist] = (sign * (1.25 + .3 * wave), -.2)
    elif kind == "stop":
        coordinates[elbow], coordinates[wrist] = (sign * .95, 0), (sign * 1.50, 0)
    elif kind == "up":
        coordinates[elbow] = (sign * .65, -.55)
        coordinates[wrist] = (sign * (.75 + .2 * math.cos(2 * math.pi * t)),
                              -1.15 + .2 * math.sin(2 * math.pi * t))
    elif kind == "down":
        coordinates[elbow], coordinates[wrist] = (sign * .85, .1), (sign * 1.15, .45 + .45 * wave)
    elif kind == "emergency":
        for e, w, direction in ((13, 15, -1), (14, 16, 1)):
            coordinates[e], coordinates[w] = (direction * .8, -.35), (direction * (1 + .27 * wave), -.9)
    elif kind == "complete":
        coordinates.update({13: (-.68, -.35), 14: (.68, -.35),
                            15: (.18, -1.05), 16: (-.18, -1.05)})
    elif kind == "hands_up":
        coordinates.update({13: (-.5, -.55), 14: (.5, -.55),
                            15: (-.55, -1.1), 16: (.55, -1.1)})
    elif kind == "t_pose":
        coordinates.update({13: (-.95, 0), 14: (.95, 0), 15: (-1.5, 0), 16: (1.5, 0)})
    points = [SimpleNamespace(x=.5, y=.5, z=0., visibility=.98, presence=.96) for _ in range(33)]
    for index, (x, y) in coordinates.items():
        points[index].x = .5 - .25 * x
        points[index].y = .45 + .25 * y
    if mirror:
        for p in points:
            p.x = 1 - p.x
    return points


def run(recognizer, kind, *, start=0., seconds=3.6, fps=30, **options):
    states = []
    for i in range(round(seconds * fps) + 1):
        t = start + i / fps
        states.append(recognizer.update(frame(kind, t, **options), t))
    return states


class CraneVisionTests(unittest.TestCase):
    def assert_candidate(self, kind, expected, **options):
        recognizer = CraneRecognizer()
        run(recognizer, "neutral", seconds=.8, **options)
        states = run(recognizer, kind, start=.9, **options)
        state = states[-1]
        self.assertEqual(state["candidate"], expected, state)
        self.assertEqual(state["status"], "candidate_unverified")
        self.assertEqual(state["intent"], "UNKNOWN")
        self.assertFalse(state["execution_allowed"])
        self.assertIsNone(state["robot_action"])
        self.assertTrue(state["calibration_required"])
        self.assertTrue(any(s["stable_candidate"] and s["candidate_event"] for s in states))
        return states

    def test_seven_candidates_have_distinct_synthetic_temporal_evidence(self):
        for kind, expected, side in (("move", "MOVE_LEFT", "left"), ("move", "MOVE_RIGHT", "right"),
                ("up", "HOIST_UP", "right"), ("down", "HOIST_DOWN", "right"),
                ("stop", "STOP", "right"), ("emergency", "EMERGENCY_STOP", "right"),
                ("complete", "WORK_COMPLETE", "right")):
            with self.subTest(expected=expected):
                self.assert_candidate(kind, expected, side=side)

    def test_static_or_jittering_arms_do_not_become_travel_or_hoist(self):
        for kind in ("move", "hands_up", "t_pose", "up", "down"):
            recognizer = CraneRecognizer()
            seen = set()
            for i in range(120):
                pose = frame(kind, 0)
                pose[16].x += .001 * math.sin(i)
                result = recognizer.update(pose, i / 30)
                seen.add(result["candidate"])
            self.assertFalse(seen & {"MOVE_LEFT", "MOVE_RIGHT", "HOIST_UP", "HOIST_DOWN", "EMERGENCY_STOP"}, seen)

    def test_up_down_waving_overhead_is_not_a_winding_circle(self):
        recognizer = CraneRecognizer()
        seen = set()
        for i in range(120):
            t = i / 30
            pose = frame("up", t)
            pose[16].x = .5 - .25 * .75
            seen.add(recognizer.update(pose, t)["candidate"])
        self.assertNotIn("HOIST_UP", seen)

    def test_neutral_is_visible_held_arms_down_and_dropout_is_not_neutral(self):
        recognizer = CraneRecognizer()
        state = run(recognizer, "neutral", seconds=.8)[-1]
        self.assertTrue(state["neutral"])
        self.assertIsNone(state["candidate"])
        self.assertFalse(recognizer.update(None, .9)["neutral"])

    def test_stop_overrides_old_travel_cycle_history(self):
        recognizer = CraneRecognizer()
        self.assertEqual(run(recognizer, "move")[-1]["candidate"], "MOVE_RIGHT")
        states = run(recognizer, "stop", start=3.7, seconds=.8)
        self.assertEqual(states[-1]["candidate"], "STOP")
        self.assertLess(states[-1]["evidence"]["window_seconds"], 2.41)

    def test_bilateral_fast_sweeps_replace_travel_and_are_not_complete(self):
        recognizer = CraneRecognizer()
        run(recognizer, "move")
        states = run(recognizer, "emergency", start=3.7, seconds=3.6)
        self.assertEqual(states[-1]["candidate"], "EMERGENCY_STOP")
        self.assertFalse(any(s["candidate"] == "WORK_COMPLETE" for s in states))

    def test_slow_bilateral_sway_is_not_emergency(self):
        recognizer = CraneRecognizer()
        seen = set()
        for i in range(180):
            t = i / 30
            seen.add(recognizer.update(frame("emergency", t / 6), t)["candidate"])
        self.assertNotIn("EMERGENCY_STOP", seen)

    def test_mirror_and_camera_roll_preserve_anatomical_direction(self):
        for mirror in (False, True):
            self.assert_candidate("move", "MOVE_RIGHT", mirror=mirror)
        recognizer = CraneRecognizer()
        for i in range(109):
            t = i / 30
            pose = frame("move", t)
            for p in pose:
                x, y = (p.x - .5) * .9, (p.y - .5) * .9
                p.x = .51 + x * math.cos(.1) - y * math.sin(.1)
                p.y = .49 + x * math.sin(.1) + y * math.cos(.1)
            result = recognizer.update(pose, t)
        self.assertEqual(result["candidate"], "MOVE_RIGHT")

    def test_dropouts_multiple_people_and_stale_frames_clear_complete_history(self):
        cases = ((None, 3.7, 1), (frame("move"), 3.7, 2), (frame("move"), 4.5, 1),
                 (frame("move"), 3.5, 1), (frame("move"), float("nan"), 1),
                 (frame("move"), 3.7, True))
        for pose, timestamp, people in cases:
            recognizer = CraneRecognizer()
            run(recognizer, "move")
            state = recognizer.update(pose, timestamp, people=people)
            self.assertTrue(state["dropped"], state)
            self.assertEqual(state["evidence"]["samples"], 0)
            self.assertFalse(state["stable_candidate"])
            self.assertIsNone(state["candidate"])

    def test_required_visibility_finite_geometry_and_clipping_fail_closed(self):
        for index, attribute, value in ((16, "visibility", .2), (15, "presence", .2),
                (0, "x", float("inf")), (12, "z", float("nan")), (14, "x", 1.1)):
            pose = frame("stop")
            setattr(pose[index], attribute, value)
            state = CraneRecognizer().update(pose, 0)
            self.assertTrue(state["dropped"])
            self.assertFalse(state["neutral"])

    def test_people_switch_or_geometry_jump_does_not_combine_histories(self):
        recognizer = CraneRecognizer()
        run(recognizer, "move", seconds=1)
        pose = frame("move", 1.1)
        for p in pose:
            p.x += .12
        result = recognizer.update(pose, 1.1)
        self.assertTrue(result["dropped"])

    def test_deterministic_random_motion_does_not_create_dynamic_signs(self):
        rng = random.Random(42)
        recognizer = CraneRecognizer()
        found = set()
        for i in range(300):
            pose = frame("neutral")
            for index in (13, 14, 15, 16):
                pose[index].x += rng.uniform(-.12, .12)
                pose[index].y += rng.uniform(-.12, .12)
            found.add(recognizer.update(pose, i / 30)["candidate"])
        self.assertFalse(found & INTENTS, found)

    def test_one_held_candidate_event_then_neutral_allows_display_repeat_event(self):
        recognizer = CraneRecognizer()
        run(recognizer, "neutral", seconds=.8)
        first = run(recognizer, "stop", start=.9, seconds=2)
        self.assertEqual(sum(s["candidate_event"] for s in first), 1)
        self.assertFalse(any(s["repeated_candidate"] for s in first))
        run(recognizer, "neutral", start=3., seconds=1)
        repeated = run(recognizer, "stop", start=4.1, seconds=1.4)
        self.assertEqual(sum(s["candidate_event"] for s in repeated), 1)
        self.assertTrue(any(s["repeated_candidate"] for s in repeated))

    def test_supplied_hands_do_not_fabricate_palm_verification(self):
        recognizer = CraneRecognizer()
        for i in range(30):
            result = recognizer.update(frame("stop"), i / 30, hand_landmarks={"right": []})
        self.assertEqual(result["candidate"], "STOP")
        self.assertTrue(result["requires_hand_landmarks"])
        self.assertFalse(result["evidence"]["palm_orientation_verified"])
        self.assertTrue(result["evidence"]["hand_landmarks_supplied_but_not_interpreted"])
        self.assertFalse(result["execution_allowed"])

    def test_dictionary_landmarks_and_inputs_are_not_mutated(self):
        pose = [vars(p).copy() for p in frame("complete")]
        original = copy.deepcopy(pose)
        recognizer = CraneRecognizer()
        for i in range(30):
            result = recognizer.update(pose, i / 30)
        self.assertEqual(result["candidate"], "WORK_COMPLETE")
        self.assertEqual(pose, original)

    def test_input_validation_for_calibration_and_timestamps(self):
        for kwargs in ({"max_gap_seconds": 0}, {"window_seconds": float("nan")},
                       {"max_gap_seconds": True}, {"window_seconds": 99}):
            with self.assertRaises(ValueError):
                CraneRecognizer(**kwargs)
        for timestamp in (None, True, float("inf"), "invalid"):
            self.assertTrue(CraneRecognizer().update(frame(), timestamp)["dropped"])


if __name__ == "__main__":
    unittest.main()
