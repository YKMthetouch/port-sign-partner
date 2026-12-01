"""Injected sensor/model tests: no camera, socket, SDK, microphone or playback."""
from copy import deepcopy
import threading
import time
import unittest

from surroundings_monitor import (MonitorConfig, SurroundingsMonitor, evaluate_warning,
                                  normalize_people, summarize_lidar)


PERSON = {"label": "person", "score": .9, "box": {"x": 5, "y": 4, "width": 20, "height": 35}}


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class Source:
    def __init__(self, clock):
        self.clock = clock
        self.running = False
        self.starts = self.stops = 0
        self.captured_at = self.received_at = clock()
        self.points = [[3., 0, 0], [3.1, .1, 0]]
        self.camera_state = self.lidar_state = "mock"
        self.jpeg = b"synthetic JPEG seam"

    def refresh(self):
        self.captured_at = self.received_at = self.clock()

    def start(self):
        self.running = True
        self.starts += 1

    def stop(self):
        self.running = False
        self.stops += 1

    def snapshot(self):
        return {"source": "mock_fixture", "running": self.running, "state": "mock",
            "camera": {"state": self.camera_state, "captured_at": self.captured_at,
                       "age_seconds": self.clock()-self.captured_at,
                       "stale": self.camera_state != "mock", "width": 100, "height": 80},
            "lidar": {"state": self.lidar_state, "received_at": self.received_at,
                      "age_seconds": self.clock()-self.received_at, "stale": self.lidar_state != "mock",
                      "points": deepcopy(self.points), "frame_id": "uncalibrated_fixture",
                      "units": "m", "frame_transform_applied": False}}

    def frame(self):
        return self.jpeg if self.running else None


class Detector:
    def __init__(self, people=()):
        self.people = list(people)
        self.calls = 0
        self.closed = False
        self.entered = threading.Event()
        self.block = None
        self.error = None

    def detect(self, jpeg):
        self.calls += 1
        self.entered.set()
        if self.block:
            self.block.wait(2)
        if self.error:
            raise self.error
        return {"people": deepcopy(self.people), "width": 100, "height": 80,
                "annotated_jpeg": b"annotated fixture"}

    def close(self):
        self.closed = True


def until(predicate, timeout=1.5):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError("Worker condition did not complete")


class AdvisoryTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.config = Clock(), MonitorConfig()
        self.source = Source(self.clock)

    def lidar(self):
        return summarize_lidar(self.source.snapshot()["lidar"], now=self.clock(), config=self.config)

    def camera(self, count=0):
        return {"people_count": count, "stale": False, "detector_state": "ready"}

    def test_lidar_filters_self_radius_and_sensor_z_without_claiming_ground_calibration(self):
        self.source.points = [[.1, 0, 0], [1, 0, -1], [0, 0, 2], [3, 0, 0], [float("nan"), 0, 0]]
        result = self.lidar()
        self.assertEqual(result["closest_distance_m"], 3)
        self.assertEqual(result["eligible_point_count"], 1)
        self.assertEqual(result["invalid_point_count"], 1)
        self.assertFalse(result["ground_plane_calibrated"])
        self.assertFalse(result["self_filter_calibrated"])
        self.assertFalse(result["frame_transform_applied"])

    def test_person_and_nearby_returns_are_not_claimed_to_be_the_same_target(self):
        self.source.points = [[1, 0, 0], [1.1, .1, 0], [1.1, -.1, 0]]
        result = evaluate_warning(self.camera(2), self.lidar(), config=self.config)
        self.assertEqual(result["level"], "warning")
        self.assertTrue(result["person_in_view"])
        self.assertTrue(result["nearby_obstacle"])
        self.assertIsNone(result["person_distance_m"])
        self.assertFalse(result["camera_lidar_association_verified"])
        self.assertFalse(result["coverage_verified"])
        self.assertFalse(result["safety_function"])

    def test_one_nearby_point_is_notice_instead_of_false_clear(self):
        self.source.points = [[1, 0, 0], [4, 0, 0]]
        result = evaluate_warning(self.camera(), self.lidar(), config=self.config)
        self.assertEqual(result["level"], "notice")
        self.assertFalse(result["nearby_obstacle"])

    def test_clear_means_only_no_matching_detections_in_fresh_available_samples(self):
        result = evaluate_warning(self.camera(), self.lidar(), config=self.config)
        self.assertEqual(result["level"], "clear")
        self.assertIn("安全確認を意味しません", result["message"])
        self.assertEqual(evaluate_warning(self.camera(1), self.lidar(), config=self.config)["level"], "notice")

    def test_stale_future_unavailable_and_wrong_units_never_produce_clear(self):
        for patch in ({"received_at": 90}, {"received_at": 110}, {"state": "unavailable"},
                      {"units": "mm"}, {"stale": True}, {"age_seconds": None}):
            data = self.source.snapshot()["lidar"]
            data.update(patch)
            lidar = summarize_lidar(data, now=100, config=self.config)
            self.assertEqual(evaluate_warning(self.camera(), lidar, config=self.config)["level"], "unknown")

    def test_empty_filtered_or_oversized_cloud_is_unknown(self):
        for points in ([], [[.01, 0, 0]], [[1, 0, -2]], [[3, 0, 0]] * 513):
            self.source.points = points
            self.assertEqual(evaluate_warning(self.camera(), self.lidar(), config=self.config)["level"], "unknown")

    def test_missing_camera_keeps_positive_lidar_warning_without_human_claim(self):
        self.source.points = [[1, 0, 0]] * 3
        camera = {"people_count": None, "stale": True, "detector_state": "error"}
        result = evaluate_warning(camera, self.lidar(), config=self.config)
        self.assertEqual(result["level"], "warning")
        self.assertTrue(result["nearby_obstacle"])
        self.assertFalse(result["observations_complete"])
        self.assertFalse(result["coverage_complete"])
        self.assertEqual(result["unavailable_observations"], ["camera"])
        self.assertIsNone(result["person_in_view"])

    def test_positive_camera_warns_despite_missing_lidar_but_negative_never_clears(self):
        self.source.lidar_state = "unavailable"
        result = evaluate_warning(self.camera(1), self.lidar(), config=self.config)
        self.assertEqual(result["level"], "notice")
        self.assertTrue(result["person_in_view"])
        self.assertIsNone(result["nearby_obstacle"])
        self.assertIsNone(result["person_distance_m"])
        self.assertFalse(result["observations_complete"])
        self.assertFalse(result["coverage_complete"])
        self.assertEqual(result["unavailable_observations"], ["lidar"])
        self.assertEqual(evaluate_warning(self.camera(0), self.lidar(), config=self.config)["level"], "unknown")

    def test_detector_scores_labels_and_boxes_are_validated(self):
        low, wrong, bad = deepcopy(PERSON), deepcopy(PERSON), deepcopy(PERSON)
        low["score"], wrong["label"], bad["box"]["width"] = .49, "dog", float("inf")
        clipped = deepcopy(PERSON)
        clipped["box"] = {"x": -5, "y": 10, "width": 20, "height": 100}
        people = normalize_people([PERSON, low, wrong, bad, clipped], 100, 80)
        self.assertEqual(len(people), 2)
        self.assertEqual(people[1]["box"], {"x": 0, "y": 10, "width": 15, "height": 70})

    def test_invalid_configuration_is_rejected(self):
        for kwargs in ({"nearby_radius_m": float("nan")}, {"alarm_cooldown_seconds": 9},
                       {"person_score_threshold": True}, {"exclude_radius_m": 3},
                       {"minimum_nearby_points": 1.2}):
            with self.assertRaises(ValueError):
                MonitorConfig(**kwargs)


class MonitorThreadTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.source = Source(self.clock)
        self.detector = Detector([PERSON])
        self.monitor = SurroundingsMonitor(self.source, lambda: self.detector, clock=self.clock)

    def tearDown(self):
        if self.detector.block:
            self.detector.block.set()
        self.monitor.stop()
        self.assertFalse(self.monitor.snapshot()["thread_alive"])

    def ready(self):
        self.monitor.start()
        until(lambda: self.monitor.snapshot()["camera"]["people_count"] == len(self.detector.people))

    def test_start_is_async_and_snapshot_does_not_wait_for_inference(self):
        self.detector.block = threading.Event()
        began = time.perf_counter()
        self.monitor.start()
        self.assertLess(time.perf_counter()-began, .1)
        self.assertTrue(self.detector.entered.wait(1))
        began = time.perf_counter()
        result = self.monitor.snapshot()
        self.assertLess(time.perf_counter()-began, .1)
        self.assertEqual(result["warning"]["level"], "unknown")

    def test_person_boxes_frame_and_readonly_scope_are_exposed(self):
        self.ready()
        state = self.monitor.snapshot()
        self.assertEqual(state["mode"], "mock")
        self.assertEqual(state["camera"]["people_count"], 1)
        self.assertFalse(state["camera"]["frame_stale"])
        self.assertFalse(state["camera"]["inference_stale"])
        self.assertEqual(state["warning"]["level"], "notice")
        self.assertEqual(self.monitor.frame(), b"annotated fixture")
        self.assertFalse(state["motion_commands_sent"])
        self.assertFalse(state["audio_played"])
        self.assertTrue(state["read_only"])

    def test_same_source_frame_is_not_repeatedly_inferred(self):
        self.ready()
        time.sleep(.12)
        self.assertEqual(self.detector.calls, 1)
        self.clock.now += .3
        self.source.refresh()
        until(lambda: self.detector.calls == 2)

    def test_snapshot_ages_out_without_waiting_for_worker(self):
        self.ready()
        self.clock.now += 2.1
        state = self.monitor.snapshot()
        self.assertTrue(state["camera"]["stale"])
        self.assertTrue(state["camera"]["frame_stale"])
        self.assertTrue(state["camera"]["inference_stale"])
        self.assertIsNone(state["camera"]["people_count"])
        self.assertEqual(state["warning"]["level"], "unknown")
        self.assertIsNone(self.monitor.frame())

    def test_late_inference_result_cannot_refresh_old_capture_timestamp(self):
        self.detector.block = threading.Event()
        self.monitor.start()
        self.assertTrue(self.detector.entered.wait(1))
        self.clock.now += 2.1
        self.detector.block.set()
        until(lambda: self.monitor.snapshot()["camera"]["detector_state"] == "ready")
        self.assertEqual(self.monitor.snapshot()["warning"]["level"], "unknown")
        self.assertIsNone(self.monitor.snapshot()["camera"]["people_count"])

    def test_alarm_is_sequence_based_and_rate_limited_to_ten_seconds(self):
        self.ready()
        until(lambda: self.monitor.snapshot()["warning"]["alarm_sequence"] == 1)
        self.clock.now += 1
        self.source.refresh()
        until(lambda: self.detector.calls >= 2)
        self.assertEqual(self.monitor.snapshot()["warning"]["alarm_sequence"], 1)
        self.clock.now += 9
        self.source.refresh()
        until(lambda: self.monitor.snapshot()["warning"]["alarm_sequence"] == 2)
        self.assertFalse(self.monitor.snapshot()["audio_played"])

    def test_positive_camera_with_missing_lidar_can_request_cooldown_limited_attention(self):
        self.source.lidar_state = "unavailable"
        self.ready()
        until(lambda: self.monitor.snapshot()["warning"]["alarm_sequence"] == 1)
        state = self.monitor.snapshot()
        self.assertEqual(state["warning"]["level"], "notice")
        self.assertFalse(state["warning"]["observations_complete"])
        self.assertTrue(state["warning"]["alarm_requested"])
        self.assertFalse(state["audio_played"])

    def test_model_initialization_failure_keeps_raw_preview_and_unknown(self):
        def broken():
            raise RuntimeError("fixture model missing")
        self.monitor = SurroundingsMonitor(self.source, broken, clock=self.clock)
        self.monitor.start()
        until(lambda: self.monitor.snapshot()["state"] == "running_degraded")
        until(lambda: self.monitor.frame() is not None)
        state = self.monitor.snapshot()
        self.assertEqual(state["camera"]["detector_state"], "error")
        self.assertTrue(state["camera"]["stale"])
        self.assertTrue(state["camera"]["inference_stale"])
        self.assertFalse(state["camera"]["frame_stale"])
        self.assertEqual(state["camera"]["frame_age_seconds"], 0.)
        self.assertIsNone(state["camera"]["people_count"])
        self.assertEqual(state["warning"]["level"], "unknown")
        self.assertEqual(self.monitor.frame(), self.source.jpeg)

    def test_fresh_rgb_with_expired_person_result_keeps_preview_but_not_person_claim(self):
        self.ready()
        self.detector.block = threading.Event(); self.detector.entered.clear()
        self.clock.now += .3; self.source.refresh()
        self.assertTrue(self.detector.entered.wait(1))
        # Previous analysis is 2.2s old, while the new raw image is 1.9s old.
        self.clock.now += 1.9
        state = self.monitor.snapshot()
        self.assertFalse(state["camera"]["frame_stale"])
        self.assertAlmostEqual(state["camera"]["frame_age_seconds"], 1.9)
        self.assertTrue(state["camera"]["inference_stale"])
        self.assertTrue(state["camera"]["stale"])
        self.assertIsNone(state["camera"]["people_count"])
        self.assertEqual(state["warning"]["level"], "unknown")
        self.assertEqual(self.monitor.frame(), self.source.jpeg)
        self.clock.now += .2
        self.assertTrue(self.monitor.snapshot()["camera"]["frame_stale"])
        self.assertIsNone(self.monitor.frame())

    def test_detector_failure_after_success_does_not_retain_old_person_or_hide_raw_rgb(self):
        self.ready()
        self.detector.error = ValueError("synthetic inference failure")
        self.clock.now += .3; self.source.refresh()
        until(lambda: self.monitor.snapshot()["camera"]["detector_state"] == "error")
        state = self.monitor.snapshot()
        self.assertFalse(state["camera"]["frame_stale"])
        self.assertTrue(state["camera"]["inference_stale"])
        self.assertIsNone(state["camera"]["people_count"])
        self.assertEqual(state["camera"]["people"], [])
        self.assertEqual(state["warning"]["level"], "unknown")
        self.assertEqual(self.monitor.frame(), self.source.jpeg)

    def test_bad_detector_output_is_unknown_and_never_fake_zero_people(self):
        self.detector.error = ValueError("invalid JPEG")
        self.monitor.start()
        until(lambda: self.monitor.snapshot()["camera"]["detector_state"] == "error")
        self.assertIsNone(self.monitor.snapshot()["camera"]["people_count"])
        self.assertEqual(self.monitor.snapshot()["warning"]["level"], "unknown")

    def test_stop_releases_source_detector_and_clears_samples(self):
        self.ready()
        state = self.monitor.stop()
        self.assertFalse(state["running"])
        self.assertFalse(state["thread_alive"])
        self.assertTrue(self.detector.closed)
        self.assertEqual(self.source.stops, 1)
        self.assertIsNone(self.monitor.frame())
        self.assertEqual(state["warning"]["level"], "unknown")

    def test_stop_timeout_reports_owned_worker_instead_of_claiming_cleanup(self):
        self.detector.block = threading.Event()
        self.monitor.start()
        self.assertTrue(self.detector.entered.wait(1))
        state = self.monitor.stop(timeout=.01)
        self.assertFalse(state["running"])
        self.assertTrue(state["thread_alive"])
        self.assertEqual(state["state"], "error")
        self.assertIn("ownership", state["error"])
        self.detector.block.set()
        until(lambda: not self.monitor.snapshot()["thread_alive"])

    def test_source_stops_without_clear_or_fresh_frame(self):
        self.ready()
        self.source.running = False
        until(lambda: self.monitor.snapshot()["camera"]["stale"])
        self.assertIsNone(self.monitor.frame())
        self.assertEqual(self.monitor.snapshot()["warning"]["level"], "unknown")

    def test_returned_state_cannot_mutate_internal_samples(self):
        self.ready()
        result = self.monitor.snapshot()
        result["camera"]["people"].clear()
        result["lidar"]["points"].clear()
        self.assertEqual(self.monitor.snapshot()["camera"]["people_count"], 1)
        self.assertTrue(self.monitor.snapshot()["lidar"]["points"])


if __name__ == "__main__":
    unittest.main()
