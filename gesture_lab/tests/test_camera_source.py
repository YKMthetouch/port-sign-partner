"""Camera worker lifecycle tests with fake capture/model; no camera is opened."""
import contextlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from camera_source import CameraSource


class Capture:
    def __init__(self):
        self.failure = None
        self.block = None
        self.entered = threading.Event()
        self.released = threading.Event()
        self.release_thread = None
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8)
        self.frame[:, :32] = 240

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def read(self):
        self.entered.set()
        if self.block is not None:
            self.block.wait(2)
        if isinstance(self.failure, BaseException):
            raise self.failure
        if self.failure == "read_false":
            return False, None
        return True, self.frame

    def release(self):
        self.release_thread = threading.get_ident()
        self.released.set()


class Model:
    def __init__(self):
        self.result = SimpleNamespace(pose_landmarks=[])
        self.error = None
        self.timestamps = []
        self.closed = False
        self.images = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def detect_for_video(self, image, timestamp):
        if self.error:
            raise self.error
        self.timestamps.append(timestamp)
        self.images.append(image.copy())
        return self.result


def wait_for(test, predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        if time.monotonic() >= deadline:
            test.fail("camera fixture did not reach expected state")
        time.sleep(.005)


class CameraSourceTests(unittest.TestCase):
    def make_source(self, capture=None, model=None, clock=time.monotonic, reference_labels_path=None):
        capture, model = capture or Capture(), model or Model()
        # Real image encode/draw, fake hardware and fake inference only.
        cv = SimpleNamespace(**{name: getattr(cv2, name) for name in (
            "CAP_DSHOW", "CAP_PROP_FRAME_WIDTH", "CAP_PROP_FRAME_HEIGHT", "LINE_AA",
            "IMWRITE_JPEG_QUALITY", "line", "circle", "flip", "imencode")})
        cv.VideoCapture = lambda *args: capture
        source = CameraSource(cv_module=cv, make_landmarker=lambda *args, **kwargs: model,
                              prepare_image=lambda frame: (frame, frame), clock=clock,
                              reference_labels_path=reference_labels_path)
        self.addCleanup(source.stop)
        return source, capture, model

    def test_start_is_nonblocking_preview_mirrors_without_swapping_label(self):
        source, capture, model = self.make_source()
        with patch("app.classify_result", return_value=("CALL", .95)):
            began = time.monotonic()
            source.start(mirror=True)
            self.assertLess(time.monotonic() - began, .2)
            wait_for(self, lambda: source.snapshot()["sequence"] >= 2)
            state = source.snapshot()
            preview = cv2.imdecode(np.frombuffer(source.frame(), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(state["label"], "CALL")
            self.assertGreater(float(preview[:, 40:].mean()), float(preview[:, :20].mean()) + 100)
            self.assertIsNotNone(state["at"])
            source.stop()
        self.assertTrue(capture.released.is_set())
        self.assertTrue(model.closed)
        self.assertNotEqual(capture.release_thread, threading.get_ident())
        self.assertFalse(source.snapshot()["thread_alive"])
        self.assertIsNone(source.frame())
        self.assertEqual(source.snapshot()["label"], "UNKNOWN")

    def test_inference_timestamps_strict_even_when_clock_resolution_is_coarse(self):
        source, _, model = self.make_source(clock=lambda: 123.0)
        source.start()
        wait_for(self, lambda: len(model.timestamps) >= 3)
        source.stop()
        self.assertEqual(model.timestamps, sorted(set(model.timestamps)))
        self.assertGreaterEqual(model.timestamps[0], 0)

    def test_recording_profile_mirror_only_changes_preview_not_inference_or_landmarks(self):
        class RecordingRecognizer:
            def __init__(self, **options):
                self.options = options
                self.seen = []

            def update(self, landmarks, at, *, people, image_aspect, image_plane):
                self.seen.append(landmarks)
                self.image_aspect = image_aspect
                self.image_plane = image_plane
                return {'candidate': 'MOVE_LEFT', 'reference_id': '2611280003_1',
                        'execution_allowed': False, 'at': at}

        for mirror in (False, True):
            source, capture, model = self.make_source()
            pose = [SimpleNamespace(x=.3, y=.6, z=.1, visibility=.95) for _ in range(33)]
            model.result.pose_landmarks = [pose]
            made = []
            def create(**options):
                instance = RecordingRecognizer(**options); made.append(instance); return instance
            with patch('crane_vision.CraneRecognizer', side_effect=create), patch('app.classify_result', return_value=('UNKNOWN', .95)):
                source.start(mirror=mirror, recognition_scheme='crane', crane_profile='provided_recordings_v1')
                wait_for(self, lambda: source.snapshot()['sequence'] >= 2)
                snapshot = source.snapshot()
                preview = cv2.imdecode(np.frombuffer(source.frame(), dtype=np.uint8), cv2.IMREAD_COLOR)
                source.stop()
            self.assertEqual(snapshot['recognition_profile'], 'provided_recordings_v1')
            self.assertEqual(snapshot['reference_labels']['2611280003_1'], 'MOVE_LEFT')
            self.assertEqual(snapshot['crane_result']['reference_id'], '2611280003_1')
            self.assertTrue(all(p is pose for p in made[0].seen))
            self.assertEqual(made[0].image_aspect, 48/64)
            self.assertTrue(made[0].image_plane)
            self.assertEqual(snapshot['crane_result']['image_aspect_height_over_width'], 48/64)
            for image in model.images:
                np.testing.assert_array_equal(image, capture.frame)
            left, right = float(preview[:, :20].mean()), float(preview[:, 40:].mean())
            self.assertGreater(right-left if mirror else left-right, 100)

    def test_explicit_label_file_is_shared_with_camera_and_invalid_file_does_not_fallback(self):
        from crane_vision import REFERENCE_INTENTS
        settings={'version':1,'profile':'provided_recordings_v1','labels_confirmed':False,
                  'labels':dict(REFERENCE_INTENTS)}
        settings['labels']['2611280003_1']='MOVE_RIGHT'
        settings['labels']['2611280004_2']='MOVE_LEFT'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'labels.json'
            path.write_text(json.dumps(settings),encoding='utf8')
            source,_,_=self.make_source(reference_labels_path=path)
            source.start(recognition_scheme='crane')
            wait_for(self,lambda:source.snapshot()['sequence']>=2)
            snapshot=source.snapshot();source.stop()
            self.assertEqual(snapshot['reference_labels']['2611280003_1'],'MOVE_RIGHT')
            self.assertEqual(snapshot['reference_labels']['2611280004_2'],'MOVE_LEFT')
            path.write_text('{bad json',encoding='utf8')
            invalid,capture,_=self.make_source(reference_labels_path=path)
            invalid.start(recognition_scheme='crane')
            wait_for(self,lambda:invalid.snapshot()['state']=='error')
            self.assertFalse(capture.entered.is_set())
            self.assertEqual(invalid.snapshot()['sequence'],0)

    def test_default_crane_camera_routes_static_pose_after_neutral(self):
        from test_static_crane_vision import pose
        # The fake model runs faster than the Windows coarse monotonic tick;
        # use a high-resolution source clock for this isolated lifecycle test.
        source, _, model = self.make_source(clock=time.perf_counter)
        model.result.pose_landmarks = [pose('neutral')]
        source.start(recognition_scheme='crane')
        wait_for(self,lambda:(source.snapshot().get('crane_result') or {}).get('armed') is True)
        self.assertEqual(source.snapshot()['recognition_profile'],'camera_static_poses_v1')
        model.result.pose_landmarks = [pose('right')]
        wait_for(self,lambda:(source.snapshot().get('crane_result') or {}).get('event_valid') is True)
        result=source.snapshot()['crane_result']
        self.assertEqual(result['candidate'],'MOVE_RIGHT')
        self.assertEqual(result['reference_id'],'2611280004_2')
        self.assertEqual(result['recognition_profile'],'camera_static_poses_v1')
        self.assertFalse(result['execution_allowed'])
        source.stop()
    def test_read_or_inference_failure_clears_frame_and_releases_resources(self):
        for failure in ("read_false", "inference"):
            with self.subTest(failure=failure):
                source, capture, model = self.make_source()
                source.start()
                wait_for(self, lambda: source.snapshot()["sequence"] > 0)
                if failure == "read_false":
                    capture.failure = failure
                else:
                    model.error = RuntimeError("fixture inference failure")
                wait_for(self, lambda: source.snapshot()["state"] == "error" and not source.snapshot()["thread_alive"])
                state = source.snapshot()
                self.assertIsNone(source.frame())
                self.assertIsNone(state["at"])
                self.assertEqual((state["label"], state["confidence"]), ("UNKNOWN", 0.0))
                self.assertTrue(capture.released.is_set())
                self.assertTrue(model.closed)
                self.assertTrue(state["error_detail"])

    def test_blocked_read_stop_is_bounded_and_cannot_start_second_worker(self):
        capture = Capture()
        capture.block = threading.Event()
        source, _, model = self.make_source(capture=capture)
        source.start()
        self.assertTrue(capture.entered.wait(1))
        began = time.monotonic()
        state = source.stop(timeout=.02)
        self.assertLess(time.monotonic() - began, .2)
        self.assertEqual(state["state"], "error")
        self.assertTrue(state["thread_alive"])
        self.assertFalse(state["running"])
        self.assertFalse(capture.released.is_set())
        with self.assertRaises(RuntimeError):
            source.start()
        capture.block.set()
        wait_for(self, lambda: not source.snapshot()["thread_alive"])
        self.assertTrue(capture.released.is_set())
        self.assertTrue(model.closed)
        self.assertIsNone(source.frame())

    def test_invalid_configuration_does_not_start_worker(self):
        source = CameraSource()
        for args in ({"index": True}, {"index": -1}, {"index": 10},
                     {"variant": "large"}, {"mirror": "yes"}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                source.start(**args)
        self.assertFalse(source.snapshot()["thread_alive"])
        with self.assertRaises(ValueError):
            source.stop(timeout=float("nan"))

    def test_model_startup_failure_releases_capture_without_publishing(self):
        source, capture, _ = self.make_source()
        def unavailable(*args, **kwargs):
            raise RuntimeError("fixture model startup")
        source._make_landmarker = unavailable
        source.start()
        wait_for(self, lambda: source.snapshot()["state"] == "error" and not source.snapshot()["thread_alive"])
        self.assertTrue(capture.released.is_set())
        self.assertEqual(source.snapshot()["sequence"], 0)
        self.assertIsNone(source.frame())


if __name__ == "__main__":
    unittest.main()
