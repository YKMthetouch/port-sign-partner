"""Threaded, local-only camera observation source for the browser dashboard.

The worker owns capture/model creation, use and release. No images are saved,
and this module has no robot or network transport. Mirroring changes the JPEG
preview only. Pose anatomy is unchanged; crane meaning follows the shared labels.
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import threading
import time
from copy import deepcopy

from vision import UPPER_BODY_CONNECTIONS


class CameraSource:
    def __init__(self, *, cv_module=None, make_landmarker=None, prepare_image=None,
                 clock=time.monotonic, reference_labels_path=None):
        # Dependency injection is for offline fixtures. Production imports the
        # existing CPU runtime lazily inside the camera worker.
        self._cv_module = cv_module
        self._make_landmarker = make_landmarker
        self._prepare_image = prepare_image
        self._clock = clock
        self._reference_labels_path = Path(reference_labels_path).resolve() if reference_labels_path is not None else Path(__file__).resolve().parent / 'config/crane_reference_labels.json'
        self._lock = threading.RLock()
        self._thread = None
        self._stop_event = threading.Event()
        self._jpeg = None
        self._status = {"running": False, "state": "idle", "error": None,
                        "error_detail": None, "label": "UNKNOWN", "confidence": 0.0,
                        "at": None, "sequence": 0, "people": 0, "inference_ms": None}

    def _clear_sample(self):
        self._jpeg = None
        self._status.update(label="UNKNOWN", confidence=0.0, at=None,
                            people=0, inference_ms=None, crane_result=None)

    def start(self, index=0, variant="lite", mirror=True, recognition_scheme="demo",
              crane_profile="camera_static_poses_v1"):
        if type(index) is not int or not 0 <= index <= 9:
            raise ValueError("Camera index must be an integer from 0 to 9")
        if variant not in ("lite", "full"):
            raise ValueError("Camera model must be lite or full")
        if type(mirror) is not bool:
            raise ValueError("mirror must be a bool")
        if recognition_scheme not in ("demo", "crane"):
            raise ValueError("unsupported recognition scheme")
        if crane_profile not in ('camera_static_poses_v1','provided_recordings_v1'):
            raise ValueError('unsupported crane recognition profile')
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Previous camera worker has not stopped")
            self._clear_sample()
            self._status.update(running=True, state="starting", error=None,
                                error_detail=None, index=index, variant=variant, mirror=mirror, recognition_scheme=recognition_scheme)
            self._stop_event = threading.Event()
            self._thread = threading.Thread(target=self._run,
                args=(self._stop_event, index, variant, mirror, recognition_scheme, crane_profile),
                name="GestureCamera", daemon=True)
            self._thread.start()
        return self.snapshot()

    def snapshot(self):
        with self._lock:
            result = deepcopy(self._status)
            result["thread_alive"] = self._thread is not None and self._thread.is_alive()
            return result

    def frame(self):
        with self._lock:
            return self._jpeg

    def stop(self, timeout=2.0):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a non-negative finite number")
        with self._lock:
            thread = self._thread
            self._stop_event.set()
            self._clear_sample()
            self._status["running"] = False
            if self._status["state"] != "error":
                self._status["state"] = "stopped"
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._lock:
            if thread is not None and thread.is_alive():
                self._status.update(state="error", running=False,
                    error="カメラの停止処理が完了していません。終了を待ってから再開してください。",
                    error_detail="Camera worker stop timed out; capture ownership remains with that worker")
        return self.snapshot()

    @staticmethod
    def _annotate(cv, frame, result, mirror):
        display = frame.copy()
        height, width = display.shape[:2]
        for pose in result.pose_landmarks:
            for start, end in UPPER_BODY_CONNECTIONS:
                if max(start, end) >= len(pose):
                    continue
                a, b = pose[start], pose[end]
                try:
                    coordinates = (float(a.x), float(a.y), float(b.x), float(b.y))
                    quality = (float(a.visibility or 0), float(b.visibility or 0))
                except (AttributeError, TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in coordinates):
                    continue
                if not all(math.isfinite(v) and .6 <= v <= 1 for v in quality):
                    continue
                first = (int(coordinates[0] * width), int(coordinates[1] * height))
                second = (int(coordinates[2] * width), int(coordinates[3] * height))
                cv.line(display, first, second, (210, 220, 55), 2, cv.LINE_AA)
                cv.circle(display, first, 4, (245, 245, 245), -1)
        return cv.flip(display, 1) if mirror else display

    def _run(self, stopping, index, variant, mirror, recognition_scheme="demo", crane_profile="camera_static_poses_v1"):
        capture = None
        error = None
        try:
            cv = self._cv_module
            if cv is None:
                import cv2 as cv
            make = self._make_landmarker
            prepare = self._prepare_image
            if make is None or prepare is None:
                from runtime import make_landmarker, prepare_image
                make = make or make_landmarker
                prepare = prepare or prepare_image
            from app import classify_result
            crane = None
            if recognition_scheme == "crane":
                from crane_vision import CraneRecognizer, validate_reference_config
                config_path = self._reference_labels_path
                with config_path.open('rb') as stream:
                    raw_config = stream.read(4097)
                if len(raw_config) > 4096:
                    raise ValueError('Crane reference-label configuration is too large')
                options = validate_reference_config(json.loads(raw_config.decode('utf-8-sig')))
                if crane_profile == 'camera_static_poses_v1':
                    from static_crane_vision import StaticCraneRecognizer
                    crane = StaticCraneRecognizer(reference_intents=options['reference_intents'],
                                                   labels_confirmed=options['labels_confirmed'])
                else:
                    crane = CraneRecognizer(**options)
                with self._lock:
                    self._status.update(recognition_profile=crane_profile,
                                        reference_labels_confirmed=options['labels_confirmed'],
                                        reference_labels=dict(options['reference_intents']))
            if stopping.is_set():
                return
            capture = cv.VideoCapture(index, cv.CAP_DSHOW) if os.name == "nt" else cv.VideoCapture(index)
            if not capture.isOpened():
                raise RuntimeError("Camera could not be opened; check device index, permissions and other apps")
            capture.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
            if stopping.is_set():
                return
            with make(variant, video=True) as model:
                began = self._clock()
                previous_timestamp = -1
                while not stopping.is_set():
                    success, raw = capture.read()
                    acquired_at = self._clock()
                    if stopping.is_set():
                        break
                    if not success:
                        raise RuntimeError("Camera frame could not be read")
                    frame, image = prepare(raw)
                    timestamp = max(previous_timestamp + 1, int((acquired_at - began) * 1000))
                    previous_timestamp = timestamp
                    before = time.perf_counter()
                    result = model.detect_for_video(image, timestamp)
                    inference_ms = (time.perf_counter() - before) * 1000
                    label, confidence = classify_result(result)
                    crane_result = None
                    if crane is not None:
                        poses = result.pose_landmarks
                        crane_result = crane.update(poses[0] if len(poses) == 1 else None,
                                                    acquired_at, people=len(poses),
                                                    image_aspect=frame.shape[0]/frame.shape[1], image_plane=True)
                        crane_result['image_aspect_height_over_width'] = frame.shape[0]/frame.shape[1]
                    display = self._annotate(cv, frame, result, mirror)
                    encoded, jpeg = cv.imencode(".jpg", display, [cv.IMWRITE_JPEG_QUALITY, 82])
                    if not encoded:
                        raise RuntimeError("Camera JPEG encoding failed")
                    with self._lock:
                        if stopping.is_set():
                            break
                        self._jpeg = jpeg.tobytes()
                        self._status.update(running=True, state="running", error=None,
                            error_detail=None, label=label, confidence=float(confidence),
                            at=acquired_at, sequence=self._status["sequence"] + 1,
                            crane_result=crane_result,
                            people=len(result.pose_landmarks), inference_ms=round(inference_ms, 2))
                    # Bound duplicate frame production in synthetic fixtures and
                    # keep the preview inexpensive without changing the model.
                    stopping.wait(.01)
        except BaseException as exc:
            if not stopping.is_set():
                error = exc
        finally:
            if capture is not None:
                try:
                    capture.release()
                except BaseException as exc:
                    error = error or exc
            with self._lock:
                self._clear_sample()
                self._status["running"] = False
                if error is not None:
                    self._status.update(state="error",
                        error="カメラの処理を停止しました。接続・利用許可・カメラ番号を確認してください。",
                        error_detail=f"{type(error).__name__}: {error}")
                elif self._status["state"] != "error":
                    self._status["state"] = "stopped"
