"""Asynchronous, read-only person/nearby-return *advisory* from supplied sensors.

This module opens no camera, SDK, DDS, socket, speaker or microphone itself.
The supplied source owns reception. Its start/stop are executed by our worker.
No association is made between a camera person and a LiDAR return. No metric
person distance, occupancy clearance, 360-degree coverage or emergency stop is
inferred. A fresh negative detection means only that this sample did not match.

Default LiDAR filters are provisional raw-sensor-coordinate bounds, not a
calibrated ground plane or self-collision model. Unknown axes/mounting, sampling,
occlusion and model misses remain limitations even while data are fresh.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import threading
import time


@dataclass(frozen=True)
class MonitorConfig:
    person_score_threshold: float = .5
    nearby_radius_m: float = 2.
    exclude_radius_m: float = .35
    maximum_radius_m: float = 8.
    sensor_z_min_m: float = -.30
    sensor_z_max_m: float = 1.6
    minimum_nearby_points: int = 3
    stale_after_seconds: float = 2.
    inference_interval_seconds: float = .2
    alarm_cooldown_seconds: float = 10.

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Monitor thresholds must be finite numbers: " + key)
        if not (.1 <= self.person_score_threshold <= 1
                and 0 <= self.exclude_radius_m < self.nearby_radius_m <= self.maximum_radius_m <= 100
                and -10 <= self.sensor_z_min_m < self.sensor_z_max_m <= 10
                and type(self.minimum_nearby_points) is int and 1 <= self.minimum_nearby_points <= 512
                and .1 <= self.stale_after_seconds <= 10
                and .05 <= self.inference_interval_seconds <= 5
                and self.alarm_cooldown_seconds >= 10):
            raise ValueError("Monitor thresholds are outside supported bounds")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _age(timestamp, now):
    timestamp = _number(timestamp)
    now = _number(now)
    if timestamp is None or now is None or timestamp > now + .05:
        return None
    return max(0., now - timestamp)


def _fresh(data, field, now, config):
    age = _age(data.get(field), now)
    reported = _number(data.get("age_seconds"))
    return (data.get("state") in ("mock", "live") and data.get("stale") is False
            and age is not None and age <= config.stale_after_seconds
            and reported is not None and 0 <= reported <= config.stale_after_seconds)


def summarize_lidar(lidar, *, now, config):
    """Filter a bounded raw cloud. Distances are from the sensor, never people."""
    output = deepcopy(lidar) if isinstance(lidar, dict) else {}
    fresh = _fresh(output, "received_at", now, config)
    output.update(age_seconds=_age(output.get("received_at"), now),
                  stale=not fresh, closest_distance_m=None, nearby_point_count=0,
                  eligible_point_count=0, nearby_obstacle=None,
                  distance_reference="raw_sensor_origin_not_person_or_robot_boundary",
                  frame_transform_applied=False, ground_plane_calibrated=False,
                  self_filter_calibrated=False,
                  filter_note="Provisional radial and raw sensor-z bounds; axes/mounting unverified")
    raw = output.get("points")
    if not fresh or output.get("units") != "m" or not isinstance(raw, list) or len(raw) > 512:
        output.update(stale=True, analysis_state="unknown")
        return output
    eligible = []
    invalid = 0
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            invalid += 1
            continue
        values = [_number(value) for value in point[:3]]
        if any(value is None for value in values):
            invalid += 1
            continue
        x, y, z = values
        distance = math.sqrt(x*x + y*y + z*z)
        if (config.exclude_radius_m < distance <= config.maximum_radius_m
                and config.sensor_z_min_m <= z <= config.sensor_z_max_m):
            eligible.append(distance)
    nearby = sum(distance <= config.nearby_radius_m for distance in eligible)
    output.update(eligible_point_count=len(eligible), invalid_point_count=invalid,
                  nearby_point_count=nearby, sampled_points=len(raw))
    if not eligible:
        output.update(analysis_state="unknown", nearby_obstacle=None,
                      analysis_note="No eligible returns; empty/filtered cloud cannot prove clear space")
    else:
        output.update(analysis_state="candidate", closest_distance_m=min(eligible),
                      nearby_obstacle=nearby >= config.minimum_nearby_points)
    return output


def evaluate_warning(camera, lidar, *, config):
    """Pure advisory fusion. A fresh positive can warn despite missing other data.

    Missing observations never become a clear result. Data completeness and
    unverified spatial coverage remain separate from the positive warning level.
    """
    count = camera.get("people_count")
    camera_known = (camera.get("stale") is False and camera.get("detector_state") == "ready"
                    and type(count) is int and count >= 0)
    lidar_known = lidar.get("stale") is False and lidar.get("analysis_state") == "candidate"
    person = count > 0 if camera_known else None
    nearby = lidar.get("nearby_obstacle") if lidar_known else None
    if not camera_known or not lidar_known:
        if nearby:
            level, message = "warning", "LiDARに近接点群候補があります。カメラは未取得・古い・解析不能のため、人かどうかは未確認です。"
        elif person:
            level, message = "notice", "カメラ内に人物候補があります。LiDARは未受信・古い・解析不能のため、距離は不明です。"
        elif lidar_known and lidar.get("nearby_point_count", 0) > 0:
            level, message = "notice", "LiDARに少数の近接反射点があります。カメラは未確認で、人かどうかは不明です。"
        else:
            level, message = "unknown", "一部の観測が未取得・古い・解析不能です。周囲の状態は判断できません。"
    elif nearby:
        level = "warning"
        message = ("カメラ内に人物候補と、LiDARに近接点群候補があります。同じ対象かは未確認です。"
                   if person else "LiDARに近接点群候補があります。人物かどうかは未確認です。")
    elif lidar.get("nearby_point_count", 0) > 0:
        level, message = "notice", "少数の近接反射点があります。物体の有無や人物との対応は未確認です。"
    elif person:
        level, message = "notice", "カメラ内に人物候補があります。人物までの距離は測定していません。"
    else:
        level, message = "clear", "今回の入力では設定条件に該当する検出はありません。安全確認を意味しません。"
    return {"level": level, "message": message, "person_in_view": person,
            "nearby_obstacle": nearby, "person_distance_m": None,
            "camera_lidar_association_verified": False, "coverage_verified": False,
            "coverage_complete": False,
            "observations_complete": camera_known and lidar_known,
            "unavailable_observations": (["camera"] if not camera_known else []) + (["lidar"] if not lidar_known else []),
            "advisory_only": True, "safety_function": False, "motion_command": None,
            "alarm_cooldown_seconds": config.alarm_cooldown_seconds,
            "audio_played": False}


def normalize_people(people, width, height, threshold=.5):
    """Validate object-detector results before exposing count/boxes in JSON."""
    if type(width) is not int or type(height) is not int or not (1 <= width <= 8192 and 1 <= height <= 8192):
        raise ValueError("Invalid decoded image dimensions")
    if not isinstance(people, list) or len(people) > 100:
        raise ValueError("Invalid person detections")
    valid = []
    for item in people:
        if not isinstance(item, dict) or item.get("label") != "person":
            continue
        score = _number(item.get("score"))
        box = item.get("box")
        if score is None or not threshold <= score <= 1 or not isinstance(box, dict):
            continue
        values = [_number(box.get(key)) for key in ("x", "y", "width", "height")]
        if any(value is None for value in values):
            continue
        x, y, w, h = values
        if w <= 0 or h <= 0:
            continue
        x1, y1 = max(0, min(width, x)), max(0, min(height, y))
        x2, y2 = max(0, min(width, x+w)), max(0, min(height, y+h))
        if x2 <= x1 or y2 <= y1:
            continue
        valid.append({"label": "person", "score": score,
                      "box": {"x": int(x1), "y": int(y1), "width": int(x2-x1), "height": int(y2-y1)}})
    return sorted(valid, key=lambda item: item["score"], reverse=True)[:20]


class MediaPipePersonDetector:
    """CPU-only EfficientDet Lite0. Local model verified against pinned manifest."""
    def __init__(self, *, config=None):
        self.config = config or MonitorConfig()
        import cv2
        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import ObjectDetector, ObjectDetectorOptions, RunningMode
        models = Path(__file__).resolve().parent / "models"
        manifest = json.loads((models / "object_detector_manifest.json").read_text(encoding="utf-8"))
        path = models / "efficientdet_lite0_int8.tflite"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError("Person detector model hash does not match its pinned manifest")
        self._cv, self._mp, self._np = cv2, mp, np
        self._model = ObjectDetector.create_from_options(ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.IMAGE, score_threshold=self.config.person_score_threshold,
            category_allowlist=["person"], max_results=20))
        self.model_sha256 = manifest["sha256"]

    def detect(self, jpeg):
        if not isinstance(jpeg, bytes) or not 1 <= len(jpeg) <= 8_000_000:
            raise ValueError("Input must be bounded JPEG bytes")
        cv, np, mp = self._cv, self._np, self._mp
        image = cv.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv.IMREAD_COLOR)
        if image is None or image.ndim != 3:
            raise ValueError("JPEG could not be decoded")
        height, width = image.shape[:2]
        if width * height > 16_777_216:
            raise ValueError("JPEG dimensions exceed inference limit")
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        result = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        candidates = []
        for detection in result.detections:
            for category in detection.categories:
                if category.category_name == "person":
                    box = detection.bounding_box
                    candidates.append({"label": "person", "score": category.score,
                        "box": {"x": box.origin_x, "y": box.origin_y, "width": box.width, "height": box.height}})
                    break
        people = normalize_people(candidates, width, height, self.config.person_score_threshold)
        for person in people:
            box = person["box"]
            a, b = (box["x"], box["y"]), (box["x"]+box["width"], box["y"]+box["height"])
            cv.rectangle(image, a, b, (0, 210, 255), 2)
            cv.putText(image, "person %.2f" % person["score"], (a[0], max(16, a[1]-5)),
                       cv.FONT_HERSHEY_SIMPLEX, .5, (0, 210, 255), 1, cv.LINE_AA)
        cv.putText(image, "PERSON CANDIDATES: %d | DISTANCE UNKNOWN" % len(people),
                   (10, max(20, height-15)), cv.FONT_HERSHEY_SIMPLEX, .45, (0, 210, 255), 1, cv.LINE_AA)
        ok, output = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError("Annotated JPEG encoding failed")
        return {"people": people, "width": width, "height": height,
                "annotated_jpeg": output.tobytes(), "model_sha256": self.model_sha256}

    def close(self):
        self._model.close()


class SurroundingsMonitor:
    """Nonblocking facade. Detection and source ownership live only in one worker.

    Factory test seam: zero-argument factory returns object with detect(bytes)
    and close(). detect returns people, width, height and optional annotated_jpeg.
    ``warning.alarm_sequence`` increases at most once per ten seconds. Consumers
    must deduplicate that sequence; this module never plays any sound.
    """
    def __init__(self, source, detector_factory=None, *, config=None, clock=time.monotonic):
        self.source = source
        self.config = config or MonitorConfig()
        self._factory = detector_factory or (lambda: MediaPipePersonDetector(config=self.config))
        self._clock = clock
        self._lock = threading.RLock()
        self._thread = None
        self._stop = threading.Event()
        self._source_state = {}
        self._sample = None
        self._jpeg = None
        self._jpeg_at = None
        self._running = False
        self._state = "idle"
        self._error = None
        self._detector_state = "idle"
        self._detector_error = None
        self._alarm_sequence = 0
        self._last_alarm_at = None

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Previous surroundings worker has not stopped")
            self._stop = threading.Event()
            self._source_state, self._sample, self._jpeg, self._jpeg_at = {}, None, None, None
            self._running, self._state, self._error = True, "starting", None
            self._detector_state, self._detector_error = "starting", None
            self._last_alarm_at = None
            self._thread = threading.Thread(target=self._run, name="G1Surroundings", daemon=True)
            self._thread.start()
        return self.snapshot()

    def _snapshot_locked(self, now):
        source = deepcopy(self._source_state)
        camera = source.get("camera", {})
        source_fresh = _fresh(camera, "captured_at", now, self.config)
        sample_age = _age(self._sample.get("captured_at"), now) if self._sample else None
        analyzed = self._sample is not None and sample_age is not None and sample_age <= self.config.stale_after_seconds
        source_running = source.get("running") is True
        fresh = self._running and source_running and source_fresh and analyzed and self._detector_state == "ready"
        frame_age = _age(self._jpeg_at, now)
        frame_fresh = (self._running and source_running and source_fresh and self._jpeg is not None
                       and frame_age is not None and frame_age <= self.config.stale_after_seconds)
        # Keep stale's existing advisory meaning: no fresh person analysis.
        # A detector failure must not hide independently fresh received RGB.
        camera.update(stale=not fresh, age_seconds=_age(camera.get("captured_at"), now),
                      frame_stale=not frame_fresh, frame_age_seconds=frame_age,
                      inference_stale=not fresh,
                      detector_state=self._detector_state, detector_error=self._detector_error,
                      inference_frame_age_seconds=sample_age,
                      people_count=len(self._sample["people"]) if fresh else None,
                      people=deepcopy(self._sample["people"]) if fresh else [],
                      detector_max_results=20,
                      count_may_be_truncated=bool(fresh and len(self._sample["people"]) == 20),
                      person_distance_m=None, inference_ms=self._sample.get("inference_ms") if analyzed else None,
                      detector="EfficientDet-Lite0 int8 CPU", person_score_threshold=self.config.person_score_threshold)
        lidar = summarize_lidar(source.get("lidar", {}), now=now, config=self.config)
        if not self._running or not source_running:
            camera["stale"], lidar["stale"] = True, True
        warning = evaluate_warning(camera, lidar, config=self.config)
        warning.update(alarm_sequence=self._alarm_sequence, last_alarm_at=self._last_alarm_at,
                       alarm_requested=warning["level"] in ("notice", "warning")
                           and self._last_alarm_at is not None and 0 <= now-self._last_alarm_at < 1)
        source_name = source.get("source", "unknown")
        return {"mode": "mock" if source_name == "mock_fixture" else "live" if source_name in ("live_sdk", "live_ssh") else "unknown",
                "source": source_name, "running": self._running, "state": self._state,
                "thread_alive": self._thread is not None and self._thread.is_alive(),
                "error": self._error, "camera": camera, "lidar": lidar, "warning": warning,
                "source_diagnostics":{"available_ros_setups":source.get('available_ros_setups',[]),
                    "error":source.get('error'),"transport":source.get('transport'),
                    "note":"Existing ROS setups are discovery results; selecting one does not install software."},
                "thresholds": asdict(self.config), "read_only": True,
                "motion_commands_sent": False, "audio_played": False,
                "coverage": "Received camera view and sampled LiDAR points only; 360-degree coverage unverified"}

    def snapshot(self):
        with self._lock:
            return self._snapshot_locked(self._clock())

    def frame(self):
        with self._lock:
            now = self._clock()
            age = _age(self._jpeg_at, now)
            fresh = _fresh(self._source_state.get("camera", {}), "captured_at", now, self.config)
            return self._jpeg if (self._running and self._source_state.get("running") is True and fresh
                                 and age is not None and age <= self.config.stale_after_seconds) else None

    def _run(self):
        detector, last_frame_at, last_inference = None, None, -math.inf
        try:
            self.source.start()
            if self._stop.is_set():
                return
            try:
                detector = self._factory()
                with self._lock:
                    self._detector_state = "ready"
            except Exception as error:
                with self._lock:
                    self._detector_state, self._detector_error = "error", f"{type(error).__name__}: {error}"
            while not self._stop.is_set():
                before = self.source.snapshot()
                if not isinstance(before, dict):
                    raise ValueError("Sensor source snapshot must be a dictionary")
                with self._lock:
                    self._source_state = deepcopy(before)
                    self._state = "running" if detector else "running_degraded"
                now = self._clock()
                camera = before.get("camera", {})
                captured_at = camera.get("captured_at")
                if (_fresh(camera, "captured_at", now, self.config) and captured_at != last_frame_at
                        and now-last_inference >= self.config.inference_interval_seconds):
                    jpeg = self.source.frame()
                    after = self.source.snapshot()
                    # Independent snapshot/frame calls must not attach an old timestamp to a new image.
                    if after.get("camera", {}).get("captured_at") != captured_at:
                        self._stop.wait(.02)
                        continue
                    if isinstance(jpeg, bytes) and 0 < len(jpeg) <= 8_000_000:
                        last_frame_at, last_inference = captured_at, now
                        with self._lock:
                            self._jpeg, self._jpeg_at = jpeg, captured_at
                        if detector is not None:
                            started = time.perf_counter()
                            try:
                                result = detector.detect(jpeg)
                                people = normalize_people(result.get("people"), result.get("width"), result.get("height"),
                                                          self.config.person_score_threshold)
                                annotated = result.get("annotated_jpeg", jpeg)
                                if not isinstance(annotated, bytes) or not 0 < len(annotated) <= 8_000_000:
                                    raise ValueError("Detector returned invalid annotated JPEG")
                                sample = {"people": people, "captured_at": captured_at,
                                          "inference_ms": round((time.perf_counter()-started)*1000, 2)}
                                with self._lock:
                                    if not self._stop.is_set():
                                        self._sample = sample
                                        self._jpeg, self._jpeg_at = annotated, captured_at
                                        self._detector_state, self._detector_error = "ready", None
                            except Exception as error:
                                with self._lock:
                                    self._sample = None
                                    self._detector_state, self._detector_error = "error", f"{type(error).__name__}: {error}"
                with self._lock:
                    now = self._clock()
                    warning = self._snapshot_locked(now)["warning"]
                    if (warning["level"] in ("notice", "warning") and
                            (self._last_alarm_at is None or now-self._last_alarm_at >= self.config.alarm_cooldown_seconds)):
                        self._alarm_sequence += 1
                        self._last_alarm_at = now
                self._stop.wait(.04)
        except Exception as error:
            with self._lock:
                self._state, self._error = "error", f"{type(error).__name__}: {error}"
        finally:
            errors = []
            if detector is not None:
                try:
                    detector.close()
                except Exception as error:
                    errors.append("detector close: " + str(error))
            try:
                self.source.stop()
            except Exception as error:
                errors.append("source stop: " + str(error))
            with self._lock:
                self._running = False
                self._sample, self._jpeg, self._jpeg_at = None, None, None
                if errors:
                    self._state, self._error = "error", "; ".join(errors)
                elif self._state != "error":
                    self._state = "stopped"

    def stop(self, timeout=3.):
        timeout = _number(timeout)
        if timeout is None or not 0 <= timeout <= 30:
            raise ValueError("Invalid worker stop timeout")
        with self._lock:
            self._stop.set()
            self._running = False
            self._sample, self._jpeg, self._jpeg_at = None, None, None
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        with self._lock:
            if thread is not None and thread.is_alive():
                self._state, self._error = "error", "Worker still stopping; source/detector ownership has not been released"
            elif self._state != "error":
                self._state = "stopped"
        return self.snapshot()
