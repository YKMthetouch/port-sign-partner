"""Pose-only, temporal crane-sign *candidates* for an observation-only display.

This is a hand-written prototype, not a trained or validated crane recognizer.
Every output has intent UNKNOWN and execution_allowed False.  In particular,
STOP/EMERGENCY_STOP are display candidates, not an emergency-stop mechanism.
Do not map these candidates to the existing CALL/DONE demonstration actions.

Coordinates are anatomical: +x points toward the signaller's RIGHT shoulder,
+y toward the hips. Reflecting an image does not exchange landmark identities.
MOVE_LEFT/RIGHT therefore describe the signaller's anatomical side, not screen,
robot, crane, load, or world directions. Those frames need separate calibration.

The provisional image-description profile below looks for: horizontal elbow
flexion cycles; wrist circles above the forehead / downward wrist strokes from
roughly shoulder level; a stationary extended arm; fast bilateral raised sweeps; and
held crossed forearms overhead. These are hypotheses from the supplied diagram
description, not a universal signalling standard. The diagram's preliminary
touch/attention gesture is unclear and is NOT verified. Palm orientation is unobserved.

An optional hand_landmarks argument is reserved for integration. Supplying it
does NOT validate a palm or change candidate status: association, camera-view
geometry and hand-shape calibration are still needed. No SDK/camera dependency.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
import uuid


INTENTS = frozenset({"MOVE_LEFT", "MOVE_RIGHT", "HOIST_UP", "HOIST_DOWN",
                     "STOP", "EMERGENCY_STOP", "WORK_COMPLETE"})
PROFILE = {
    "id": "supplied_diagram_pose_temporal_provisional_v1",
    "validated_on_real_recordings": False,
    "trained_model": False,
    "coordinate_frame": "signaller_anatomical_right_positive",
    "hoist_up_pattern": "wrist_circle_above_forehead_proxy",
    "source": "User diagram description; exact image interpretation still requires calibration",
    "hand_orientation_verified": False,
}
REFERENCE_IDS = {'provided_1': '2611280003_1', 'provided_2': '2611280004_2',
                 'provided_3': '2611280005_3', 'provided_4': '2611280006_4',
                 'derived_stop': 'derived_stop_from_2611280005_3_f486',
                 'provided_6': '2611280008_6', 'provided_7': '2611280009_7'}
REFERENCE_INTENTS = {REFERENCE_IDS[key]: intent for key, intent in {
    'provided_1': 'MOVE_LEFT', 'provided_2': 'MOVE_RIGHT', 'provided_3': 'HOIST_UP',
    'provided_4': 'HOIST_DOWN', 'derived_stop': 'STOP', 'provided_6': 'EMERGENCY_STOP',
    'provided_7': 'WORK_COMPLETE'}.items()}
CAPTURE_PROFILE = {**PROFILE, "id": "provided_recordings_v1",
    "source": "Conditional GMR FK trajectories from supplied records 1,2,3,4,6,7; labels are provisional",
    "hoist_up_pattern": "raised_single_arm_repeated_vertical_strokes",
    "validated_on_real_recordings": False}


def validate_reference_config(value):
    """Validate local label assignment data; this does not authorize execution."""
    if (not isinstance(value, dict) or set(value) != {'version', 'profile', 'labels_confirmed', 'labels'}
            or value['version'] != 1 or type(value['version']) is not int
            or value['profile'] != CAPTURE_PROFILE['id'] or type(value['labels_confirmed']) is not bool
            or not isinstance(value['labels'], dict)
            or set(value['labels']) != set(REFERENCE_INTENTS)
            or any(not isinstance(item, str) for item in value['labels'].values())
            or set(value['labels'].values()) != INTENTS):
        raise ValueError('Invalid recording-reference label configuration')
    return {'profile': value['profile'], 'reference_intents': dict(value['labels']),
            'labels_confirmed': value['labels_confirmed']}
_REQUIRED = (0, 11, 12, 13, 14, 15, 16, 23, 24)
_BODY_REQUIRED = _REQUIRED[1:]
_ARMS = {"left": (11, 13, 15, -1), "right": (12, 14, 16, 1)}


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _field(item, key, default=None):
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def _point(item, *, min_confidence=.6):
    x, y, z, visibility = (_finite(_field(item, key, 0 if key == "z" else None))
                            for key in ("x", "y", "z", "visibility"))
    presence = _field(item, "presence")
    presence = visibility if presence is None else _finite(presence)
    if (None in (x, y, z, visibility, presence) or not min_confidence <= visibility <= 1
            or not min_confidence <= presence <= 1 or not .01 < x < .99 or not .01 < y < .99):
        return None
    return x, y, min(visibility, presence), z


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _normalize(landmarks, timestamp, *, require_nose=True, image_aspect=1., image_plane=False,
               min_confidence=.6):
    # The supplied-recording profile measures arms relative to the torso. It
    # never uses the face/forehead proxy needed by the older diagram profile.
    required = _REQUIRED if require_nose else _BODY_REQUIRED
    try:
        if landmarks is None or len(landmarks) <= max(required):
            return None
        points = {i: _point(landmarks[i], min_confidence=min_confidence) for i in required}
    except (TypeError, IndexError, KeyError):
        return None
    if any(p is None for p in points.values()):
        return None
    # MediaPipe x/z use image-width units while y uses image-height units.
    # Validate the original [0, 1] frame coordinates first, then use one unit
    # for lengths, torso geometry and 3-D axes. Square/isotropic fixtures keep
    # the historical default of 1; the camera supplies its actual height/width.
    image_aspect = _finite(image_aspect)
    if image_aspect is None or not .1 <= image_aspect <= 10:
        return None
    points = {i: (p[0], p[1]*image_aspect, p[2], p[3]) for i, p in points.items()}
    if image_plane:
        # Camera gestures are judged in the visible image plane consistently.
        # MediaPipe normalized-image z can exaggerate a forward forearm and
        # previously rejected otherwise visible human poses as impossible.
        # This is a stream-level choice, never a per-frame depth fallback.
        points = {i: (p[0], p[1], p[2], 0.) for i, p in points.items()}
    left, right = points[11], points[12]
    width = _distance(left, right)
    if width < .07:
        return None
    axis = ((right[0] - left[0]) / width, (right[1] - left[1]) / width)
    down = (-axis[1], axis[0])
    center = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    hip = ((points[23][0] + points[24][0]) / 2,
           (points[23][1] + points[24][1]) / 2)
    torso = (hip[0] - center[0], hip[1] - center[1])
    height = torso[0] * down[0] + torso[1] * down[1]
    if height < 0:
        height, down = -height, (-down[0], -down[1])
    if (height < .10 or not .5 <= height / width <= 2.3
            or abs(torso[0] * axis[0] + torso[1] * axis[1]) > .6 * height):
        return None
    scale = (width + height) / 2
    normalized = {}
    normalized_3d = {}
    shoulder_z = (left[3] + right[3]) / 2
    for i, p in points.items():
        delta = (p[0] - center[0], p[1] - center[1])
        normalized[i] = ((delta[0] * axis[0] + delta[1] * axis[1]) / scale,
                         (delta[0] * down[0] + delta[1] * down[1]) / scale)
        normalized_3d[i] = (*normalized[i], (p[3]-shoulder_z)/scale)
    # Nose is a rough forehead proxy, not an anatomical forehead measurement.
    if require_nose and not -.95 <= normalized[0][1] <= -.12:
        return None
    # Pose z is only an estimate. Use it to avoid treating a forearm pointing
    # toward the camera as a zero-length limb; this is not a distance sensor.
    center3 = (center[0], center[1], shoulder_z)
    r3 = (right[0]-left[0], right[1]-left[1], right[3]-left[3])
    width3 = math.sqrt(sum(v*v for v in r3))
    axis3 = tuple(v/width3 for v in r3)
    to_hips3 = (hip[0]-center[0], hip[1]-center[1], (points[23][3]+points[24][3])/2-shoulder_z)
    lateral = sum(a*b for a, b in zip(to_hips3, axis3))
    down3 = tuple(a-lateral*b for a, b in zip(to_hips3, axis3))
    height3 = math.sqrt(sum(v*v for v in down3))
    if height3 < .05:
        return None
    down3 = tuple(v/height3 for v in down3)
    forward3 = (axis3[1]*down3[2]-axis3[2]*down3[1],
                axis3[2]*down3[0]-axis3[0]*down3[2],
                axis3[0]*down3[1]-axis3[1]*down3[0])
    scale3 = (width3+height3)/2
    body_points = {}
    for i, p in points.items():
        delta3 = (p[0]-center3[0], p[1]-center3[1], p[3]-center3[2])
        body_points[i] = tuple(sum(a*b for a, b in zip(delta3, basis))/scale3
                               for basis in (axis3, down3, forward3))
    arms = {}
    body_arms = {}
    for side, (s, e, w, direction) in _ARMS.items():
        shoulder, elbow, wrist = (normalized[i] for i in (s, e, w))
        upper, lower = _distance(elbow, shoulder), _distance(wrist, elbow)
        shoulder3, elbow3, wrist3 = (normalized_3d[i] for i in (s, e, w))
        upper3 = math.dist(elbow3, shoulder3)
        lower3 = math.dist(wrist3, elbow3)
        minimum_limb, maximum_limb = (.04, 1.6) if image_plane else (.16, 1.4)
        if not (minimum_limb <= upper3 <= maximum_limb and minimum_limb <= lower3 <= maximum_limb):
            return None
        extension = (sum((a-b)*(c-a) for a, b, c in zip(elbow3, shoulder3, wrist3)) / (upper3*lower3))
        outward_elbow = direction * (elbow[0] - shoulder[0])
        outward_wrist = direction * (wrist[0] - shoulder[0])
        arms[side] = {"elbow": elbow, "wrist": wrist, "shoulder": shoulder,
            "elbow3": elbow3, "wrist3": wrist3, "extension": extension,
            "down": elbow[1] >= .20 and wrist[1] >= .65
                    and abs(wrist[0] - shoulder[0]) <= .55 and abs(wrist3[2]-shoulder3[2]) <= .45,
            "horizontal": outward_elbow >= .32 and abs(elbow[1]) <= .26
                          and outward_wrist >= .48 and abs(wrist[1]) <= .45,
            "extended": outward_wrist >= .90 and abs(elbow[1]) <= .22
                        and abs(wrist[1]) <= .22 and extension >= .8}
        bs, be, bw = (body_points[i] for i in (s, e, w))
        body_down = be[1] >= .2 and bw[1] >= .65 and abs(bw[0]-bs[0]) <= .55 and abs(bw[2]-bs[2]) <= .45
        arms[side]['down'] = body_down
        # Initial/next-sign preparation should accept relaxed, visible arms.
        # Use image-plane positions here: estimated depth is noisy when hands
        # hang a little forward. Gesture classification keeps body_down above.
        arms[side]['resting'] = body_down or (elbow[1] >= .10 and wrist[1] >= .55
            and wrist[1] >= elbow[1] + .08
            and abs(wrist[0] - shoulder[0]) <= .80
            and direction * wrist[0] >= .10)
        body_arms[side] = {'shoulder': bs, 'elbow': be, 'wrist': bw, 'down': body_down}
    return {"t": timestamp, "points": normalized, "points3": normalized_3d, "arms": arms,
            "body_points": body_points, "body_arms": body_arms, "center": center,
            "scale": scale, "axis": axis, "quality": min(p[2] for p in points.values()),
            "forehead_y": normalized[0][1] - .18 if require_nose else None}


def _span(frames):
    return frames[-1]["t"] - frames[0]["t"] if len(frames) > 1 else 0.


def _range(values):
    return max(values) - min(values) if values else 0.


def _oscillation(values, times, excursion=.16, *, maximum_turn_seconds=1.3,
                 minimum_turns=3, minimum_range=.32):
    """Hysteretic turns ignore jitter; repeated cycles must be temporally smooth."""
    if len(values) < 6 or times[-1] - times[0] < .65:
        return {"valid": False}
    speeds = [abs(b - a) / (tb - ta) for a, b, ta, tb in
              zip(values, values[1:], times, times[1:])]
    if max(speeds, default=0) > 5.5:
        return {"valid": False, "reason": "discontinuous_trajectory"}
    anchor, direction = values[0], 0
    turns, turn_times = [], []
    extreme, extreme_time = anchor, times[0]
    for value, timestamp in zip(values[1:], times[1:]):
        if direction == 0:
            if abs(value - anchor) >= excursion:
                direction = 1 if value > anchor else -1
                extreme, extreme_time = value, timestamp
        elif (value - extreme) * direction > 0:
            extreme, extreme_time = value, timestamp
        elif (extreme - value) * direction >= excursion:
            turns.append(extreme)
            turn_times.append(extreme_time)
            direction *= -1
            extreme, extreme_time = value, timestamp
    intervals = [b - a for a, b in zip(turn_times, turn_times[1:])]
    regular = all(.14 <= interval <= maximum_turn_seconds for interval in intervals)
    # The diagram profile keeps three turns; the recording profile allows two
    # reversals. A one-way stroke or a stationary hand still cannot qualify.
    valid = len(turns) >= minimum_turns and regular and _range(values) >= minimum_range
    return {"valid": valid, "turns": len(turns), "range": round(_range(values), 4),
            "peak_speed_body_units_s": round(max(speeds, default=0), 4)}


def _circle(xs, ys, times):
    if len(xs) < 12 or times[-1] - times[0] < .8:
        return {"valid": False}
    width, height = _range(xs), _range(ys)
    if min(width, height) < .28 or not .5 <= width / height <= 2:
        return {"valid": False}
    center = ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2)
    radii = [math.hypot(x - center[0], y - center[1]) for x, y in zip(xs, ys)]
    radius = sum(radii) / len(radii)
    if not .12 <= radius <= .5 or _range(radii) / radius > .55:
        return {"valid": False}
    angles = [math.atan2(y - center[1], x - center[0]) for x, y in zip(xs, ys)]
    steps = [math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in zip(angles, angles[1:])]
    distance = sum(abs(step) for step in steps)
    signed = sum(steps)
    if not distance or max(abs(step) for step in steps) > .8:
        return {"valid": False}
    consistency = abs(signed) / distance
    speed = max(math.hypot(x2-x1, y2-y1)/(t2-t1) for x1,x2,y1,y2,t1,t2 in
                zip(xs,xs[1:],ys,ys[1:],times,times[1:]))
    valid = abs(signed) >= 1.8 * math.pi and consistency >= .9 and speed <= 5.5
    return {"valid": valid, "turns": round(signed / (2 * math.pi), 3),
            "direction_consistency": round(consistency, 3), "radius_body_units": round(radius, 3)}


class CraneRecognizer:
    """Pure observer. Caller supplies one subject and strictly increasing seconds.

    Visible relaxed arms held for .25 seconds (at least five frames) prepare
    the supplied-recording profile; the older diagram profile keeps its .5
    second neutral hold. Issuing an event or losing valid tracking disarms the
    source until another held neutral.
    ``candidate_event`` is a one-frame publication pulse; consumers use the
    retained ``latest_event`` and ``event_valid`` plus (recognizer_run_id,
    event_sequence) to consume it once despite slower polling. The payload lasts
    at most .6 seconds and invalid observations revoke it immediately. An event
    remains an unverified recognition candidate, not execution authorization.
    """
    def __init__(self, *, max_gap_seconds=.30, window_seconds=None, profile="provided_recordings_v1",
                 reference_intents=None, labels_confirmed=False):
        if profile not in (CAPTURE_PROFILE['id'], PROFILE['id']):
            raise ValueError('Unsupported crane recognition profile')
        self.profile = dict(CAPTURE_PROFILE if profile == CAPTURE_PROFILE['id'] else PROFILE)
        if reference_intents is not None and not isinstance(reference_intents, Mapping):
            raise ValueError('Invalid reference intent mapping')
        self.reference_intents = dict(REFERENCE_INTENTS if reference_intents is None else reference_intents)
        if (set(self.reference_intents) != set(REFERENCE_INTENTS)
                or any(not isinstance(v, str) for v in self.reference_intents.values())
                or set(self.reference_intents.values()) != INTENTS or type(labels_confirmed) is not bool):
            raise ValueError('Invalid reference intent mapping')
        self.labels_confirmed = labels_confirmed
        window_seconds = (6.5 if profile == CAPTURE_PROFILE['id'] else 2.4) if window_seconds is None else window_seconds
        max_gap_seconds, window_seconds = _finite(max_gap_seconds), _finite(window_seconds)
        if (max_gap_seconds is None or not .05 <= max_gap_seconds <= 1
                or window_seconds is None or not 1.2 <= window_seconds <= 8):
            raise ValueError("Invalid temporal calibration window")
        self.max_gap_seconds = float(max_gap_seconds)
        self.window_seconds = float(window_seconds)
        self._history = deque(maxlen=1200)
        self._last_timestamp = None
        self._last_image_geometry = None
        self._candidate = None
        self._candidate_since = None
        self._published = False
        self._last_published = None
        self._sequence = 0
        self._run_id = str(uuid.uuid4())
        self._armed = False
        self._arming_reason = "initial_neutral_required"
        self._latest_event = None
        self._event_available = False
        self.event_retention_seconds = .6

    def reset(self, reason="manual_reset"):
        self._history.clear()
        self._last_timestamp = None
        self._last_image_geometry = None
        self._candidate = self._candidate_since = None
        self._published = False
        self._armed = False
        self._arming_reason = "neutral_required_after_tracking_loss"
        self._event_available = False
        return self._result("dropped", reasons=[str(reason)])

    def _result(self, status, candidate=None, *, reasons=(), evidence=None,
                quality=0., timestamp=None, hands_supplied=False):
        stable, event, repeated = False, False, False
        if candidate is not None:
            if candidate != self._candidate:
                self._candidate, self._candidate_since = candidate, timestamp
                self._published = False
            stable = timestamp - self._candidate_since >= .25
            if stable and not self._published and self._armed:
                event = True
                repeated = candidate == self._last_published
                self._sequence += 1
                self._published = True
                self._last_published = candidate
                self._armed = False
                self._arming_reason = "neutral_required_after_event"
                self._latest_event = {"sequence": self._sequence, "intent": candidate,
                                      "observed_at": timestamp, "confidence": quality,
                                      "reference_id": (evidence or {}).get('reference_id')}
                self._event_available = True
        else:
            self._candidate = self._candidate_since = None
            self._published = False
        if status == "neutral":
            if not self._armed and self._history:
                latest_at = self._history[-1]['t']
                neutral_frames = [f for f in self._history if f['t'] >= latest_at-.65]
                self._history.clear()
                self._history.extend(neutral_frames)
            self._armed = True
            self._arming_reason = "ready"
            self._event_available = False
        event_valid = bool(self._event_available and self._latest_event is not None
                           and timestamp is not None
                           and 0 <= timestamp - self._latest_event["observed_at"] <= self.event_retention_seconds)
        details = {"profile": self.profile["id"], "samples": len(self._history),
                   "window_seconds": round(_span(self._history), 4),
                   "coordinate_frame": PROFILE["coordinate_frame"],
                   "palm_orientation_verified": False,
                   "hand_landmarks_supplied_but_not_interpreted": hands_supplied,
                   "geometry_mode": self._last_image_geometry[0] if self._last_image_geometry else "reference_3d",
                   "camera_view_scope": "front_view_only" if self._last_image_geometry and self._last_image_geometry[0] == "camera_image_plane" else None,
                   "image_aspect_height_over_width": self._last_image_geometry[1] if self._last_image_geometry else None,
                   **(evidence or {})}
        return {"intent": "UNKNOWN", "candidate": candidate, "confidence": quality,
                "confidence_kind": "landmark_quality_not_recognition_probability",
                "status": status, "reasons": list(reasons), "evidence": details,
                "requires_hand_landmarks": candidate in
                    {"MOVE_LEFT", "MOVE_RIGHT", "HOIST_UP", "HOIST_DOWN", "STOP"},
                "stable_candidate": stable, "candidate_event": event,
                "reference_id": (evidence or {}).get('reference_id'),
                "label_assignment_confirmed": self.labels_confirmed,
                "repeated_candidate": repeated, "candidate_sequence": self._sequence,
                "recognizer_run_id": self._run_id, "event_sequence": self._sequence,
                "latest_event": dict(self._latest_event) if self._latest_event else None,
                "event_valid": event_valid, "event_retention_seconds": self.event_retention_seconds,
                "armed": self._armed, "needs_neutral": not self._armed,
                "arming_reason": self._arming_reason,
                "neutral": status == "neutral", "dropped": status == "dropped",
                "execution_allowed": False, "robot_action": None,
                "calibration_required": True}

    def _recent(self, seconds):
        end = self._history[-1]["t"]
        return [f for f in self._history if f["t"] >= end - seconds - 1e-8]

    @staticmethod
    def _held(frames, predicate, seconds=.5):
        return len(frames) >= 5 and _span(frames) >= seconds and all(predicate(f) for f in frames)

    @staticmethod
    def _quiet(frames, side, tolerance=.10):
        return all(_range([f["arms"][side]["wrist"][axis] for f in frames]) <= tolerance
                   for axis in (0, 1))

    def _detect(self):
        return self._detect_recording() if self.profile['id'] == CAPTURE_PROFILE['id'] else self._detect_diagram()

    def _detect_recording(self):
        """Provisional features measured from the supplied robot recordings.

        A recording id is matched before the configurable intent label. No arm
        side alone defines travel direction. Depth is a pose estimate, never a
        person-distance estimate. Thresholds still require on-site evaluation.
        """
        frames = list(self._history)
        while frames and all(frames[0]['body_arms'][s]['down'] for s in _ARMS):
            frames.pop(0)
        if not frames:
            return None, {}
        now = frames[-1]
        recent = [f for f in frames if f['t'] >= now['t']-.85]
        times = [f['t'] for f in frames]

        def publish(reference, feature, **evidence):
            reference = REFERENCE_IDS[reference]
            return self.reference_intents[reference], {'reference_id': reference, 'feature': feature,
                'label_assignment_confirmed': self.labels_confirmed,
                'source_interpretation_confirmed': False, **evidence}

        def values(side, axis, window=frames):
            return [f['body_arms'][side]['wrist'][axis] for f in window]

        def quiet(side, window, limit=.17):
            return all(_range(values(side, axis, window)) <= limit for axis in (0, 1))

        def held(window, predicate, seconds=.65):
            return len(window) >= 5 and _span(window) >= seconds and all(predicate(f) for f in window)

        def wave(values, times, excursion=.10):
            return _oscillation(values, times, excursion, maximum_turn_seconds=3.,
                                minimum_turns=2, minimum_range=.24)

        # 6 is bilateral repeated elevation; 7 is one inward convergence and
        # a quiet hold. They must not be distinguished by a single raised pose.
        if len(frames) >= 8 and _span(frames) >= .8:
            waves = [wave(values(side, 1), times, .12) for side in _ARMS]
            if (all(w.get('valid') and w['range'] >= .30 for w in waves)
                    and all(min(values(side, 1)) <= -.15 for side in _ARMS)
                    and all(-1.6 <= f['body_arms'][side]['wrist'][1] <= 1.15 for f in frames for side in _ARMS)
                    and all(now['body_arms'][side]['wrist'][1] < .5 for side in _ARMS)):
                return publish('provided_6', 'bilateral_repeated_vertical_motion', waves=waves)
        raised = lambda f: all(f['body_arms'][side]['wrist'][1] < -.15 for side in _ARMS)
        gaps = [abs(f['body_arms']['right']['wrist'][0]-f['body_arms']['left']['wrist'][0]) for f in frames]
        completion_hold = [f for f in frames if f['t'] >= now['t']-.5]
        if (held(completion_hold, raised, .4) and all(quiet(side, completion_hold) for side in _ARMS)
                and gaps[-1] <= 1.6 and max(gaps)-gaps[-1] >= .3):
            return publish('provided_7', 'bilateral_inward_convergence_and_hold',
                           wrist_gap_body_units=gaps[-1], convergence_body_units=max(gaps)-gaps[-1])
        for side, other in (('right', 'left'), ('left', 'right')):
            # Derived STOP reference uses a raised single arm held still.
            high = lambda f: (f['body_arms'][side]['wrist'][1] < -.25
                              and f['arms'][other]['resting'])
            if held(recent, high) and quiet(side, recent, .10):
                return publish('derived_stop', 'single_raised_arm_static_hold', arm=side)
            if (len(frames) < 8 or _span(frames) < .8
                    or not all(f['arms'][other]['resting'] for f in frames)):
                continue
            def suffix_in_band(low, high):
                start = len(frames)
                while start > 0 and low <= frames[start-1]['body_arms'][side]['wrist'][1] <= high:
                    start -= 1
                return frames[start:]
            upper_frames = suffix_in_band(-1.6, .60)
            if len(upper_frames) >= 8:
                upper_y = values(side, 1, upper_frames)
                vertical = wave(upper_y, [f['t'] for f in upper_frames])
                if vertical.get('valid') and min(upper_y) <= -.15 and now['body_arms'][side]['wrist'][1] <= .15:
                    return publish('provided_3', 'single_arm_repeated_upper_strokes', arm=side, wave=vertical)
            lower_frames = suffix_in_band(-.15, 1.25)
            if len(lower_frames) >= 8:
                lower_y = values(side, 1, lower_frames)
                vertical = wave(lower_y, [f['t'] for f in lower_frames])
                if vertical.get('valid') and min(lower_y) <= .50 and max(lower_y) >= .70 and _range(lower_y) >= .32:
                    return publish('provided_4', 'single_arm_repeated_lower_strokes', arm=side, wave=vertical)
            horizontal_frames = suffix_in_band(-.20, .55)
            if len(horizontal_frames) < 8:
                continue
            xs, ys = values(side, 0, horizontal_frames), values(side, 1, horizontal_frames)
            horizontal = wave(xs, [f['t'] for f in horizontal_frames])
            if (horizontal.get('valid') and _range(ys) <= .40
                    and min(ys) >= -.20 and max(ys) <= .58):
                outward = sorted((1 if side == 'right' else -1) *
                                 (f['body_arms'][side]['wrist'][0]-f['body_arms'][side]['shoulder'][0])
                                 for f in horizontal_frames)
                median = outward[len(outward)//2]
                if median <= .45:
                    return publish('provided_1', 'single_arm_inward_band_lateral_motion', arm=side,
                                   outward_median_body_units=median, wave=horizontal)
                if median >= .62:
                    return publish('provided_2', 'single_arm_outward_band_lateral_motion', arm=side,
                                   outward_median_body_units=median, wave=horizontal)
        return None, {}

    def _detect_diagram(self):
        frames = list(self._history)
        recent = self._recent(.65)
        now = frames[-1]
        times = [f["t"] for f in frames]
        # Emergency candidate has first priority. Both wrists must currently
        # remain raised and on their anatomical sides; static hands-up is not it.
        raised = lambda f: all(f["arms"][s]["wrist"][1] <= -.20
                               and d * f["arms"][s]["wrist"][0] >= .2
                               for s, d in (("left", -1), ("right", 1)))
        if len(frames) >= 8 and _span(frames) >= .8 and all(raised(f) for f in frames):
            waves = [_oscillation([f["arms"][side]["wrist"][0] for f in frames], times, .2)
                     for side in ("left", "right")]
            if all(w.get("valid") and w["range"] >= .45
                   and w["peak_speed_body_units_s"] >= 1.2 for w in waves):
                return "EMERGENCY_STOP", {"feature": "bilateral_fast_raised_lateral_sweeps", "waves": waves}
        # A held horizontal arm takes precedence over older travel-cycle evidence.
        for side, other in (("left", "right"), ("right", "left")):
            if (self._held(recent, lambda f: f["arms"][side]["extended"] and f["arms"][other]["down"])
                    and self._quiet(recent, side)):
                return "STOP", {"feature": "held_extended_horizontal_arm", "arm": side,
                                "ambiguity": "Palm-up versus other horizontal-arm shapes is unobserved"}
        crossed = lambda f: (all(f["arms"][s]["wrist"][1] < f["forehead_y"] for s in _ARMS)
                            and f["arms"]["left"]["wrist"][0] > .05
                            and f["arms"]["right"]["wrist"][0] < -.05
                            and f["arms"]["left"]["elbow"][0] < -.2
                            and f["arms"]["right"]["elbow"][0] > .2)
        if (self._held(recent, crossed) and all(self._quiet(recent, side) for side in _ARMS)):
            return "WORK_COMPLETE", {"feature": "held_crossed_forearms_above_forehead_proxy"}
        if len(frames) < 8 or _span(frames) < .8:
            return None, {}
        for side, other in (("left", "right"), ("right", "left")):
            if not all(f["arms"][other]["down"] for f in frames):
                continue
            xs = [f["arms"][side]["wrist"][0] for f in frames]
            ys = [f["arms"][side]["wrist"][1] for f in frames]
            if all(f["arms"][side]["horizontal"] for f in frames):
                wave = _oscillation(xs, times)
                elbow_span = max(_range([f["arms"][side]["elbow"][axis] for f in frames])
                                 for axis in (0, 1))
                extensions = [f["arms"][side]["extension"] for f in frames]
                if (wave.get("valid") and _range(ys) <= .30 and elbow_span <= .16
                        and max(extensions) >= .8 and min(extensions) <= .5):
                    return "MOVE_" + side.upper(), {"feature": "repeated_horizontal_elbow_flexion",
                                                    "arm": side, "wave": wave}
            if all(f["arms"][side]["wrist"][1] < f["forehead_y"] for f in frames):
                circle = _circle(xs, ys, times)
                if circle.get("valid"):
                    return "HOIST_UP", {"feature": "wrist_circle_above_forehead_proxy",
                                        "arm": side, "circle": circle}
            wave = _oscillation(ys, times)
            if (wave.get("valid") and _range(xs) <= .30 and min(ys) <= .25
                    and max(ys) >= .75 and all(-.25 <= y <= 1.5 for y in ys)):
                return "HOIST_DOWN", {"feature": "repeated_downward_strokes_from_shoulder_level",
                                      "arm": side, "wave": wave}
        return None, {}

    def update(self, pose_landmarks, timestamp, people=1, *, hand_landmarks=None, image_aspect=1., image_plane=False):
        """Consume one frame; invalid/multiple-person/stale data cannot bridge cycles."""
        timestamp = _finite(timestamp)
        if timestamp is None:
            return self.reset("invalid_timestamp")
        if type(people) is not int or people != 1:
            return self.reset("subject_count_must_be_exactly_one")
        image_aspect = _finite(image_aspect)
        if image_aspect is None or not .1 <= image_aspect <= 10:
            return self.reset("invalid_image_aspect")
        if type(image_plane) is not bool:
            return self.reset("invalid_image_geometry")
        recording_profile = self.profile['id'] == CAPTURE_PROFILE['id']
        if image_plane and not recording_profile:
            return self.reset("image_plane_requires_recording_profile")
        geometry = ("camera_image_plane" if image_plane else "reference_3d", image_aspect)
        if self._last_image_geometry is not None and geometry != self._last_image_geometry:
            self.reset("image_geometry_changed")
            self._last_image_geometry = geometry
            self._last_timestamp = timestamp
            return self._result("dropped", reasons=["image_geometry_changed"])
        self._last_image_geometry = geometry
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return self.reset("non_increasing_timestamp")
        if self._last_timestamp is not None and timestamp - self._last_timestamp > self.max_gap_seconds:
            self.reset("observation_gap")
            # Deliberately discard the first frame after a gap, requiring a fresh series.
            self._last_timestamp = timestamp
            return self._result("dropped", reasons=["observation_gap"])
        frame = _normalize(pose_landmarks, timestamp, require_nose=not recording_profile,
                           image_aspect=image_aspect, image_plane=image_plane)
        if frame is None:
            return self.reset("invalid_or_occluded_pose")
        if self._history:
            previous = self._history[-1]
            axis_dot = sum(a * b for a, b in zip(previous["axis"], frame["axis"]))
            if (_distance(previous["center"], frame["center"]) / previous["scale"] > .40
                    or not .75 <= frame["scale"] / previous["scale"] <= 1.33 or axis_dot < .8):
                self.reset("subject_or_geometry_discontinuity")
                self._last_timestamp = timestamp
                return self._result("dropped", reasons=["subject_or_geometry_discontinuity"])
        self._last_timestamp = timestamp
        self._history.append(frame)
        while self._history and timestamp - self._history[0]["t"] > self.window_seconds:
            self._history.popleft()
        candidate, evidence = self._detect()
        if candidate:
            reasons = ["pose_only_candidate_not_validated_on_real_recordings",
                       "no_standard_signal_or_execution_confirmation"]
            if candidate in {"MOVE_LEFT", "MOVE_RIGHT", "HOIST_UP", "HOIST_DOWN", "STOP"}:
                reasons.append("palm_orientation_requires_calibrated_hand_landmarks")
            return self._result("candidate_unverified", candidate, reasons=reasons,
                                evidence=evidence, quality=min(f["quality"] for f in self._history),
                                timestamp=timestamp, hands_supplied=hand_landmarks is not None)
        recent = self._recent(.65)
        if recording_profile:
            # Only the consecutive, currently visible rest pose matters for
            # preparation. An earlier raised pose in the .65 second window
            # must not make the user keep waiting after lowering both arms.
            resting = lambda f: all(f["arms"][s]["resting"] for s in _ARMS)
            start = len(recent)
            while start > 0 and resting(recent[start - 1]):
                start -= 1
            neutral = self._held(recent[start:], resting, .25)
        else:
            neutral = self._held(recent, lambda f: all(f["arms"][s]["down"] for s in _ARMS))
        return self._result("neutral" if neutral else "collecting" if _span(self._history) < .8 else "ambiguous",
                            reasons=[] if neutral else ["insufficient_or_ambiguous_temporal_evidence"],
                            quality=frame["quality"], timestamp=timestamp,
                            hands_supplied=hand_landmarks is not None)
