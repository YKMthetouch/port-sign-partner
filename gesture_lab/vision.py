"""Interpret MediaPipe Pose landmarks as a small set of demonstration gestures.

CALL (anatomical right arm up), HOLD (both arms horizontal), and DONE
(both arms up) are custom demo signals, NOT standard crane hand signals.
This module is a prototype interpreter, not a crane control or safety system.

Landmark identities remain anatomical when a preview is mirrored. Mirror the
preview only; do not swap the left/right landmark indices to match the screen.
No MediaPipe, camera, or robot dependency is needed to use this pure function.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

# Fixed MediaPipe Pose edges for drawing the two arms and the torso.
UPPER_BODY_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
)

_REQUIRED = (
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP,
)
_MIN_CONFIDENCE = 0.6
_FRAME_MARGIN = 0.01
_UNKNOWN = ("UNKNOWN", 0.0)


def _point(landmark: Any) -> tuple[float, float, float] | None:
    """Return x, y, confidence only for usable, in-frame observations."""
    try:
        x, y = float(landmark.x), float(landmark.y)
        z = float(getattr(landmark, "z", 0.0))
        visibility = float(landmark.visibility)
        presence = getattr(landmark, "presence", None)
        quality = visibility if presence is None else min(visibility, float(presence))
        values = [x, y, z, visibility, quality]
        if presence is not None:
            values.append(float(presence))
        if not all(math.isfinite(value) for value in values):
            return None
        if not _MIN_CONFIDENCE <= visibility <= 1.0:
            return None
        if presence is not None and not _MIN_CONFIDENCE <= float(presence) <= 1.0:
            return None
        if not (_FRAME_MARGIN < x < 1.0 - _FRAME_MARGIN
                and _FRAME_MARGIN < y < 1.0 - _FRAME_MARGIN):
            return None
        return x, y, quality
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _arm_shape(elbow: tuple[float, float], wrist: tuple[float, float],
               side: float) -> str | None:
    """Classify one arm in shoulder/hip-normalized body coordinates."""
    ex, ey = elbow
    wx, wy = wrist
    upper = math.hypot(ex, ey)
    lower = math.hypot(wx - ex, wy - ey)
    # Collapsed or implausibly long image-space bones are unreliable.
    if not (0.18 <= upper <= 1.35 and 0.18 <= lower <= 1.35):
        return None
    extension = (ex * (wx - ex) + ey * (wy - ey)) / (upper * lower)
    if extension < 0.70:
        return None

    if (ey <= -0.22 and wy <= -0.65 and wy - ey <= -0.20
            and abs(ex) <= 0.42 and abs(wx) <= 0.60):
        return "UP"
    if (ey >= 0.20 and wy >= 0.65 and wy - ey >= 0.20
            and -0.12 <= side * ex <= 0.50
            and -0.12 <= side * wx <= 0.55):
        return "DOWN"
    if (side * ex >= 0.35 and side * wx >= 0.85
            and side * (wx - ex) >= 0.25
            and abs(ey) <= 0.22 and abs(wy) <= 0.24):
        return "HORIZONTAL"
    return None


def classify_pose(landmarks: Sequence[Any] | None) -> tuple[str, float]:
    """Return (CALL/HOLD/DONE/UNKNOWN, conservative landmark confidence).

    Inputs use MediaPipe's normalized x/y coordinates and anatomical indices.
    Both shoulders, elbows, wrists, and hips must be visible and inside the
    frame. Missing/invalid landmarks or ambiguous shapes return UNKNOWN, 0.0.

    A clearly observed neutral pose (both arms naturally down) deliberately
    returns UNKNOWN with confidence >= 0.6. A caller may use this distinction
    to re-arm its gesture gate; loss of tracking must not re-arm that gate.
    The confidence is the minimum observation visibility/presence, not a
    calibrated probability. Absent/None presence uses visibility alone.
    """
    if landmarks is None:
        return _UNKNOWN
    try:
        if len(landmarks) <= max(_REQUIRED):
            return _UNKNOWN
        points = {index: _point(landmarks[index]) for index in _REQUIRED}
    except (TypeError, IndexError, KeyError):
        return _UNKNOWN
    if any(point is None for point in points.values()):
        return _UNKNOWN

    # All values were checked above; keep the rest of the calculation local.
    usable = {index: point for index, point in points.items() if point is not None}
    left, right = usable[LEFT_SHOULDER], usable[RIGHT_SHOULDER]
    dx, dy = right[0] - left[0], right[1] - left[1]
    shoulder_width = math.hypot(dx, dy)
    if shoulder_width < 0.07:
        return _UNKNOWN
    axis_x = (dx / shoulder_width, dy / shoulder_width)
    axis_y = (-axis_x[1], axis_x[0])
    mid_shoulder = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    mid_hip = (
        (usable[LEFT_HIP][0] + usable[RIGHT_HIP][0]) / 2,
        (usable[LEFT_HIP][1] + usable[RIGHT_HIP][1]) / 2,
    )
    torso = (mid_hip[0] - mid_shoulder[0], mid_hip[1] - mid_shoulder[1])
    torso_height = torso[0] * axis_y[0] + torso[1] * axis_y[1]
    if torso_height < 0:
        axis_y = (-axis_y[0], -axis_y[1])
        torso_height = -torso_height
    lateral_lean = abs(torso[0] * axis_x[0] + torso[1] * axis_x[1])
    if (torso_height < 0.10 or not 0.5 <= torso_height / shoulder_width <= 2.3
            or lateral_lean > 0.6 * torso_height):
        return _UNKNOWN
    scale = (shoulder_width + torso_height) / 2.0

    def relative(index: int, shoulder: tuple[float, float, float]) -> tuple[float, float]:
        point = usable[index]
        px, py = point[0] - shoulder[0], point[1] - shoulder[1]
        return ((px * axis_x[0] + py * axis_x[1]) / scale,
                (px * axis_y[0] + py * axis_y[1]) / scale)

    left_shape = _arm_shape(relative(LEFT_ELBOW, left), relative(LEFT_WRIST, left), -1.0)
    right_shape = _arm_shape(relative(RIGHT_ELBOW, right), relative(RIGHT_WRIST, right), 1.0)
    quality = min(point[2] for point in usable.values())
    if left_shape == "DOWN" and right_shape == "UP":
        return "CALL", quality
    if left_shape == right_shape == "HORIZONTAL":
        return "HOLD", quality
    if left_shape == right_shape == "UP":
        return "DONE", quality
    if left_shape == right_shape == "DOWN":
        return "UNKNOWN", quality
    return _UNKNOWN
