"""Conditional G1 FK -> synthetic camera landmarks, for offline coverage only.

These are projections of a robot model under an unconfirmed GMR interpretation.
They are not observations of a person, sign labels, or recognition-accuracy data.
The shoulders/hips define the torso frame; ``head_link`` is deliberately unused
because its link origin is not the visible head centre in this model.
"""
from __future__ import annotations

import math
from pathlib import Path
import json


BODY_POINTS = {0: 'head_mocap', 11: 'left_shoulder_roll_link',
               12: 'right_shoulder_roll_link', 13: 'left_elbow_link',
               14: 'right_elbow_link', 15: 'left_wrist_yaw_link',
               16: 'right_wrist_yaw_link', 23: 'left_hip_pitch_link',
               24: 'right_hip_pitch_link'}


def subtract(a, b):
    return [x-y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    length = norm(a)
    if not math.isfinite(length) or length < 1e-6:
        raise ValueError('Degenerate torso basis')
    return [x/length for x in a]


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def midpoint(a, b):
    return [(x+y)/2 for x, y in zip(a, b)]


def body_coordinates(frame):
    """Anatomical right, torso down, torso forward, scaled by torso dimensions."""
    points = {index: frame[name] for index, name in BODY_POINTS.items()}
    if any(len(p) != 3 or any(type(v) not in (float, int) or not math.isfinite(v) for v in p)
           for p in points.values()):
        raise ValueError('Invalid FK body point')
    centre = midpoint(points[11], points[12])
    right = unit(subtract(points[12], points[11]))
    to_hips = subtract(midpoint(points[23], points[24]), centre)
    down = unit(subtract(to_hips, [dot(to_hips, right)*v for v in right]))
    forward = unit(cross(right, down))
    width = norm(subtract(points[12], points[11]))
    height = dot(to_hips, down)
    scale = (width+height)/2
    if not .05 <= scale <= 2:
        raise ValueError('Implausible torso scale')
    return {index: [dot(subtract(point, centre), axis)/scale for axis in (right, down, forward)]
            for index, point in points.items()}


def projected_pose(frame, *, yaw_degrees=0., roll_degrees=0., mirror=False, image_scale=.18):
    """Create a documented pinhole-free orthographic projection of FK points."""
    yaw, roll = math.radians(yaw_degrees), math.radians(roll_degrees)
    points = [{'x': .5, 'y': .45, 'z': 0., 'visibility': .98, 'presence': .98} for _ in range(33)]
    for index, (x, y, z) in body_coordinates(frame).items():
        horizontal, depth = x*math.cos(yaw)+z*math.sin(yaw), -x*math.sin(yaw)+z*math.cos(yaw)
        horizontal, vertical = (horizontal*math.cos(roll)-y*math.sin(roll),
                                horizontal*math.sin(roll)+y*math.cos(roll))
        px = .5-image_scale*horizontal
        points[index] = {'x': 1-px if mirror else px, 'y': .45+image_scale*vertical,
                         'z': image_scale*depth, 'visibility': .98, 'presence': .98}
    return points


def load_preview(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if (data.get('format') != 'g1_conditional_fk_preview/v1'
            or data.get('profile_applies_to_recording') != 'unconfirmed'
            or data.get('robot_execution_allowed') is not False
            or data.get('frame_count') != len(data.get('frames', []))
            or type(data.get('fps')) not in (int, float) or not 1 <= data['fps'] <= 240):
        raise ValueError('Expected conditional FK preview with unchanged frame count')
    return data


def sample_preview(data, *, fps=30., speed=1., **projection):
    """Preserve source chronology; resample timestamps, without relabelling signs."""
    if not 1 <= fps <= 120 or not .1 <= speed <= 3:
        raise ValueError('Unsupported test rate')
    duration = (data['frame_count']-1)/data['fps']/speed
    count = math.floor(duration*fps)+1
    for index in range(count):
        at = index/fps
        source_index = min(round(at*speed*data['fps']), data['frame_count']-1)
        yield at, source_index, projected_pose(data['frames'][source_index], **projection)
