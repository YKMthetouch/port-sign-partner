"""Audit camera-rule coverage on conditional robot FK projections, not people."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crane_vision import CraneRecognizer
from capture_pose_fixture import load_preview, sample_preview, body_coordinates


ROOT = Path(__file__).resolve().parents[2]
HYPOTHESES = {1: 'MOVE_LEFT', 2: 'MOVE_RIGHT', 3: 'HOIST_UP', 4: 'HOIST_DOWN',
              6: 'EMERGENCY_STOP', 7: 'WORK_COMPLETE'}


def coverage(data, *, yaw_degrees, speed):
    recognizer = CraneRecognizer()
    candidates, statuses, reasons = Counter(), Counter(), Counter()
    events, armed_frames = [], 0
    for at, source_index, pose in sample_preview(data, fps=30, speed=speed, yaw_degrees=yaw_degrees):
        result = recognizer.update(pose, at)
        candidates[result['candidate'] or 'NONE'] += 1
        statuses[result['status']] += 1
        reasons.update(result['reasons'])
        armed_frames += int(result['armed'])
        if result['candidate_event']:
            events.append({'observed_at': round(at, 4), 'source_frame': source_index,
                           'candidate': result['candidate'], 'reference_id': result['reference_id'],
                           'sequence': result['event_sequence']})
    return {'view_yaw_degrees': yaw_degrees, 'playback_time_scale': speed,
            'candidate_frame_counts': dict(candidates), 'status_frame_counts': dict(statuses),
            'reasons': dict(reasons), 'armed_frames': armed_frames, 'events': events}


def audit(directory):
    records = []
    for path in sorted(directory.glob('*/body_preview.json')):
        number = int(path.parent.name.rsplit('_', 1)[1])
        data = load_preview(path)
        body = [body_coordinates(frame) for frame in data['frames']]
        ranges = {}
        for side, point in [('left', 15), ('right', 16)]:
            ranges[side] = {name: {'minimum': min(row[point][axis] for row in body),
                                   'maximum': max(row[point][axis] for row in body)}
                            for axis, name in enumerate(('right', 'down', 'forward'))}
        records.append({'record_id': path.parent.name, 'number': number,
                        'intent_hypothesis': HYPOTHESES.get(number), 'intent_confirmed': False,
                        'archive_sha256': data['archive_sha256'],
                        'fk_json_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'frame_count': data['frame_count'], 'fps': data['fps'],
                        'body_frame_wrist_ranges': ranges,
                        'conditions': [coverage(data, yaw_degrees=yaw, speed=speed)
                                       for yaw in (0, -30, 30) for speed in (.75, 1., 1.25)]})
    return {'format': 'conditional_capture_projection_audit/v1',
            'scope': 'Synthetic orthographic views of unconfirmed GMR robot FK. No human video, camera, SDK, motion execution or accuracy claim.',
            'basis': 'shoulder roll joint centres and hip pitch joint centres; head_mocap is a nose proxy; head_link is not used',
            'intent_labels_are_hypotheses': True, 'source_interpretation_confirmed': False,
            'records': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT/'motion_training/runs/capsules_20261128_v2')
    parser.add_argument('--output', type=Path, default=ROOT/'gesture_lab/runs/vision_acceptance_audit/raw_projection_report.json')
    args = parser.parse_args()
    result = audit(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'records': len(result['records']),
                      'front_normal_speed': [{r['number']: r['conditions'][1]} for r in result['records']]}))
