"""Explicit, conditional interpretation of a supplied G1 numeric capsule.

This is format interpretation, not retargeting, training, or robot playback.
The supplied exporter is unconfirmed. The caller must explicitly acknowledge
the GMR ordering/unit hypotheses. Source numbers are never clipped/resampled.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from capsule_import import load_capsule
from motion_contract import (FORMAT, ROBOT, UNITS, COORDINATES, JOINT_NAMES,
                             validate_motion, quality_report)

ROOT = Path(__file__).resolve().parent
PROFILE_ID = 'gmr_g1_29dof_xyzw'
COMMIT = '25f56db79ac411258b377b6d4ccba0c8ff3372ac'
REFERENCE = ROOT / 'reference/gmr'
ASSUMPTIONS = {
    'producer': 'Supplied exporter follows the pinned GMR unitree_g1 layout; not verified',
    'joint_order': 'Pinned GMR g1_mocap_29dof.xml worldbody joint order',
    'joint_angles': 'Radians; absolute model joint angles, not controller offsets',
    'root_position': 'Metres in a right-handed Z-up, X-forward world',
    'root_rotation': 'Quaternion XYZW',
    'sample_time': 'Uniform samples at payload fps; no independent capture timestamp verification',
}


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _profile_check(profile):
    if profile != PROFILE_ID:
        raise ValueError('Unsupported interpretation profile')
    sources_path = REFERENCE / 'sources.json'
    sources = json.loads(sources_path.read_text(encoding='utf-8'))
    if sources.get('commit') != COMMIT or sources.get('repository') != 'https://github.com/YanjieZe/GMR':
        raise ValueError('Pinned source revision differs')
    checked = []
    for entry in sources['files']:
        file = REFERENCE / entry['file']
        if file.resolve().parent != REFERENCE.resolve():
            raise ValueError('Invalid reference file path')
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != entry['sha256']:
            raise ValueError('Reference file hash mismatch: ' + entry['file'])
        checked.append({'file': entry['file'], 'sha256': digest, 'url': entry['url']})
    profile_path = REFERENCE / (PROFILE_ID + '.profile.json')
    raw = profile_path.read_bytes()
    definition = json.loads(raw)
    if (definition.get('id') != PROFILE_ID or definition.get('selection_mode') != 'explicit_only'
            or definition.get('commit') != COMMIT or definition.get('root_quaternion_order') != 'xyzw'
            or definition.get('joint_position_unit') != 'rad'
            or tuple(definition.get('joint_names', [])) != JOINT_NAMES):
        raise ValueError('Profile semantic definition differs')
    model = ET.parse(REFERENCE / 'g1_mocap_29dof.xml').getroot()
    joints = model.findall('.//worldbody//joint')
    if (model.find('compiler').get('angle') != 'radian'
            or tuple(joint.get('name') for joint in joints) != JOINT_NAMES):
        raise ValueError('Pinned model joint ordering differs from the G1 reference contract')
    limits = {joint.get('name'): [float(v) for v in joint.get('range').split()] for joint in joints}
    return {'id': PROFILE_ID, 'commit': COMMIT,
            'profile_sha256': hashlib.sha256(raw).hexdigest(),
            'sources_manifest_sha256': hashlib.sha256(sources_path.read_bytes()).hexdigest(),
            'verified_reference_files': checked, 'joint_names': list(JOINT_NAMES),
            'authored_model_limits_rad': limits}


def _limit_review(frames, limits):
    violations = []
    for j, name in enumerate(JOINT_NAMES):
        low, high = limits[name]
        bad = [(i, f['joint_positions'][j]) for i, f in enumerate(frames)
               if not low - 1e-6 <= f['joint_positions'][j] <= high + 1e-6]
        if bad:
            violations.append({'joint': name, 'frames_outside_limit': len(bad),
                'first_frame': bad[0][0], 'minimum': min(v for _, v in bad),
                'maximum': max(v for _, v in bad), 'limits_rad': [low, high]})
    return {'scope': 'Pinned GMR model under assumed ordering, not actual robot or dynamic feasibility',
            'passed': not violations, 'joints_outside_limit': len(violations),
            'frame_joint_violations': sum(v['frames_outside_limit'] for v in violations),
            'violations': violations, 'clipping_applied': False}


def convert_capsule(path, *, profile, acknowledge_unverified_source=False, source_kind='user_recording'):
    """Return ``(g1_reference, report)`` without writing or starting any device.

    ``acknowledge_unverified_source=True`` acknowledges a hypothesis, not the
    truth of a source mapping. Use ``source_kind='synthetic_fixture'`` for tests.
    """
    if profile != PROFILE_ID:
        raise ValueError('Choose the explicit gmr_g1_29dof_xyzw profile')
    if acknowledge_unverified_source is not True:
        raise ValueError('Unverified source interpretation requires explicit acknowledgement')
    if source_kind not in ('user_recording', 'synthetic_fixture'):
        raise ValueError('Source kind must identify user recording or synthetic fixture')
    checked = _profile_check(profile)
    recording = load_capsule(path)
    fps = recording['fps']
    if (type(fps) not in (int, float) or not math.isfinite(fps)
            or not 1 <= fps <= 240 or int(fps) != fps):
        raise ValueError('The reference contract requires integer fps; no implicit resampling is performed')
    arrays = recording['arrays']
    count = recording['frame_count']
    if (type(count) is not int or not 3 <= count <= 72000
            or set(arrays) != {'root_pos', 'root_rot', 'dof_pos'}
            or any(len(arrays[key]) != count for key in arrays)):
        raise ValueError('Recording dimensions disagree')
    frames = [{'root_position': list(arrays['root_pos'][i]),
               'root_quaternion_xyzw': list(arrays['root_rot'][i]),
               'joint_positions': list(arrays['dof_pos'][i])} for i in range(count)]
    reference = validate_motion({'format': FORMAT, 'robot': ROBOT, 'fps': int(fps),
        'units': deepcopy(UNITS), 'coordinates': COORDINATES,
        'joint_reference': 'absolute_model_angle', 'joint_names': list(checked['joint_names']),
        'source': {'capture': 'capsule=' + recording['capsule_id'] + ';sha256=' + recording['provenance']['archive_sha256'],
                   'retarget_method': 'Provided robot-space recording; conditional GMR layout interpretation, no new retarget',
                   'synthetic': source_kind == 'synthetic_fixture'},
        'frames': frames})
    quality = quality_report(reference)
    digest = hashlib.sha256(_json_bytes(reference)).hexdigest()
    report = {'format': 'g1_capsule_interpretation/v1', 'format_conversion_completed': True,
        'status': 'converted_under_explicit_unverified_assumptions',
        'interpretation_profile': checked, 'assumptions': deepcopy(ASSUMPTIONS),
        'acknowledge_unverified_source': True, 'source_mapping_verified': False,
        'source_kind': source_kind, 'source_provenance': deepcopy(recording['provenance']),
        'source_capsule_id': recording['capsule_id'], 'source_title': recording['title'],
        'source_metadata': deepcopy(recording['metadata']),
        'source_start_seconds': recording['metadata']['result']['start_seconds'],
        'reference_sha256': digest, 'frame_count': len(frames), 'fps': fps,
        'duration_seconds': (len(frames)-1)/fps,
        'preservation': {'frame_count': True, 'fps': True, 'source_values': True,
                         'resampling_applied': False, 'joint_clipping_applied': False,
                         'quaternion_normalization_applied': False},
        'quality': quality, 'source_model_joint_limits': _limit_review(frames, checked['authored_model_limits_rad']),
        'retargeting_performed': False, 'training_performed': False,
        'training_ready': False, 'physical_feasibility_verified': False,
        'robot_execution_allowed': False,
        'unresolved': ['Exporter mapping and coordinate/unit assumptions',
                       'Meaning of the numbered recording and crane-sign assignment',
                       'Contact, self-collision, dynamic tracking, and trained policy validation']}
    return reference, report


def write_conversion(capsule, reference_path, report_path, **options):
    paths = [Path(p).resolve() for p in (capsule, reference_path, report_path)]
    if len(set(paths)) != len(paths):
        raise ValueError('Source, reference and interpretation report paths must differ')
    if any(path.exists() for path in paths[1:]):
        raise ValueError('Output already exists; choose a new output path')
    reference, report = convert_capsule(paths[0], **options)
    for path in paths[1:]:
        path.parent.mkdir(parents=True, exist_ok=True)
    with paths[1].open('xb') as stream:
        stream.write(_json_bytes(reference))
    with paths[2].open('xb') as stream:
        stream.write(_json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capsule', type=Path)
    parser.add_argument('--profile', choices=[PROFILE_ID], required=True)
    parser.add_argument('--acknowledge-unverified-source', action='store_true',
                        help='Explicit hypothesis for offline review; does not verify producer or permit robot control')
    parser.add_argument('--source-kind', choices=['user_recording', 'synthetic_fixture'], default='user_recording')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = write_conversion(args.capsule, args.reference, args.report, profile=args.profile,
            acknowledge_unverified_source=args.acknowledge_unverified_source, source_kind=args.source_kind)
    except (ValueError, OSError) as error:
        parser.exit(1, str(error) + '\n')
    print(json.dumps({'converted': True, 'frames': report['frame_count'], 'fps': report['fps'],
                      'source_mapping_verified': False, 'training_ready': False, 'robot_execution_allowed': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
