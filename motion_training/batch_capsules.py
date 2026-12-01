"""Prepare hash-bound offline motion datasets under explicit unverified GMR assumptions."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import uuid

from capsule_import import load_capsule, inspect_capsule
from capsule_to_reference import convert_capsule, PROFILE_ID
from capsule_kinematics import diagnose, render_contact_sheet, CAPTION, rotate
from motion_contract import JOINT_NAMES

ROOT = Path(__file__).resolve().parent
GROUPS = {'left_leg': tuple(JOINT_NAMES[:6]), 'right_leg': tuple(JOINT_NAMES[6:12]),
          'waist': tuple(JOINT_NAMES[12:15]), 'left_arm': tuple(JOINT_NAMES[15:22]),
          'right_arm': tuple(JOINT_NAMES[22:])}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')


def write_new(path, value):
    with Path(path).open('xb') as stream:
        stream.write(json_bytes(value))


def movement_summary(reference, trajectories, states=None):
    frames, fps = reference['frames'], reference['fps']
    positions = [frame['joint_positions'] for frame in frames]
    per_joint = {}
    for j,name in enumerate(JOINT_NAMES):
        values = [row[j] for row in positions]
        jumps = [abs(b-a) for a,b in zip(values,values[1:])]
        maximum = max(jumps)
        per_joint[name] = {'range_rad': max(values)-min(values), 'min_rad': min(values), 'max_rad': max(values),
                           'max_frame_jump_rad': maximum, 'max_speed_rad_s': maximum*fps,
                           'jump_destination_frame': jumps.index(maximum)+1}
    groups = {}
    for group,names in GROUPS.items():
        groups[group] = {'max_range_rad': max(per_joint[name]['range_rad'] for name in names),
                         'max_frame_jump_rad': max(per_joint[name]['max_frame_jump_rad'] for name in names),
                         'max_speed_rad_s': max(per_joint[name]['max_speed_rad_s'] for name in names),
                         'active_joints_above_0_1_rad': [name for name in names if per_joint[name]['range_rad']>.1]}
    events = sorted(({'joint': name, **values} for name,values in per_joint.items()),
                    key=lambda row: row['max_frame_jump_rad'], reverse=True)[:5]
    arm_geometry = {}
    for side in ('left','right'):
        height = [row[side+'_wrist_above_shoulder_m'] for row in trajectories]
        shoulder = [row[side+'_shoulder_xyz_m'] for row in trajectories]
        wrist = [row[side+'_wrist_xyz_m'] for row in trajectories]
        displacement = [[w[i]-s[i] for i in range(3)] for w,s in zip(wrist,shoulder)]
        local_displacement = None
        if states is not None:
            local_displacement = []
            for state,delta in zip(states,displacement):
                q = state['bodies']['torso_link']['quaternion_wxyz']
                local_displacement.append(rotate([q[0],-q[1],-q[2],-q[3]],delta))
        arm_geometry[side] = {'wrist_relative_shoulder_xyz_range_m': [max(p[j] for p in displacement)-min(p[j] for p in displacement) for j in range(3)],
                              'height_min_m': min(height), 'height_max_m': max(height),
                              'fraction_wrist_above_shoulder': sum(x>.05 for x in height)/len(height)}
        if local_displacement is not None:
            active = [p for p in local_displacement if abs(p[2])<.15 and p[0]>.1]
            arm_geometry[side]['torso_relative_active_y_range_m'] = [min(p[1] for p in active),max(p[1] for p in active)] if active else None
            baseline = sum(p[1] for p in active[:10])/len(active[:10]) if active else None
            arm_geometry[side]['torso_active_y_baseline_m'] = baseline
            arm_geometry[side]['torso_active_y_excursion_from_first_10_m'] = ([min(p[1] for p in active)-baseline,max(p[1] for p in active)-baseline]
                if active else None)
    left_range, right_range = groups['left_arm']['max_range_rad'], groups['right_arm']['max_range_rad']
    joint_dominant = ('bilateral' if min(left_range,right_range)>.4*max(left_range,right_range)
                else 'left_arm' if left_range>right_range else 'right_arm')
    left_motion = math.hypot(*arm_geometry['left']['wrist_relative_shoulder_xyz_range_m'])
    right_motion = math.hypot(*arm_geometry['right']['wrist_relative_shoulder_xyz_range_m'])
    dominant = ('minimal_wrist_translation' if max(left_motion,right_motion)<.02 else
                'bilateral' if min(left_motion,right_motion)>.4*max(left_motion,right_motion)
                else 'left_arm' if left_motion>right_motion else 'right_arm')
    crossed = any(row['left_minus_right_wrist_torso_y_m']<0 for row in trajectories)
    both_high = sum(row['left_wrist_above_shoulder_m']>.05 and row['right_wrist_above_shoulder_m']>.05 for row in trajectories)/len(trajectories)
    # These are geometric observations, not a mapping inferred from archive numbers.
    hypotheses = []
    if both_high>.10 and crossed:
        hypotheses.append({'intent': 'WORK_COMPLETE', 'confidence': 'low',
                           'basis': 'Both wrists raised and lateral wrist order reverses; exact supplied sign remains unverified'})
    elif both_high>.10:
        hypotheses.extend({'intent': intent, 'confidence': 'low', 'basis': 'Bilateral raised-arm motion; crossing, palm direction and precise temporal pattern remain unresolved'}
                          for intent in ('EMERGENCY_STOP','WORK_COMPLETE'))
    elif dominant in ('left_arm','right_arm'):
        geometry = arm_geometry[dominant.split('_')[0]]
        yrange = geometry.get('torso_active_y_excursion_from_first_10_m')
        if geometry['height_max_m']>.2 and geometry['fraction_wrist_above_shoulder']>.10:
            hypotheses.append({'intent':'HOIST_UP','confidence':'low','basis':'Single wrist rises above shoulder; circular/hand component of hoist signal unverified'})
        elif yrange and yrange[1]>.15 and yrange[1]>1.3*abs(yrange[0]):
            hypotheses.append({'intent':'MOVE_LEFT','confidence':'low','basis':'Raised wrist sweeps toward assumed torso +Y (signaller left); crane/world direction and palm unverified'})
        elif yrange and yrange[0]<-.15 and abs(yrange[0])>1.3*abs(yrange[1]):
            hypotheses.append({'intent':'MOVE_RIGHT','confidence':'low','basis':'Raised wrist sweeps toward assumed torso -Y (signaller right); crane/world direction and palm unverified'})
        elif geometry['height_max_m']<.1 and geometry['wrist_relative_shoulder_xyz_range_m'][2]>.25:
            hypotheses.extend({'intent':intent,'confidence':'low','basis':'One arm extends near shoulder height and lowers; repetition/palm distinguishes lowering from stopping and is unresolved'}
                              for intent in ('HOIST_DOWN','STOP'))
    return {'assumed_profile': PROFILE_ID, 'units_conditional': 'rad / m / s',
            'joint_groups': groups, 'largest_frame_jumps': events, 'joint_metrics': per_joint,
            'arm_geometry': arm_geometry, 'dominant_motion_group': dominant, 'dominant_joint_variation_group': joint_dominant,
            'both_wrists_raised_fraction': both_high, 'wrist_lateral_order_reversed': crossed,
            'tentative_signal_hypotheses': hypotheses, 'signal_intent': 'unassigned',
            'signal_label_confirmed': False, 'source_numbers_modified': False,
            'note': 'Hypotheses are based on motion, never recording numbers. Empty hypotheses mean insufficient geometric evidence; amplitude alone cannot distinguish a crane signal.'}


def process_capsules(input_dir, output_dir, *, assumed_profile, acknowledge_unverified_source=False, preview_index=None):
    if assumed_profile != PROFILE_ID or acknowledge_unverified_source is not True:
        raise ValueError('Explicit GMR profile and unverified-source acknowledgement are required')
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError('Output must not be inside the source motion directory')
    if output_dir.exists():
        raise ValueError('Output exists; use a new versioned directory')
    archives = sorted(input_dir.glob('*.zip'))
    if not archives or len(archives)>100:
        raise ValueError('Expected 1..100 motion capsules')
    runs_root = (ROOT/'runs').resolve()
    if preview_index is not None and not output_dir.is_relative_to(runs_root):
        raise ValueError('Published previews must be inside motion_training/runs')
    output_dir.mkdir(parents=True)
    catalog = {'format': 'g1_conditional_capsule_dataset/v1', 'profile': PROFILE_ID,
               'source_mapping_verified': False, 'training_performed': False, 'robot_execution_allowed': False,
               'input_directory': str(input_dir), 'clips': [], 'errors': []}
    previews = {}
    for source in archives:
        folder = output_dir/source.stem
        try:
            recording = load_capsule(source)
            source_report = inspect_capsule(source)
            reference, interpretation = convert_capsule(source, profile=assumed_profile, acknowledge_unverified_source=True)
            kinematics, trajectory, states, model = diagnose(source, assumed_profile=assumed_profile)
            digest = recording['provenance']['archive_sha256']
            if any(value != digest for value in (source_report['provenance']['archive_sha256'],
                interpretation['source_provenance']['archive_sha256'], kinematics['source']['archive_sha256'])):
                raise ValueError('Source changed during conversion')
            if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
                raise ValueError('Source changed before output publication')
            summary = movement_summary(reference, trajectory, states)
            frame_bytes = json_bytes(recording['arrays'])
            folder.mkdir()
            write_new(folder/'source.json', source_report)
            write_new(folder/'candidate_reference.json', reference)
            write_new(folder/'interpretation.json', interpretation)
            write_new(folder/'quality.json', interpretation['quality'])
            write_new(folder/'kinematics.json', kinematics)
            write_new(folder/'movement_summary.json', summary)
            write_new(folder/'wrist_trajectories.json', trajectory)
            preview = {'format': 'g1_conditional_fk_preview/v1', 'caption': CAPTION,
                'assumed_profile': PROFILE_ID, 'profile_applies_to_recording': 'unconfirmed',
                'archive_sha256': digest, 'model_sha256': model['sha256'],
                'fps': recording['fps'], 'frame_count': recording['frame_count'],
                'body_names': [body['name'] for body in model['bodies']],
                'edges': [[body['parent'],body['name']] for body in model['bodies'] if body['parent'] is not None],
                'frames': [{name: body['position'] for name,body in state['bodies'].items()} for state in states],
                'units_assumed': 'm', 'coordinates_assumed': 'right_handed_z_up_x_forward',
                'training_performed': False, 'robot_execution_allowed': False}
            write_new(folder/'body_preview.json', preview)
            render_contact_sheet(states, model, recording['fps'], folder/'contact_sheet.png')
            reference_hash = hashlib.sha256((folder/'candidate_reference.json').read_bytes()).hexdigest()
            if reference_hash != interpretation['reference_sha256']:
                raise ValueError('Saved reference hash differs from interpretation record')
            catalog['clips'].append({'id': source.stem, 'title': recording['title'], 'capsule_id': recording['capsule_id'],
                'archive_sha256': digest, 'source_motion_sha256': recording['provenance']['motion_sha256'],
                'source_numeric_arrays_sha256': hashlib.sha256(frame_bytes).hexdigest(),
                'reference_sha256': reference_hash, 'fps': recording['fps'], 'frame_count': recording['frame_count'],
                'duration_seconds': recording['duration_seconds'],
                'candidate_reference': str((folder/'candidate_reference.json').relative_to(output_dir)).replace('\\','/'),
                'body_preview': str((folder/'body_preview.json').relative_to(output_dir)).replace('\\','/'),
                'signal_intent': 'unassigned', 'tentative_signal_hypotheses': summary['tentative_signal_hypotheses'],
                'dominant_motion_group': summary['dominant_motion_group'],
                'dominant_joint_variation_group': summary['dominant_joint_variation_group'],
                'joint_groups': summary['joint_groups'], 'largest_frame_jumps': summary['largest_frame_jumps'],
                'quality_metrics': interpretation['quality']['metrics'],
                'source_model_joint_limits': interpretation['source_model_joint_limits'],
                'training_ready': False, 'robot_execution_allowed': False})
            if preview_index is not None:
                previews[source.stem] = {'archive_sha256': digest, 'path': (folder/'body_preview.json').relative_to(runs_root).as_posix()}
        except (OSError, ValueError) as error:
            catalog['errors'].append({'file': source.name, 'error': str(error)})
    catalog.update(passed=not catalog['errors'], clip_count=len(catalog['clips']),
                   total_frames=sum(clip['frame_count'] for clip in catalog['clips']),
                   total_sample_span_seconds=sum(clip['duration_seconds'] for clip in catalog['clips']))
    write_new(output_dir/'catalog.json', catalog)
    if preview_index is not None:
        index = Path(preview_index)
        index.parent.mkdir(parents=True, exist_ok=True)
        temporary = index.with_name(index.name+'.'+uuid.uuid4().hex+'.tmp')
        write_new(temporary, {'version': 1, 'previews': previews})
        temporary.replace(index)
    return catalog


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assumed-profile', required=True, choices=[PROFILE_ID])
    parser.add_argument('--acknowledge-unverified-source', action='store_true')
    parser.add_argument('--preview-index', type=Path)
    args = parser.parse_args()
    result = process_capsules(args.input, args.output, assumed_profile=args.assumed_profile,
        acknowledge_unverified_source=args.acknowledge_unverified_source, preview_index=args.preview_index)
    print(json.dumps({key: result[key] for key in ('passed','clip_count','total_frames','total_sample_span_seconds','errors')}))
    raise SystemExit(0 if result['passed'] else 1)
