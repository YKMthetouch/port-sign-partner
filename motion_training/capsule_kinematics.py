"""Conditional geometric preview of a raw capsule under an explicit GMR layout.

Pure forward kinematics: no dynamics, meshes, collision, SDK, or robot sends.
The supplied file's exporter/units/axis conventions remain unconfirmed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from capsule_import import load_capsule
from motion_contract import JOINT_NAMES

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT/'reference/gmr'
PROFILE = 'gmr_g1_29dof_xyzw'
CAPTION = 'Assumed GMR layout - kinematic preview, not validated robot motion'


def vector(text, count, default):
    result = [float(x) for x in text.split()] if text is not None else list(default)
    if len(result) != count or not all(math.isfinite(x) for x in result):
        raise ValueError('Invalid model vector')
    return result


def unit(q):
    size = math.hypot(*q)
    if not math.isfinite(size) or size < 1e-10:
        raise ValueError('Invalid rotation/axis magnitude')
    return [x/size for x in q]


def multiply(a, b):
    w,x,y,z = a; v,i,j,k = b
    return [w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v]


def rotate(q, point):
    return multiply(multiply(q, [0, *point]), [q[0], -q[1], -q[2], -q[3]])[1:]


def add(a, b): return [x+y for x,y in zip(a,b)]
def subtract(a, b): return [x-y for x,y in zip(a,b)]


def parse_model(raw, *, expected_names=None):
    if len(raw) > 2*1024*1024 or b'<!DOCTYPE' in raw or b'<!ENTITY' in raw:
        raise ValueError('Unsupported XML declaration/size')
    document = ET.fromstring(raw)
    if document.find('compiler') is None or document.find('compiler').get('angle') != 'radian':
        raise ValueError('Model must explicitly use radians')
    roots = list(document.find('worldbody').findall('body'))
    if len(roots) != 1 or roots[0].find('freejoint') is None:
        raise ValueError('Expected one free root body')
    bodies = []
    names = []
    for body in roots[0].iter('body'):
        name = body.get('name')
        if not name or name in [row['name'] for row in bodies]:
            raise ValueError('Missing/duplicate body name')
        if any(key in body.attrib for key in ('euler', 'axisangle', 'xyaxes', 'zaxis')):
            raise ValueError('Only explicit quaternion body transforms are supported')
        parent = next((other['name'] for other in bodies if body in list(other['element'])), None)
        joints = []
        for joint in body.findall('joint'):
            if joint.get('type', 'hinge') != 'hinge':
                raise ValueError('Only hinge joints are supported')
            jname = joint.get('name')
            if not jname or jname in names:
                raise ValueError('Missing/duplicate joint name')
            names.append(jname)
            joints.append({'name': jname, 'axis': unit(vector(joint.get('axis'), 3, [0,0,1])),
                           'pos': vector(joint.get('pos'), 3, [0,0,0]), 'ref': float(joint.get('ref', '0'))})
        bodies.append({'name': name, 'parent': parent, 'element': body,
                       'pos': vector(body.get('pos'), 3, [0,0,0]),
                       'quat': unit(vector(body.get('quat'), 4, [1,0,0,0])), 'joints': joints})
    if expected_names is not None and tuple(names) != tuple(expected_names):
        raise ValueError('XML joint order differs from the selected profile')
    for body in bodies: body.pop('element')
    return {'bodies': bodies, 'joint_names': names, 'sha256': hashlib.sha256(raw).hexdigest()}


def pinned_model():
    path = REFERENCE/'g1_mocap_29dof.xml'
    manifest = json.loads((REFERENCE/'sources.json').read_text(encoding='utf-8'))
    expected = next(item['sha256'] for item in manifest['files'] if item['file'] == path.name)
    model = parse_model(path.read_bytes(), expected_names=JOINT_NAMES)
    if model['sha256'] != expected:
        raise ValueError('Pinned GMR model hash mismatch')
    model['source_commit'] = manifest['commit']
    return model


def forward(model, root_position, root_xyzw, joint_positions):
    if len(root_position) != 3 or len(root_xyzw) != 4 or len(joint_positions) != len(model['joint_names']):
        raise ValueError('Wrong kinematic input dimensions')
    if not all(type(x) in (float,int) and math.isfinite(x) for x in [*root_position,*root_xyzw,*joint_positions]):
        raise ValueError('Non-finite kinematic input')
    if abs(math.hypot(*root_xyzw)-1) > .002:
        raise ValueError('Root quaternion is not near unit length')
    root_q = unit([root_xyzw[3], *root_xyzw[:3]])
    values = dict(zip(model['joint_names'], joint_positions))
    states, anchors = {}, {}
    for body in model['bodies']:
        if body['parent'] is None:
            # Free-joint qpos is absolute world pose, replacing XML default pose.
            position, orientation = list(root_position), root_q
        else:
            parent = states[body['parent']]
            position = add(parent['position'], rotate(parent['quaternion_wxyz'], body['pos']))
            orientation = unit(multiply(parent['quaternion_wxyz'], body['quat']))
        for joint in body['joints']:
            anchor = add(position, rotate(orientation, joint['pos']))
            anchors[joint['name']] = anchor
            angle = values[joint['name']] - joint['ref']
            rotation = [math.cos(angle/2), *[math.sin(angle/2)*x for x in joint['axis']]]
            orientation = unit(multiply(orientation, rotation))
            position = subtract(anchor, rotate(orientation, joint['pos']))
        states[body['name']] = {'position': position, 'quaternion_wxyz': orientation}
    return {'bodies': states, 'joint_anchors': anchors}


def diagnose(capsule_path, *, assumed_profile=None):
    if assumed_profile != PROFILE:
        raise ValueError('Explicit --assumed-profile gmr_g1_29dof_xyzw is required')
    recording = load_capsule(capsule_path)
    model = pinned_model()
    arrays = recording['arrays']
    trajectories, sampled, all_states = [], [], []
    sample_indices = sorted(set(range(0, recording['frame_count'], 100)) | {recording['frame_count']-1})
    for index, (root, rotation, joints) in enumerate(zip(arrays['root_pos'], arrays['root_rot'], arrays['dof_pos'])):
        state = forward(model, root, rotation, joints)
        all_states.append(state)
        row = {'frame': index, 'time_s': index/recording['fps']}
        for side in ('left','right'):
            shoulder = state['bodies'][side+'_shoulder_pitch_link']['position']
            wrist = state['bodies'][side+'_wrist_yaw_link']['position']
            row[side+'_shoulder_xyz_m'] = shoulder
            row[side+'_wrist_xyz_m'] = wrist
            row[side+'_wrist_above_shoulder_m'] = wrist[2]-shoulder[2]
        row['wrist_separation_m'] = math.dist(row['left_wrist_xyz_m'], row['right_wrist_xyz_m'])
        torso = state['bodies']['torso_link']
        inverse = [torso['quaternion_wxyz'][0], *[-x for x in torso['quaternion_wxyz'][1:]]]
        left_local = rotate(inverse, subtract(row['left_wrist_xyz_m'], torso['position']))
        right_local = rotate(inverse, subtract(row['right_wrist_xyz_m'], torso['position']))
        row['left_minus_right_wrist_torso_y_m'] = left_local[1]-right_local[1]
        trajectories.append(row)
        if index in sample_indices:
            sampled.append({'frame': index, 'time_s': row['time_s'], **state})
    summary = {}
    for side in ('left','right'):
        heights = [row[side+'_wrist_above_shoulder_m'] for row in trajectories]
        summary[side+'_wrist_above_shoulder_m'] = {'min': min(heights), 'max': max(heights),
            'fraction_above': sum(h>.05 for h in heights)/len(heights)}
    summary['min_wrist_separation_m'] = min(row['wrist_separation_m'] for row in trajectories)
    summary['fraction_reversed_wrist_lateral_order'] = sum(row['left_minus_right_wrist_torso_y_m'] < 0 for row in trajectories)/len(trajectories)
    summary['root_travel_from_first_m'] = max(math.dist(arrays['root_pos'][0], row) for row in arrays['root_pos'])
    raised = [row['time_s'] for row in trajectories if row['left_wrist_above_shoulder_m'] > .05
              and row['right_wrist_above_shoulder_m'] > .05]
    summary['both_wrists_above_shoulders_interval_s'] = [min(raised),max(raised)] if raised else None
    report = {'caption': CAPTION, 'passed': True, 'assumed_profile': PROFILE,
              'profile_applies_to_recording': 'unconfirmed', 'source': recording['provenance'],
              'model_sha256': model['sha256'], 'model_commit': model['source_commit'],
              'frame_count': recording['frame_count'], 'fps': recording['fps'],
              'duration_seconds': recording['duration_seconds'], 'joint_order_checked_against_profile': True,
              'summary': summary, 'sampled_frames': sampled,
              'signal_intent': 'unassigned', 'classification_status': 'visual_observation_only',
              'tentative_observation': {
                  'both_wrists_raised_during_capture': bool(raised),
                  'both_wrists_below_shoulders_at_start_and_end': all(
                      trajectories[i][side+'_wrist_above_shoulder_m'] < 0 for i in (0,-1) for side in ('left','right')),
                  'wrist_lateral_order_reversed': summary['fraction_reversed_wrist_lateral_order'] > 0,
                  'signal_inference': 'Unassigned; these geometric observations do not uniquely identify a crane signal'},
              'training_performed': False, 'collision_checked': False, 'dynamics_checked': False,
              'robot_execution_allowed': False, 'raw_samples_modified': False,
              'limitations': ['Exporter, units, root quaternion order, axes and joint order of supplied capture remain unconfirmed',
                              'Body-origin sticks do not show physical mesh or collisions',
                              'Geometric preview does not establish balance, controller feasibility or safe robot execution']}
    return report, trajectories, all_states, model


def render_contact_sheet(states, model, fps, output):
    from PIL import Image, ImageDraw, ImageFont
    # A labelled geometric schematic, with identical scaling in every panel.
    width, height = 2000, 1050
    image = Image.new('RGB', (width,height), '#14212b')
    draw = ImageDraw.Draw(image)
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 22)
    small = ImageFont.truetype(str(font_path), 17)
    title = ImageFont.truetype(str(font_path), 30)
    draw.text((24,16), CAPTION, fill='#ffffff', font=title)
    draw.text((24,57), 'Frame data unchanged | +Z up, +X forward, +Y robot left (assumed) | No dynamics or robot connection', fill='#f9c976', font=small)
    indices = [round(i*(len(states)-1)/7) for i in range(8)]
    sample_points = [body['position'] for index in indices for body in states[index]['bodies'].values()]
    low_z, high_z = min(p[2] for p in sample_points)-.08, max(p[2] for p in sample_points)+.08
    extent = max(1.6, high_z-low_z)
    horizontal_bounds = {axis: (min(p[axis] for p in sample_points)-.06, max(p[axis] for p in sample_points)+.06) for axis in (0,1)}
    horizontal_centers = {axis: (bounds[0]+bounds[1])/2 for axis,bounds in horizontal_bounds.items()}
    scale = min(320/extent, *[220/(bounds[1]-bounds[0]) for bounds in horizontal_bounds.values()])
    for col,index in enumerate(indices):
        for row, axis in enumerate((1,0)):
            x0, y0 = col*250, 100+row*460
            center = x0+125
            def project(point):
                return center+(point[axis]-horizontal_centers[axis])*scale, y0+375-(point[2]-low_z)*scale
            label = 'Front Y-Z' if axis == 1 else 'Side X-Z'
            draw.text((x0+16,y0), f'{index/fps:.2f} s | #{index}', fill='#ffffff', font=font)
            draw.text((x0+16,y0+30), label, fill='#9eb8cc', font=small)
            ground = project([0,0,0])[1]
            draw.line((x0+8,ground,x0+242,ground), fill='#53697a', width=1)
            for body in model['bodies']:
                if body['parent'] is None: continue
                a = project(states[index]['bodies'][body['parent']]['position'])
                b = project(states[index]['bodies'][body['name']]['position'])
                color = '#57d6c8' if body['name'].startswith('left') else '#ff9c7a' if body['name'].startswith('right') else '#d5dfeb'
                draw.line((*a,*b), fill=color, width=3)
                draw.ellipse((b[0]-2,b[1]-2,b[0]+2,b[1]+2), fill=color)
            for side,color in (('left','#57d6c8'),('right','#ff9c7a')):
                p = project(states[index]['bodies'][side+'_wrist_yaw_link']['position'])
                draw.ellipse((p[0]-5,p[1]-5,p[0]+5,p[1]+5), fill=color)
    draw.text((24,1008), 'Teal: robot left | Coral: robot right | Wrist markers are body origins; fingers and mesh shapes are not represented.', fill='#c3d3df', font=small)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capsule', type=Path)
    parser.add_argument('--assumed-profile', required=True, choices=[PROFILE])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report, trajectories, states, model = diagnose(args.capsule, assumed_profile=args.assumed_profile)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'kinematics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (args.output/'wrist_trajectories.json').write_text(json.dumps(trajectories, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    preview = {'format': 'g1_conditional_fk_preview/v1', 'caption': CAPTION,
               'assumed_profile': PROFILE, 'profile_applies_to_recording': 'unconfirmed',
               'archive_sha256': report['source']['archive_sha256'], 'model_sha256': report['model_sha256'],
               'fps': report['fps'], 'frame_count': report['frame_count'],
               'body_names': [body['name'] for body in model['bodies']],
               'edges': [[body['parent'],body['name']] for body in model['bodies'] if body['parent'] is not None],
               'frames': [{name: body['position'] for name, body in state['bodies'].items()} for state in states],
               'units_assumed': 'm', 'coordinates_assumed': 'right_handed_z_up_x_forward',
               'training_performed': False, 'robot_execution_allowed': False}
    (args.output/'body_preview.json').write_text(json.dumps(preview, separators=(',',':'), allow_nan=False)+'\n', encoding='utf-8')
    with (args.output/'wrist_trajectories.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['frame','time_s','left_wrist_above_shoulder_m','right_wrist_above_shoulder_m',
                  'wrist_separation_m','left_minus_right_wrist_torso_y_m']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(trajectories)
    render_contact_sheet(states, model, report['fps'], args.output/'contact_sheet.png')
    print(json.dumps({'passed': True, 'frame_count': report['frame_count'], 'summary': report['summary']}))


if __name__ == '__main__': main()
