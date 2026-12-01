"""Additional rubber-hand geometry screen of unchanged frozen learned targets.

The official 29-DOF file disables its two rubber-hand visual meshes. This
probe enables those convex meshes for contact, without adding mass or changing
any original file, artifact, policy, target, joint, or existing collision mask.
It is not a Dex3/Inspire model and not a real-robot balance simulation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from arms_model import ROOT, MODEL_PATH, build_model, named_indices
from arms_env import G1ArmsEnv
from arms_replay import DOMAINS, replay_episode, validate_command_rows
from arms_evaluation import digest, targets_digest

HAND_MESHES = ('left_rubber_hand', 'right_rubber_hand')


def make_probe_model(output, source=MODEL_PATH):
    source = Path(source).resolve()
    tree = ET.fromstring(source.read_bytes())
    compiler = tree.find('compiler')
    compiler.set('meshdir', str((source.parent / compiler.get('meshdir', '')).resolve()))
    changes = []
    for mesh in HAND_MESHES:
        matches = tree.findall(f'.//worldbody//geom[@mesh="{mesh}"]')
        if len(matches) != 1:
            raise ValueError('Expected one rubber-hand visual geometry per side')
        geom = matches[0]
        if (geom.get('contype'), geom.get('conaffinity')) != ('0', '0'):
            raise ValueError('Source hand collision configuration differs from reviewed model')
        changes.append({'mesh': mesh, 'old_masks': [0, 0], 'new_masks': [1, 1]})
        geom.set('contype', '1'); geom.set('conaffinity', '1')
    raw = ET.tostring(tree, encoding='utf-8')
    output = Path(output)
    with output.open('xb') as stream:
        stream.write(raw)
    original, original_meta, _ = build_model(source)
    probe, probe_meta, _ = build_model(output)
    invariant_fields = ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                        'jnt_range', 'jnt_axis', 'actuator_ctrlrange', 'geom_pos',
                        'geom_quat', 'geom_size', 'geom_dataid')
    unchanged = {name: bool(np.array_equal(getattr(original, name), getattr(probe, name)))
                 for name in invariant_fields}
    if not all(unchanged.values()):
        raise ValueError('Probe unexpectedly changed inertial, joint, or geometry data')
    masks_changed = np.flatnonzero((original.geom_contype != probe.geom_contype) |
                                  (original.geom_conaffinity != probe.geom_conaffinity)).tolist()
    if len(masks_changed) != 2:
        raise ValueError('Exactly two geometry masks must change')
    inventory = []
    for gid in masks_changed:
        mid = int(probe.geom_dataid[gid]); bid = int(probe.geom_bodyid[gid])
        vertices = probe.mesh_vert[probe.mesh_vertadr[mid]:probe.mesh_vertadr[mid] + probe.mesh_vertnum[mid]]
        inventory.append({'geom_id': gid, 'mesh': probe.mesh(mid).name,
                          'body': probe.body(bid).name,
                          'compiled_mesh_axis_extent_m': np.ptp(vertices, axis=0).tolist(),
                          'body_mass_kg': float(probe.body_mass[bid]),
                          'parent_body': probe.body(int(probe.body_parentid[bid])).name})
    metadata = {'source_model_path': str(source.relative_to(ROOT)),
                'source_model_sha256': digest(source), 'probe_model_sha256': hashlib.sha256(raw).hexdigest(),
                'original_fixed_model': original_meta, 'probe_fixed_model': probe_meta,
                'changes': changes, 'invariants_unchanged': unchanged,
                'changed_geom_ids': masks_changed, 'hand_geometry': inventory,
                'total_mass_kg_before': float(original.body_mass.sum()),
                'total_mass_kg_after': float(probe.body_mass.sum()),
                'additional_mass_kg': 0., 'mesh_contact_interpretation': 'MuJoCo convex hulls of official rubber-hand visual meshes'}
    return probe, metadata


def pose_contacts(model, rows):
    data = mujoco.MjData(model)
    _, qids, _, _ = named_indices(model)
    pairs = {}; frame_rows = []
    for frame, q in enumerate(rows):
        data.qpos[qids] = q
        mujoco.mj_forward(model, data)
        contact_count = 0; depth = 0.
        for contact in data.contact[:data.ncon]:
            gids = (int(contact.geom1), int(contact.geom2))
            meshes = [model.mesh(int(model.geom_dataid[g])).name
                      if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None for g in gids]
            bodies = [model.body(int(model.geom_bodyid[g])).name for g in gids]
            key = ' / '.join(sorted(bodies))
            pair = pairs.setdefault(key, {'bodies': sorted(bodies), 'hand_involved': any(m in HAND_MESHES for m in meshes),
                                          'first_frame': frame, 'last_frame': frame, 'contact_instances': 0, 'maximum_penetration_m': 0.})
            pair['last_frame'] = frame; pair['contact_instances'] += 1
            pair['maximum_penetration_m'] = max(pair['maximum_penetration_m'], -float(contact.dist))
            contact_count += 1; depth = max(depth, -float(contact.dist))
        if contact_count:
            frame_rows.append([frame, contact_count, depth])
    return {'frames_scanned': len(rows), 'contact_frames': len(frame_rows),
            'maximum_penetration_m': max((row[2] for row in frame_rows), default=0.),
            'pairs': list(pairs.values())}, np.asarray(frame_rows).reshape((-1, 3))


def run_probe(dataset, run, output, *, all_domains=False):
    dataset, run, output = Path(dataset), Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / 'rubber_hands_enabled.xml'
    model, metadata = make_probe_model(model_path)
    (output / 'model_review.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')
    manifest_path = run / 'exported/library.json'
    manifest_raw = manifest_path.read_bytes(); manifest = json.loads(manifest_raw)
    env = G1ArmsEnv(dataset); clips = env.dataset['clips']; env.close()
    records = []; commands = []
    for clip in clips:
        entry = next(e for e in manifest['motions'] if e['reference_id'] == clip['id'])
        artifact_path = ROOT / entry['artifact_path']
        if digest(artifact_path) != entry['artifact_sha256']:
            raise ValueError('Frozen artifact hash mismatch')
        artifact = json.loads(artifact_path.read_bytes()); rows = np.asarray(artifact['frames'])
        validate_command_rows(rows)
        rollout_path = run / 'rollouts' / (clip['id'] + '.npz')
        with np.load(rollout_path, allow_pickle=False) as data:
            if not np.array_equal(rows, data['commands']):
                raise ValueError('Frozen artifact targets differ from learned rollout')
            old_actual = np.array(data['actual_q'])
        command_summary, command_contacts = pose_contacts(model, rows)
        actual_summary, actual_contacts = pose_contacts(model, old_actual)
        np.savez_compressed(output / (clip['id'] + '_pose_contacts.npz'),
                            command_contacts=command_contacts, old_actual_contacts=actual_contacts)
        record = {'reference_id': clip['id'], 'artifact_sha256': entry['artifact_sha256'],
                  'targets_sha256': targets_digest(rows.tolist()), 'learned_rollout_sha256': digest(rollout_path),
                  'source_archive_sha256': entry['source_archive_sha256'],
                  'command_pose_scan': command_summary, 'old_actual_pose_scan': actual_summary, 'domains': []}
        records.append(record); commands.append(rows)
        print(json.dumps({'reference': clip['id'], 'command_contact_frames': command_summary['contact_frames'],
                          'old_actual_contact_frames': actual_summary['contact_frames'],
                          'old_actual_maximum_penetration_m': actual_summary['maximum_penetration_m']}), flush=True)
    (output / 'pose_scan.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf8')
    for domain_index, domain in enumerate(DOMAINS if all_domains else DOMAINS[:1]):
        params = {key: value for key, value in domain.items() if key not in ('name', 'initial_noise', 'hold_substeps')}
        env = G1ArmsEnv(dataset, model_path=model_path, horizon=20000, training=False, **params)
        try:
            for index, (record, rows) in enumerate(zip(records, commands)):
                result, actual = replay_episode(env, index, rows, seed=190001 + domain_index * 100 + index,
                                                initial_noise=domain['initial_noise'], hold_substeps=domain.get('hold_substeps', 10))
                result['domain'] = domain; record['domains'].append(result)
                if domain_index == 0:
                    np.savez_compressed(output / (record['reference_id'] + '_nominal.npz'), commands=rows, actual_q=actual)
                print(json.dumps({'reference': record['reference_id'], 'domain': domain['name'], 'passed': result['passed'],
                                  'contact_substeps': result['contact_substeps'], 'maximum_penetration_m': result['maximum_penetration_m'],
                                  'contact_pairs': result['contact_pairs']}), flush=True)
        finally:
            env.close()
    for record in records:
        record['passed_with_rubber_hand_collision'] = all(item['passed'] for item in record['domains'])
    report = {'format': 'g1_rubber_hand_collision_probe/v1', 'run': run.name,
              'original_manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
              'original_manifest_unchanged': manifest_path.read_bytes() == manifest_raw,
              'model': metadata, 'clips': records, 'all_clips_passed': all(row['passed_with_rubber_hand_collision'] for row in records),
              'artifacts_modified': False, 'robot_commands_sent': False, 'hardware_verified': False,
              'dex3_or_inspire_hand_simulated': False, 'robot_balance_firmware_simulated': False,
              'limitation': 'Additional fixed-chest convex rubber-hand screen only. Existing reports excluded these visual hand meshes. Real hand identity and geometry still require onsite confirmation.'}
    (output / 'hand_collision_evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all-domains', action='store_true')
    args = parser.parse_args()
    run_probe(args.dataset, args.run, args.output, all_domains=args.all_domains)
