"""Separate, traceable slow references for the fixed-base PPO experiment."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from motion_contract import JOINT_NAMES, load_motion

CONTROLLED = tuple(range(12, 29))


def prepare_dataset(catalog_path, output, *, fps=50, sigma_seconds=.12, speed_limit=1., acceleration_limit=4.):
    path, output = Path(catalog_path).resolve(), Path(output).resolve()
    if fps != 50 or not 0 < sigma_seconds <= 1 or speed_limit <= 0 or acceleration_limit <= 0:
        raise ValueError('Invalid conditioning parameters')
    catalog = json.loads(path.read_text(encoding='utf-8'))
    if catalog.get('format') != 'g1_conditional_capsule_dataset/v1' or catalog.get('source_mapping_verified') is not False:
        raise ValueError('Expected the reviewed conditional capsule catalog')
    output.mkdir(parents=True, exist_ok=True)
    arrays, clips = {}, []
    for item in catalog['clips']:
        source = (path.parent / item['candidate_reference']).resolve()
        if not source.is_relative_to(path.parent) or hashlib.sha256(source.read_bytes()).hexdigest() != item['reference_sha256']:
            raise ValueError('Reference hash/path mismatch')
        reference, _ = load_motion(source)
        q = np.asarray([f['joint_positions'] for f in reference['frames']], dtype=np.float64)
        raw_fps = reference['fps']
        radius = max(1, int(np.ceil(3 * sigma_seconds * raw_fps)))
        x = np.arange(-radius, radius+1, dtype=float)
        kernel = np.exp(-.5 * (x / (sigma_seconds*raw_fps))**2)
        kernel /= kernel.sum()
        smooth = np.stack([np.convolve(np.pad(q[:,j], radius, mode='edge'), kernel, mode='valid') for j in range(29)], axis=1)
        velocity = np.gradient(smooth[:,CONTROLLED], 1/raw_fps, axis=0)
        acceleration = np.gradient(velocity, 1/raw_fps, axis=0)
        scale = max(1.5, float(np.max(np.abs(velocity)))/speed_limit,
                    np.sqrt(float(np.max(np.abs(acceleration)))/acceleration_limit)) * 1.05
        duration = (len(q)-1)/raw_fps * scale
        if duration > 300:
            raise ValueError('Conditioned clip exceeds five minutes')
        times = np.arange(int(np.ceil(duration*fps))+1)/fps
        source_times = np.arange(len(q))/raw_fps * scale
        target = np.stack([np.interp(times, source_times, smooth[:,j]) for j in range(29)], axis=1)
        # Legs are present in the source, but this initial task holds their first
        # pose with a fixed base; it does not learn balance or leg motion.
        target[:,:12] = target[0,:12]
        target_velocity = np.gradient(target, 1/fps, axis=0)
        key = f'clip_{len(clips)}'
        arrays[key] = target.astype(np.float32)
        clips.append({'id':item['id'], 'array_key':key, 'source_archive_sha256':item['archive_sha256'],
            'source_reference_sha256':item['reference_sha256'], 'source_frames':len(q), 'source_fps':raw_fps,
            'source_duration_seconds':(len(q)-1)/raw_fps, 'frames':len(target), 'fps':fps,
            'duration_seconds':(len(target)-1)/fps, 'time_scale':scale,
            'gaussian_sigma_source_seconds':sigma_seconds, 'maximum_smoothing_change_rad':float(np.max(np.abs(smooth-q))),
            'upper_body_peak_reference_speed_rad_s':float(np.max(np.abs(target_velocity[:,CONTROLLED]))),
            'upper_body_peak_reference_acceleration_rad_s2':float(np.max(np.abs(np.gradient(target_velocity[:,CONTROLLED],1/fps,axis=0)))),
            'angle_clipping_applied':False, 'lower_body_reference':'first smoothed frame held constant'})
    if not arrays:
        raise ValueError('No source clips')
    target_path = output/'dataset.npz'
    if target_path.exists() or (output/'dataset.json').exists():
        raise ValueError('Dataset output exists; choose a new run directory')
    np.savez_compressed(target_path, **arrays)
    report = {'format':'g1_fixed_base_tracking_dataset/v1', 'source_catalog_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'dataset_sha256':hashlib.sha256(target_path.read_bytes()).hexdigest(), 'fps':fps,
        'joint_names':list(JOINT_NAMES), 'controlled_joint_names':[JOINT_NAMES[i] for i in CONTROLLED],
        'clips':clips, 'source_mapping_verified':False, 'source_files_modified':False,
        'robot_execution_allowed':False, 'training_performed':False,
        'scope':'Conditioned targets for fixed-pelvis waist/arm tracking; no balance, locomotion or deployment validation'}
    (output/'dataset.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report


def load_dataset(directory):
    directory=Path(directory)
    report=json.loads((directory/'dataset.json').read_text(encoding='utf-8'))
    raw=(directory/'dataset.npz').read_bytes()
    if report['format']!='g1_fixed_base_tracking_dataset/v1' or hashlib.sha256(raw).hexdigest()!=report['dataset_sha256']:
        raise ValueError('Dataset identity mismatch')
    if tuple(report['joint_names'])!=JOINT_NAMES:
        raise ValueError('Dataset joint order mismatch')
    if report.get('fps') != 50 or report.get('source_mapping_verified') is not False or report.get('robot_execution_allowed') is not False:
        raise ValueError('Dataset rate or conditional scope mismatch')
    if not report.get('clips') or any(c.get('fps') != 50 or c.get('frames',0)<2 for c in report['clips']):
        raise ValueError('Invalid clip timing')
    with np.load(directory/'dataset.npz',allow_pickle=False) as archive:
        arrays=[np.array(archive[clip['array_key']],dtype=float) for clip in report['clips']]
    for clip, array in zip(report['clips'],arrays):
        if array.shape!=(clip['frames'],29) or not np.isfinite(array).all():
            raise ValueError('Invalid target array')
    return report, arrays
