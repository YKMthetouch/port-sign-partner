"""New hand-contact-aware reference around unchanged source-based gestures.

Only clip1's non-signalling left shoulder pitch/roll is moved forward/outward. The offset
is chosen with 25mm convex rubber-hand clearance against both reference and
the old measured simulation tracking error, then smoothed over time. This is
a planning screen; the new reference still requires fresh physical PPO.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import mujoco
import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d

from arms_dataset import load_arms_dataset, ClearanceProjector
from arms_model import sha, ARM_NAMES
from arms_hand_collision_probe import make_probe_model, HAND_MESHES
from physics_model_reference import make_physics_model_reference


def hand_distance(planner, q, *, side='left'):
    planner.update(q)
    minimum = planner.clearance + .005
    for contact in planner.data.contact[:planner.data.ncon]:
        pair = (int(contact.geom1), int(contact.geom2))
        meshes = [planner.model.mesh(int(planner.model.geom_dataid[g])).name
                  if planner.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None for g in pair]
        if side + '_rubber_hand' in meshes and planner.pair_clearance(pair) == planner.clearance:
            minimum = min(minimum, float(contact.dist))
    return minimum


def prepare(base, previous_run, output):
    base, previous_run, output = Path(base), Path(previous_run), Path(output)
    report, clips, phases = load_arms_dataset(base)
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / 'g1_29_rubber_hand_collision.xml'
    model, geometry = make_probe_model(model_path)
    spec = make_physics_model_reference(model_path, output / 'mesh_manifest.json',
        profile='g1_29_arms14', hand_model='official_unitree_rubber_hand_convex', rubber_hand_collision_enabled=True)
    planner = ClearanceProjector(model, clearance=.025, max_correction=.25)
    planner.model.opt.ccd_tolerance = 1e-9
    index = next(i for i, clip in enumerate(report['clips']) if clip['id'] == '2611280003_1')
    clip = report['clips'][index]; original = clips[index].copy()
    rollout = previous_run / 'rollouts' / (clip['id'] + '.npz')
    with np.load(rollout, allow_pickle=False) as data:
        if data['commands'].shape != original.shape:
            raise ValueError('Previous physical rollout must match reference sampling')
        tracking_error = np.array(data['actual_q']) - np.array(data['commands'])
    required = np.zeros(len(original)); estimated = original + tracking_error
    for frame, (reference, shifted) in enumerate(zip(original, estimated)):
        for amount in np.arange(0., .20001, .005):
            a, b = reference.copy(), shifted.copy()
            a[0] -= amount; a[1] += amount; b[0] -= amount; b[1] += amount
            if min(hand_distance(planner, a), hand_distance(planner, b)) >= .025 - 1e-7:
                required[frame] = amount
                break
        else:
            raise ValueError('Forward/outward left shoulder clearance exceeds 0.20 rad per-joint budget')
    # A two-second max envelope plus one-second Gaussian softens the local
    # correction without changing the right-arm reference or gesture phase.
    envelope = gaussian_filter1d(maximum_filter1d(required, size=201, mode='constant'), 35., mode='constant', truncate=3.)
    u = np.clip(np.minimum(np.arange(len(original)), np.arange(len(original))[::-1]) / 100., 0., 1.)
    neutral_taper = 10*u**3 - 15*u**4 + 6*u**5
    for _ in range(5):
        correction = envelope * neutral_taper; candidate = original.copy()
        candidate[:, 0] -= correction; candidate[:, 1] += correction
        shortfall = np.zeros(len(candidate))
        for frame, q in enumerate(candidate):
            if min(hand_distance(planner, q), hand_distance(planner, q + tracking_error[frame])) < .024999:
                shortfall[frame] = .005
        if not np.any(shortfall):
            break
        envelope += gaussian_filter1d(maximum_filter1d(shortfall, size=201, mode='constant'), 35., mode='constant', truncate=3.)
    else:
        raise ValueError('Smoothed outward clearance did not converge')
    if np.max(correction) > .20 or correction[0] != 0 or correction[-1] != 0:
        raise ValueError(f'Correction violates joint budget or neutral endpoints: max={float(np.max(correction))}, first={float(correction[0])}, last={float(correction[-1])}')
    speed = np.max(abs(np.diff(candidate, axis=0) * 50))
    accel = np.max(abs(np.diff(np.diff(candidate, axis=0) * 50, axis=0) * 50))
    if speed > .48 or accel > .90:
        raise ValueError(f'Correction requires repacing: speed={speed}, acceleration={accel}')
    if not np.array_equal(candidate[:, 7:], original[:, 7:]):
        raise ValueError('Signalling arm changed')
    before_wrists=[]; after_wrists=[]
    for a, b in zip(original, candidate):
        planner.update(a); before_wrists.append(planner.data.xpos[planner.wrists].copy())
        planner.update(b); after_wrists.append(planner.data.xpos[planner.wrists].copy())
    displacements=np.linalg.norm(np.asarray(after_wrists)-np.asarray(before_wrists),axis=2)
    minimum_reference=min(hand_distance(planner,q) for q in candidate)
    minimum_estimated=min(hand_distance(planner,q+error) for q,error in zip(candidate,tracking_error))
    adaptation={'kind':'forward_outward_non_signalling_left_shoulder_pitch_roll',
        'previous_dataset_sha256':sha(base/'dataset.json'),'previous_rollout_sha256':sha(rollout),
        'added_clearance_model':'official rubber-hand convex contact geometry',
        'maximum_added_shoulder_roll_rad':float(np.max(correction)),
        'maximum_added_shoulder_roll_deg':float(np.degrees(np.max(correction))),
        'maximum_added_shoulder_pitch_rad':float(-np.max(correction)),
        'additional_wrist_displacement_max_m':displacements.max(axis=0).tolist(),
        'signalling_right_arm_reference_exactly_unchanged':True,
        'all_other_clips_exactly_unchanged':True,'sampling_and_source_phase_unchanged':True,
        'left_hand_reference_minimum_clearance_m':minimum_reference,
        'left_hand_prior_tracking_error_estimate_minimum_clearance_m':minimum_estimated,
        'tracking_error_estimate_is_not_new_physics_validation':True}
    clips[index]=candidate
    updated=deepcopy(report)
    updated['physics_model']=spec
    updated['model']=geometry['probe_fixed_model']
    updated['hand_collision_adaptation']=adaptation
    updated['clips'][index]['hand_collision_adaptation']=adaptation
    updated['clips'][index]['reference_peak_speed_rad_s']=float(speed)
    updated['clips'][index]['reference_peak_acceleration_rad_s2']=float(accel)
    updated['scope']='Original source-derived gestures; hand collisions enabled, clip1 inactive left shoulder clearance expanded; fresh physical RL required.'
    arrays={}
    for record, q, phase in zip(updated['clips'], clips, phases):
        arrays[record['array_key']]=q.astype(np.float32)
        arrays[record['source_phase_key']]=phase.astype(np.float32)
        projection=base/record['projection_file']
        if sha(projection)!=record['projection_sha256']:
            raise ValueError('Original projection evidence changed')
        shutil.copy2(projection,output/record['projection_file'])
    np.savez_compressed(output/'dataset.npz',**arrays)
    np.savez_compressed(output/'left_hand_clearance_adaptation.npz',original=original,adapted=candidate,
                        correction=correction,prior_tracking_error=tracking_error,source_phase=phases[index])
    updated['dataset_sha256']=sha(output/'dataset.npz')
    (output/'dataset.json').write_text(json.dumps(updated,indent=2,allow_nan=False)+'\n',encoding='utf8')
    (output/'geometry_review.json').write_text(json.dumps(geometry,indent=2)+'\n',encoding='utf8')
    print(json.dumps(adaptation),flush=True)
    return updated


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True);parser.add_argument('--previous-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    prepare(args.base,args.previous_run,args.output)
