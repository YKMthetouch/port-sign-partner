"""Six offline kinematic G1 poses under an explicitly unverified source profile.

Direct joint/root pose imposition is visualization, not motor tracking, balance,
collision evaluation, RL training, or permission to replay a physical robot.
Official local USD assets remain unchanged. No SDK/DDS/network imports.
"""
from __future__ import annotations
import argparse
import faulthandler
import hashlib
import html
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'motion_training'))
from motion_contract import JOINT_NAMES, load_motion
from capsule_to_reference import PROFILE_ID, _profile_check


def validate_preview(reference_path, interpretation_path, acknowledged):
    if acknowledged is not True:
        raise ValueError('Explicit unverified-source acknowledgement is required')
    motion, digest = load_motion(reference_path)
    report = json.loads(Path(interpretation_path).read_text(encoding='utf-8'))
    if (report.get('format') != 'g1_capsule_interpretation/v1'
            or report.get('reference_sha256') != digest
            or report.get('acknowledge_unverified_source') is not True
            or report.get('robot_execution_allowed') is not False
            or report.get('interpretation_profile', {}).get('id') != PROFILE_ID):
        raise ValueError('Missing, mismatched, or unsupported interpretation report')
    profile = _profile_check(PROFILE_ID)
    if report['interpretation_profile']['profile_sha256'] != profile['profile_sha256']:
        raise ValueError('Interpretation profile has changed')
    if report.get('frame_count') != len(motion['frames']) or report.get('fps') != motion['fps']:
        raise ValueError('Interpretation sample count/rate mismatch')
    return motion, report, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--interpretation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--acknowledge-unverified-source', action='store_true')
    args = parser.parse_args()
    motion, interpretation, digest = validate_preview(args.reference, args.interpretation, args.acknowledge_unverified_source)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    report = {'phase': 'starting', 'passed': False, 'mode': 'offline_kinematic_hypothesis',
        'source_profile': PROFILE_ID, 'source_mapping_verified': False,
        'reference_sha256': digest, 'source_provenance': interpretation['source_provenance'],
        'assumptions': interpretation['assumptions'],
        'source_model_joint_limits': interpretation['source_model_joint_limits'],
        'fps': motion['fps'], 'source_frame_count': len(motion['frames']),
        'duration_seconds': (len(motion['frames'])-1)/motion['fps'],
        'robot_commands_sent': False, 'sdk_or_dds_used': False,
        'training_performed': False, 'motor_tracking_verified': False,
        'balance_verified': False, 'collision_checked': False,
        'source_values_clipped': False, 'images': [], 'keyframes': [],
        'scope': 'Directly imposed root and all 29 named joint poses; six sampled keyframes, not timed playback',
        'visual_review': 'pending'}
    app = world = None
    code = 1
    def save():
        report['elapsed_seconds'] = round(time.monotonic()-began, 3)
        (output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    save()
    faulthandler.enable()
    faulthandler.dump_traceback_later(55, exit=True)
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': True, 'width': 800, 'height': 640, 'multi_gpu': False,
            'limit_cpu_threads': 4, 'renderer': 'RealTimePathTracing', 'display_options': 0,
            'enable_crashreporter': False, 'shutdown_watchdog_timeout': 15,
            'extra_args': ['--/app/settings/persistent=false']})
        import numpy as np
        from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import GroundPlane
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.rendering_manager import ViewportManager
        from isaacsim.core.utils.types import ArticulationAction
        from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async, capture_viewport_to_file
        import omni.kit.renderer_capture
        model_path = ROOT/'policies/unitree_g1_29dof_velocity_v0/model/g1_29dof_rev_1_0.usd'
        world = World(stage_units_in_meters=1, backend='numpy', device='cpu', physics_dt=.01, rendering_dt=.02)
        physics = world.get_physics_context()
        physics.enable_gpu_dynamics(False); physics.set_broadphase_type('MBP'); physics.set_gravity(0)
        stage = app.context.get_stage()
        root = UsdGeom.Xform.Define(stage, '/World/G1').GetPrim()
        root.GetReferences().AddReference(str(model_path))
        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
        roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1: raise RuntimeError('Expected one articulation root')
        # Kinematic review deliberately makes no collision/contact claims.
        PhysxSchema.PhysxArticulationAPI.Apply(roots[0]).CreateEnabledSelfCollisionsAttr(False)
        limits = {p.GetName(): [float(v)*np.pi/180 for v in
                  (UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(), UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())]
                  for p in prims if p.IsA(UsdPhysics.RevoluteJoint)}
        robot = world.scene.add(SingleArticulation(str(roots[0].GetPath()), name='capsule_review', reset_xform_properties=False))
        world.scene.add(GroundPlane('/World/Floor', size=6, z_position=0))
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Floor')):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        dome = UsdLux.DomeLight.Define(stage, '/World/Light'); dome.CreateIntensityAttr(800)
        sun = UsdLux.DistantLight.Define(stage, '/World/Sun'); sun.CreateIntensityAttr(2200)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25,-30,-35))
        camera = UsdGeom.Camera.Define(stage, '/World/Camera')
        camera.CreateFocalLengthAttr(34); camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
        ViewportManager.set_camera_view(camera, eye=[3.3,-2.6,1.55], target=[0,0,.95])
        viewport = get_active_viewport(); viewport.set_texture_resolution((800,640)); viewport.camera_path = camera.GetPath()
        errors = [str(error) for error in stage.GetCompositionErrors()]
        if errors: raise RuntimeError('USD composition errors: '+str(errors))
        world.reset()
        names = list(robot.dof_names)
        if len(names) != 29 or set(names) != set(JOINT_NAMES): raise RuntimeError('Unexpected model joint names')
        reorder = [JOINT_NAMES.index(name) for name in names]
        report['runtime_dof_names'] = names
        report['name_reorder_applied'] = True
        report['usd_model_path'] = str(model_path)
        report['usd_model_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        report['usd_authored_limits_rad'] = limits
        violations = []
        for j, name in enumerate(JOINT_NAMES):
            low, high = limits[name]
            bad = [(i, frame['joint_positions'][j]) for i, frame in enumerate(motion['frames'])
                   if not low-1e-6 <= frame['joint_positions'][j] <= high+1e-6]
            if bad:
                violations.append({'joint': name, 'frame_count': len(bad), 'first_frame': bad[0][0],
                    'min': min(v for _,v in bad), 'max': max(v for _,v in bad), 'limit': [low,high]})
        report['usd_limit_violations'] = violations
        report['usd_limit_frame_joint_count'] = sum(x['frame_count'] for x in violations)
        report['phase'] = 'rendering_keyframes'
        report['startup_seconds'] = round(time.monotonic()-began, 3)
        world.pause()
        indices = sorted(set(round(i*(len(motion['frames'])-1)/5) for i in range(6)))
        for number, frame_index in enumerate(indices):
            frame = motion['frames'][frame_index]
            q = np.asarray(frame['joint_positions'], dtype=np.float32)[reorder]
            xyzw = np.asarray(frame['root_quaternion_xyzw'], dtype=np.float32)
            robot.set_world_pose(position=np.asarray(frame['root_position'], dtype=np.float32), orientation=xyzw[[3,0,1,2]])
            robot.set_joint_positions(q); robot.set_joint_velocities(np.zeros(29, dtype=np.float32))
            robot.set_linear_velocity(np.zeros(3, dtype=np.float32))
            robot.set_angular_velocity(np.zeros(3, dtype=np.float32))
            robot.apply_action(ArticulationAction(joint_positions=q, joint_velocities=np.zeros(29, dtype=np.float32)))
            # A paused scene can return the updated qpos while rendering the old
            # transforms. One zero-gravity, collision-disabled step propagates
            # the imposed state to USD/Fabric; this is not trajectory tracking.
            world.play(); world.step(render=False); world.pause()
            for _ in range(6): app.update()
            name = f'{number:02d}_frame_{frame_index:05d}.png'
            path = output/name
            async def capture():
                await next_viewport_frame_async(viewport)
                job = capture_viewport_to_file(viewport, file_path=str(path))
                if not await job.wait_for_result(completion_frames=5): raise RuntimeError('Capture failed')
                omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
            app.run_coroutine(capture())
            if not path.is_file() or path.stat().st_size < 1000: raise RuntimeError('Missing keyframe image')
            measured = np.asarray(robot.get_joint_positions(), dtype=float)
            error = float(np.max(np.abs(measured-q)))
            report['images'].append(name)
            report['keyframes'].append({'frame': frame_index, 'time_seconds': frame_index/motion['fps'],
                'joint_pose_readback_max_error_rad': error, 'image': name,
                'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'root_position_readback_m': np.asarray(robot.get_world_pose()[0]).tolist()})
            save()
        report['pose_propagation_steps'] = len(indices)
        report['physics_step_scope'] = 'One zero-gravity collision-disabled render propagation step per independently imposed pose'
        report['image_hashes_distinct'] = len({x['image_sha256'] for x in report['keyframes']})
        if report['image_hashes_distinct'] == 1:
            raise RuntimeError('All keyframe images are identical; visual review is required before accepting this preview')
        report.update(phase='complete', passed=len(report['images']) == len(indices))
        cards = ''.join('<figure><img src="'+html.escape(row['image'])+'"><figcaption>'+str(row['time_seconds'])+' s / frame '+str(row['frame'])+'</figcaption></figure>' for row in report['keyframes'])
        page = '<!doctype html><html lang="ja"><meta charset="utf-8"><title>G1モーション・仮定付きプレビュー</title><style>body{background:#14212b;color:#eee;font:16px/1.7 system-ui;padding:24px}main{display:flex;flex-wrap:wrap}figure{width:380px;margin:8px}img{width:100%}a{color:#8ee}</style><h1>G1モーション・仮定付きプレビュー</h1><p>GMRの関節順・XYZW・単位を仮定して、受領データの6時点を直接表示しました。生成元は未確認です。物理的な追従・バランス・RL学習・実機動作の検証ではありません。</p><main>'+cards+'</main><p><a href="result.json">仮定と数値記録</a></p></html>'
        (output/'index.html').write_text(page, encoding='utf-8')
        code = 0
        save()
    except BaseException as error:
        report.update(phase='error', error=str(error), traceback=traceback.format_exc())
        save()
    finally:
        if world is not None:
            try: world.stop()
            except Exception as error: report['stop_error'] = str(error)
        report['shutdown_requested'] = True
        save()
        if app is not None: app.close(wait_for_replicator=False, exit_code=code)
        faulthandler.cancel_dump_traceback_later()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
