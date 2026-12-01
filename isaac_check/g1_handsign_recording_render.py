"""Re-render recorded PhysX joint states with Isaac's renderer, without dynamics.

The measured v2 fixed-base, zero-gravity trajectory is replayed at half speed.
USD joint frames provide forward kinematics; the timeline is never started.
This is a visualization of an earlier test, not a new physical validation.
"""
from __future__ import annotations
import argparse
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',type=Path,default=ROOT/'runs/day2_handsigns_v2')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    source=args.recording.resolve(); output=args.output.resolve()
    if output.exists() and any(output.glob('frame_*.png')):
        parser.error('Use a new output directory; existing frames will not be overwritten')
    output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output).free<1024**3:
        parser.error('Need at least 1 GiB free for the frame sequence')
    result=json.loads((source/'result.json').read_text(encoding='utf-8'))
    rows=json.loads((source/'trajectory.json').read_text(encoding='utf-8'))
    if not (result['passed'] and result['base_fixed_to_world'] and result['gravity_m_s2']==0
            and result['sdk_or_dds_used'] is False and len(rows)==400):
        parser.error('Expected the successful fixed-base v2 recording')
    model=Path(result['model'])
    started=time.perf_counter()
    report={'phase':'starting','passed':False,'pid':os.getpid(),
        'scope':'Isaac renderer + USD forward kinematics of recorded PhysX q_rad, NOT a new dynamics test',
        'new_physics_test_performed':False,'physics_timeline_started':False,'robot_commands_sent':False,
        'sdk_or_dds_used':False,'rl_performed':False,'builtin_robot_action_verified':False,
        'source_fixed_base':True,'source_gravity_m_s2':0,'source_result':str(source/'result.json'),
        'source_trajectory_sha256':hashlib.sha256((source/'trajectory.json').read_bytes()).hexdigest(),
        'model':str(model),'resolution':[1280,720],'fps':30,'playback_speed':.5,
        'source_physics_seconds':8,'video_seconds':16,'expected_frames':480,
        'preview_only':args.preview,'source_sample_rate_hz':50,
        'interpolation':'Linear interpolation of measured joint angles; initial 0..0.02s holds first recorded sample',
        'root_pose':'Fixed initial base position, identity orientation; recorded minute fixed-joint drift is not replayed',
        'camera_eye':[3.8,-2.1,1.5],'camera_target':[0,0,.84],
        'frames_written':0,'max_wrist_height_reconstruction_error_m':0,
        'source_max_joint_speed_rad_s':result.get('max_recorded_joint_speed_rad_s'),
        'not_verified':['Real G1 action trajectory','Balance/gravity/contact safety','Real camera/audio','Learned policy','Real robot']}
    def save():
        report['elapsed_seconds']=round(time.perf_counter()-started,3)
        (output/'capture.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    save(); faulthandler.enable(); faulthandler.dump_traceback_later(1200,exit=True)
    app=None; code=1
    try:
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':True,'width':1280,'height':720,'multi_gpu':False,
            'limit_cpu_threads':4,'renderer':'RealTimePathTracing','display_options':0,
            'enable_crashreporter':False,'shutdown_watchdog_timeout':120,
            'extra_args':['--/app/settings/persistent=false']})
        import numpy as np
        from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,Sdf
        from isaacsim.core.rendering_manager import ViewportManager
        from omni.kit.viewport.utility import get_active_viewport,next_viewport_frame_async,capture_viewport_to_file
        import omni.kit.renderer_capture
        stage=app.context.get_stage()
        robot=UsdGeom.Xform.Define(stage,'/World/G1').GetPrim()
        robot.GetReferences().AddReference(str(model))
        prims=list(Usd.PrimRange(robot,Usd.TraverseInstanceProxies()))
        bodies={str(p.GetPath()):p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        base=[path for path,p in bodies.items() if p.GetName()=='pelvis']
        if len(base)!=1:raise RuntimeError('Expected exactly one pelvis')
        root_path=base[0]
        for p in bodies.values():
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        def pose(pos,quat):
            transform=Gf.Transform()
            transform.SetTranslation(Gf.Vec3d(*pos))
            transform.SetRotation(Gf.Rotation(Gf.Quatd(float(quat.GetReal()),Gf.Vec3d(*quat.GetImaginary()))))
            return transform.GetMatrix()
        joints=[]
        for p in prims:
            if not p.IsA(UsdPhysics.Joint):continue
            joint=UsdPhysics.Joint(p)
            b0=joint.GetBody0Rel().GetTargets();b1=joint.GetBody1Rel().GetTargets()
            if len(b0)!=1 or len(b1)!=1:continue
            item={'name':p.GetName(),'parent':str(b0[0]),'child':str(b1[0]),
                  'frame0':pose(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                  'frame1_inv':pose(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get()).GetInverse(),
                  'revolute':p.IsA(UsdPhysics.RevoluteJoint)}
            if item['revolute']:
                item['axis']={'X':Gf.Vec3d(1,0,0),'Y':Gf.Vec3d(0,1,0),'Z':Gf.Vec3d(0,0,1)}[UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()]
            elif not p.IsA(UsdPhysics.FixedJoint):raise RuntimeError('Unexpected non-revolute/non-fixed joint')
            joints.append(item)
        names=result['runtime_dof_names']
        if {j['name'] for j in joints if j['revolute']}!=set(names):raise RuntimeError('Recorded joints differ from USD')
        ordered=[];known={root_path};pending=joints.copy()
        while pending:
            ready=[j for j in pending if j['parent'] in known]
            if not ready:raise RuntimeError('Disconnected or cyclic USD skeleton')
            for joint in ready:
                if joint['child'] in known:raise RuntimeError('Duplicate skeleton parent')
                known.add(joint['child']);ordered.append(joint);pending.remove(joint)
        if known!=set(bodies):raise RuntimeError('Skeleton does not cover all rigid bodies')
        ops={path:UsdGeom.Xformable(prim).MakeMatrixXform() for path,prim in bodies.items()}
        parents={path:str(prim.GetParent().GetPath()) for path,prim in bodies.items()}
        reference_cache=UsdGeom.XformCache()
        external_parent_world={path:reference_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
                               for path,parent in parents.items() if parent not in bodies}
        base_world=Gf.Matrix4d(1);base_world.SetTranslate(Gf.Vec3d(*result['initial_base_position_m']))
        times=np.array([r['t'] for r in rows]); angles=np.array([r['q_rad'] for r in rows])
        wrist_refs={side:np.array([r['wrist_above_shoulder_m'][side] for r in rows]) for side in ('left','right')}
        link_paths={stage.GetPrimAtPath(path).GetName():path for path in bodies}
        def apply_q(q):
            values=dict(zip(names,q));worlds={root_path:base_world}
            for joint in ordered:
                rotation=Gf.Matrix4d(1)
                if joint['revolute']:
                    rotation.SetRotate(Gf.Rotation(joint['axis'],float(values[joint['name']])*180/math.pi))
                worlds[joint['child']]=joint['frame1_inv']*rotation*joint['frame0']*worlds[joint['parent']]
            for path,matrix in worlds.items():
                parent=parents[path]
                parent_world=worlds[parent] if parent in worlds else external_parent_world[path]
                ops[path].Set(matrix*parent_world.GetInverse())
            return {side:float(worlds[link_paths[side+'_wrist_yaw_link']].ExtractTranslation()[2]-worlds[link_paths[side+'_shoulder_roll_link']].ExtractTranslation()[2]) for side in ('left','right')}
        # Reconstruct all original samples before rendering; this checks the FK
        # convention against independent positions from the source PhysX run.
        reconstruction=max(abs(apply_q(row['q_rad'])[side]-row['wrist_above_shoulder_m'][side])
                           for row in rows for side in ('left','right'))
        report.update(rigid_body_count=len(bodies),joint_count=len(joints),
                      original_sample_fk_error_m=reconstruction)
        if reconstruction>.002:raise RuntimeError('Recorded body positions and USD FK disagree')
        floor=UsdGeom.Mesh.Define(stage,'/World/Floor')
        floor.CreatePointsAttr([(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)])
        floor.CreateFaceVertexCountsAttr([4]);floor.CreateFaceVertexIndicesAttr([0,1,2,3])
        floor.CreateDisplayColorAttr([Gf.Vec3f(.72,.75,.78)])
        lines=UsdGeom.BasisCurves.Define(stage,'/World/Grid')
        points=[]
        for x in range(-8,9):points.extend([(x,-8,.001),(x,8,.001),(-8,x,.001),(8,x,.001)])
        lines.CreateTypeAttr('linear');lines.CreateCurveVertexCountsAttr([2]*(len(points)//2));lines.CreatePointsAttr(points)
        lines.CreateWidthsAttr([.004]);lines.CreateDisplayColorAttr([Gf.Vec3f(.35,.39,.43)])
        dome=UsdLux.DomeLight.Define(stage,'/World/Light');dome.CreateIntensityAttr(800)
        sun=UsdLux.DistantLight.Define(stage,'/World/Sun');sun.CreateIntensityAttr(2200)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25,-30,-35))
        camera=UsdGeom.Camera.Define(stage,'/World/Camera')
        camera.CreateFocalLengthAttr(42);camera.CreateHorizontalApertureAttr(36);camera.CreateVerticalApertureAttr(20.25)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
        ViewportManager.set_camera_view(camera,eye=report['camera_eye'],target=report['camera_target'])
        viewport=get_active_viewport();viewport.set_texture_resolution((1280,720));viewport.camera_path=camera.GetPath()
        report['composition_errors']=[str(e) for e in stage.GetCompositionErrors()]
        if report['composition_errors']:raise RuntimeError('USD composition errors')
        selected=[0,90,210,330,479] if args.preview else list(range(480))
        metadata=[]
        report.update(phase='rendering',selected_frame_count=len(selected),startup_seconds=round(time.perf_counter()-started,2))
        save()
        for count,index in enumerate(selected):
            source_time=index/30*.5
            q=np.array([np.interp(source_time,times,angles[:,j]) for j in range(29)])
            heights=apply_q(q)
            error=max(abs(heights[side]-float(np.interp(source_time,times,wrist_refs[side]))) for side in heights)
            report['max_wrist_height_reconstruction_error_m']=max(report['max_wrist_height_reconstruction_error_m'],error)
            if error>.002:raise RuntimeError('Interpolated rendering no longer matches source position')
            for _ in range(24 if count==0 else 12):app.update()
            path=output/f'frame_{index:06d}.png'
            async def capture():
                await next_viewport_frame_async(viewport)
                job=capture_viewport_to_file(viewport,file_path=str(path))
                if not await job.wait_for_result(completion_frames=10):raise RuntimeError('Capture failed')
                omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
            app.run_coroutine(capture())
            if not path.is_file() or path.stat().st_size<1000:raise RuntimeError('Frame missing')
            metadata.append({'frame':index,'video_seconds':index/30,'source_seconds':source_time,'file':path.name,
                             'wrist_above_shoulder_m':heights,'reconstruction_error_m':error})
            report['frames_written']=count+1
            if count%30==0 or count+1==len(selected):save()
        (output/'frames.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        report.update(phase='render_complete',passed=True,visual_review='pending',
                      actual_frames=len(metadata),duration_seconds=len(metadata)/30 if not args.preview else None)
        code=0;save()
    except BaseException as error:
        report.update(phase='error',passed=False,error=str(error),traceback=traceback.format_exc());save()
    finally:
        if app is not None:
            report['shutdown_requested_seconds']=round(time.perf_counter()-started,3);save()
            app.close(wait_for_replicator=False,exit_code=code)
        faulthandler.cancel_dump_traceback_later()
    return code


if __name__=='__main__':raise SystemExit(main())
