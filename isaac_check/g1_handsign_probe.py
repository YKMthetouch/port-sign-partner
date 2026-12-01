"""Replay mock app gesture/release order as approximate G1 arm poses in PhysX.

The registered G1 motion trajectories are unavailable. These hand-authored
joint targets are illustrative equivalents, NOT built-in-action emulation.
Base fixed, zero gravity, no SDK/DDS, no policy inference or reinforcement
learning. Nothing is sent to a real robot and source USD files are read-only.
"""
from __future__ import annotations
import argparse
import csv
import faulthandler
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "motion_training"))
from motion_contract import JOINT_NAMES
from make_fixture import fixture


def write_artifacts(output, report, rows):
    """Generate a readable static report without importing or starting Isaac Sim."""
    names = report["runtime_dof_names"]
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "command_index", "name", "peak_joint_speed_rad_s", "root_drift_m",
                         "left_wrist_above_shoulder_m", "right_wrist_above_shoulder_m"] +
                        ["q_" + name + "_rad" for name in names] + ["target_" + name + "_rad" for name in names])
        for row in rows:
            writer.writerow([row["t"], row["command_index"], row["name"], row["peak_joint_speed_rad_s"],
                             row["root_drift_m"], row["wrist_above_shoulder_m"]["left"],
                             row["wrist_above_shoulder_m"]["right"]] + row["q_rad"] + row["target_rad"])
    cards = "".join('<figure><img src="' + html.escape(name) + '"><figcaption>' + html.escape(name) +
                    '</figcaption></figure>' for name in report["images"])
    table = "".join('<tr><td>' + html.escape(item["command"]) + '</td><td>' + str(item["passed"]) +
                    '</td><td>' + format(item["final_target_error_rad"], ".5f") + '</td><td>' +
                    format(item["max_root_drift_m"] * 1000, ".3f") + '</td></tr>' for item in report["phase_metrics"])
    title = "G1の腕上げ・復帰：近似姿勢シミュレーション"
    description = ("アプリの mock 要求順（右手を上げる → 復帰 → 両手を上げる → 復帰）を読み、"
                   "手動で定義した関節目標を PhysX で再生しました。固定ベース・重力 0、"
                   "1 区間 2 秒、合計 8 秒です。実機の登録モーションの軌跡は再現していません。")
    limitations = ("数値判定は、この固定条件で近似目標姿勢と復帰を追従できたかの確認です。"
                   "実機の動作、バランス・歩行、接触の安全性、カメラ認識、音声、RL 学習は未検証です。"
                   "実機へ送信するコードは含みません。")
    page = ('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>' + title + '</title><style>body{font:16px/1.7 system-ui,sans-serif;background:#14212b;'
            'color:#eee;padding:24px;max-width:1240px;margin:auto}main{display:flex;flex-wrap:wrap}figure{width:380px;'
            'margin:12px}img{width:100%}a{color:#8ee}table{border-collapse:collapse}td,th{padding:8px 16px;'
            'border:1px solid #667}.note{background:#2b3c47;padding:16px}</style><h1>' + title + '</h1><p>' +
            description + '</p><p class="note">' + limitations + '</p><table><thead><tr><th>要求</th><th>判定</th>'
            '<th>最終目標誤差 rad</th><th>最大ベース移動 mm</th></tr></thead><tbody>' + table +
            '</tbody></table><main>' + cards + '</main><p><a href="result.json">数値と条件</a> · '
            '<a href="trajectory.csv">関節時系列 CSV</a> · <a href="trajectory.json">時系列 JSON</a></p></html>')
    (output / "index.html").write_text(page, encoding="utf-8")


def load_sequence(path):
    raw = Path(path).read_bytes()
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("Workflow log too large")
    events = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    responses = [event["response"] for event in events if event.get("kind") == "response_received"]
    if not responses or any(response.get("source") != "mock_sdk" or response.get("api_called") is not False for response in responses):
        raise ValueError("Expected a proven mock-only workflow log")
    sequence, holding, ids = [], None, set()
    for event in events:
        if event.get("kind") != "request_sent": continue
        request = event["request"]
        if request["operation"] not in ("gesture", "release"): continue
        if request["request_id"] in ids: raise ValueError("Duplicate motion request")
        ids.add(request["request_id"])
        identity = (request["session_id"], request["proposal_id"])
        if request["operation"] == "gesture":
            name = request["payload"].get("name")
            if holding is not None or name not in ("right hand up", "hands up"):
                raise ValueError("Unsupported or unreleased gesture in workflow log")
            holding = identity
        else:
            name = "release"
            if holding != identity or request["payload"]:
                raise ValueError("Release is not paired to the current gesture")
            holding = None
        sequence.append({"name": name, "source_at": event.get("at"), "request_id": request["request_id"],
                         "proposal_id": request["proposal_id"], "source_operation": request["operation"]})
    if holding is not None or not 4 <= len(sequence) <= 16:
        raise ValueError("Expected 2..8 complete gesture/release pairs")
    if {item["name"] for item in sequence} != {"right hand up", "hands up", "release"}:
        raise ValueError("Both MVP poses must appear")
    return sequence, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/day2_handsigns")
    args = parser.parse_args()
    sequence, source_hash = load_sequence(args.events)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "policies/unitree_g1_29dof_velocity_v0/model/g1_29dof_rev_1_0.usd"
    started = time.perf_counter()
    report = {"phase": "starting", "pid": os.getpid(), "passed": False,
        "robot_commands_sent": False, "sdk_or_dds_used": False, "rl_training_performed": False,
        "policy_used": False, "registered_g1_action_verified": False,
        "scope": "Mock application command order -> approximate fixed-base arm-pose simulation",
        "gravity_m_s2": 0, "base_fixed_to_world": True, "physics_device": "cpu", "physics_dt": .005,
        "model": str(model_path), "input_events": str(args.events.resolve()), "input_sha256": source_hash,
        "sequence": sequence, "images": [], "phase_metrics": [],
        "timing": "Command order preserved; each command has a 1.25 s smooth transition plus 0.75 s settling. Audio/idle intervals are omitted; source request timing is not replayed.",
        "not_verified": ["Exact built-in G1 gesture trajectories", "balance or gait under gravity", "real camera recognition", "real audio", "RL motion tracking", "physical robot", "comprehensive collision/contact safety"]}
    def save():
        report["elapsed_seconds"] = round(time.perf_counter()-started,3)
        (output/"result.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    save()
    faulthandler.enable(); faulthandler.dump_traceback_later(300,exit=True)
    app=world=None; code=1
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True,"width":800,"height":640,"multi_gpu":False,
            "limit_cpu_threads":4,"renderer":"RealTimePathTracing","display_options":0,
            "enable_crashreporter":False,"shutdown_watchdog_timeout":120,
            "extra_args":["--/app/settings/persistent=false"]})
        import numpy as np
        from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics,PhysxSchema
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import GroundPlane
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.rendering_manager import ViewportManager
        from omni.kit.viewport.utility import get_active_viewport,next_viewport_frame_async,capture_viewport_to_file
        import omni.kit.renderer_capture
        world=World(stage_units_in_meters=1,backend="numpy",device="cpu",physics_dt=.005,rendering_dt=.02)
        context=world.get_physics_context();context.enable_gpu_dynamics(False);context.set_broadphase_type("MBP");context.set_gravity(0)
        stage=app.context.get_stage()
        root=UsdGeom.Xform.Define(stage,"/World/G1").GetPrim();root.GetReferences().AddReference(str(model_path))
        UsdGeom.Xformable(root).AddTranslateOp(opSuffix="probe").Set(Gf.Vec3d(0,0,.8))
        prims=list(Usd.PrimRange(root,Usd.TraverseInstanceProxies()))
        roots=[p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        pelvis=[p for p in prims if p.GetName()=="pelvis" and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(roots)!=1 or len(pelvis)!=1:raise RuntimeError("Expected one articulation root and one rigid pelvis")
        fixed=UsdPhysics.FixedJoint.Define(stage,"/World/BaseSupport")
        fixed.CreateBody1Rel().SetTargets([pelvis[0].GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(0,0,.8));fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0,0,0))
        api=PhysxSchema.PhysxArticulationAPI.Apply(roots[0]);api.CreateEnabledSelfCollisionsAttr(True)
        api.CreateSolverPositionIterationCountAttr(8);api.CreateSolverVelocityIterationCountAttr(4)
        limits={}
        for prim in prims:
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joint=UsdPhysics.RevoluteJoint(prim)
                limits[prim.GetName()]=[math_value*np.pi/180 for math_value in (joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get())]
        report["authored_joint_limits_rad"]=limits
        world.scene.add(GroundPlane("/World/Floor",size=6,z_position=0))
        robot=world.scene.add(SingleArticulation(str(roots[0].GetPath()),name="g1_handsign_probe",reset_xform_properties=False))
        dome=UsdLux.DomeLight.Define(stage,"/World/Light");dome.CreateIntensityAttr(800)
        sun=UsdLux.DistantLight.Define(stage,"/World/Sun");sun.CreateIntensityAttr(2200)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25,-30,-35))
        camera=UsdGeom.Camera.Define(stage,"/World/Camera");camera.CreateFocalLengthAttr(34)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
        ViewportManager.set_camera_view(camera,eye=[3.3,-2.6,1.55],target=[0,0,.95])
        viewport=get_active_viewport();viewport.set_texture_resolution((800,640));viewport.camera_path=camera.GetPath()
        report["composition_errors"]=[str(error) for error in stage.GetCompositionErrors()]
        if report["composition_errors"]:raise RuntimeError("USD composition errors")
        world.reset()
        names=list(robot.dof_names)
        if len(names)!=29 or set(names)!=set(JOINT_NAMES):raise RuntimeError("Unexpected runtime joints")
        original=dict(zip(JOINT_NAMES,fixture()["frames"][0]["joint_positions"]))
        neutral=np.array([original[name] for name in names],dtype=np.float32)
        def target_for(name):
            values=neutral.copy()
            sides=("right",) if name=="right hand up" else ("left","right") if name=="hands up" else ()
            for side in sides:
                for joint,value in {"shoulder_pitch":-2.2,"shoulder_roll":.4 if side=="left" else -.4,
                                    "shoulder_yaw":0,"elbow":.15,"wrist_roll":0,"wrist_pitch":0,"wrist_yaw":0}.items():
                    values[names.index(side+"_"+joint+"_joint")]=value
            for joint,value in zip(names,values):
                if not limits[joint][0]<=value<=limits[joint][1]:raise RuntimeError("Approximate pose exceeds authored limit: "+joint)
            return values
        targets={name:target_for(name) for name in ("release","right hand up","hands up")}
        robot.set_joint_positions(neutral);robot.set_joint_velocities(np.zeros(29,dtype=np.float32))
        # Gains are simulator-only; approximate targets are not hardware commands.
        kp=np.array([100 if any(x in name for x in ("hip","knee","waist")) else 40 for name in names],dtype=np.float32)
        kd=np.array([4 if any(x in name for x in ("hip","knee","ankle","waist")) else 2 for name in names],dtype=np.float32)
        robot.get_articulation_controller().set_gains(kps=kp,kds=kd,save_to_usd=False)
        view=robot._articulation_view
        links={name:view.get_body_index(name) for name in view.body_names if name in ("left_shoulder_roll_link","right_shoulder_roll_link","left_wrist_yaw_link","right_wrist_yaw_link")}
        if len(links)!=4:raise RuntimeError("Expected wrist/shoulder links")
        for _ in range(100):robot.apply_action(ArticulationAction(joint_positions=neutral));world.step(render=False)
        initial_base=np.array(robot.get_world_pose()[0]);report["initial_base_position_m"]=initial_base.tolist()
        report.update(phase="replaying",runtime_dof_names=names,approximate_targets_rad={name:target.tolist() for name,target in targets.items()},startup_seconds=round(time.perf_counter()-started,2))
        def capture(name):
            world.pause()
            for _ in range(12):app.update()
            path=output/(name+".png")
            async def write():
                await next_viewport_frame_async(viewport)
                capture_job=capture_viewport_to_file(viewport,file_path=str(path))
                if not await capture_job.wait_for_result(completion_frames=10):raise RuntimeError("Image capture failed")
                omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()
            app.run_coroutine(write())
            if not path.is_file() or path.stat().st_size<1000:raise RuntimeError("Capture missing")
            report["images"].append(path.name);world.play()
        capture("00_initial")
        rows=[];start_sim=world.current_time;start_step=world.current_time_step_index
        for index,command in enumerate(sequence,1):
            start_q=np.asarray(robot.get_joint_positions(),dtype=float).copy();target=targets[command["name"]]
            max_error=0;max_root_drift=0
            for step in range(400):
                fraction=min(1.,(step+1)*.005/1.25);blend=fraction*fraction*(3-2*fraction)
                q_target=start_q+(target-start_q)*blend
                robot.apply_action(ArticulationAction(joint_positions=q_target,joint_velocities=np.zeros(29)))
                world.step(render=False)
                q=np.asarray(robot.get_joint_positions(),dtype=float);qd=np.asarray(robot.get_joint_velocities(),dtype=float)
                position=np.asarray(robot.get_world_pose()[0],dtype=float)
                if not all(np.isfinite(v).all() for v in (q,qd,position)):raise RuntimeError("Non-finite physical state")
                max_error=max(max_error,float(np.max(np.abs(q-q_target))))
                max_root_drift=max(max_root_drift,float(np.linalg.norm(position-initial_base)))
                if step%4==3:
                    poses=np.asarray(view._physics_view.get_link_transforms())[0]
                    rows.append({"t":round(world.current_time-start_sim,4),"command_index":index,"name":command["name"],
                        "q_rad":q.tolist(),"target_rad":q_target.tolist(),"peak_joint_speed_rad_s":float(np.max(np.abs(qd))),
                        "root_drift_m":float(np.linalg.norm(position-initial_base)),
                        "wrist_above_shoulder_m":{side:float(poses[links[side+"_wrist_yaw_link"],2]-poses[links[side+"_shoulder_roll_link"],2]) for side in ("left","right")}})
            last=rows[-1];final_error=float(np.max(np.abs(q-target)))
            pose_ok=(last["wrist_above_shoulder_m"]["right"]>.15 if command["name"]=="right hand up" else min(last["wrist_above_shoulder_m"].values())>.15 if command["name"]=="hands up" else final_error<.05)
            inactive_left_error=float(max(abs(q[j]-neutral[j]) for j,name in enumerate(names) if name.startswith("left_") and any(x in name for x in ("shoulder","elbow","wrist"))))
            check=bool(pose_ok and final_error<.08 and max_root_drift<.01 and (command["name"]!="right hand up" or inactive_left_error<.05))
            report["phase_metrics"].append({"command":command["name"],"passed":check,"final_target_error_rad":final_error,
                "max_transition_tracking_error_rad":max_error,"max_root_drift_m":max_root_drift,
                "inactive_left_arm_error_rad":inactive_left_error,"wrist_above_shoulder_m":last["wrist_above_shoulder_m"]})
            capture(f"{index:02d}_"+command["name"].replace(" ","_"));save()
        elapsed_sim=world.current_time-start_sim;steps=world.current_time_step_index-start_step
        report.update(phase="checks_complete",physics_steps=steps,simulated_seconds=elapsed_sim,
            physics_time_advanced=bool(steps==400*len(sequence) and abs(elapsed_sim-2*len(sequence))<1e-5),
            passed=bool(all(item["passed"] for item in report["phase_metrics"]) and steps==400*len(sequence)),visual_review="pending")
        (output/"trajectory.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        write_artifacts(output,report,rows)
        code=0 if report["passed"] else 1;save()
    except BaseException as error:
        report.update(phase="error",passed=False,error=str(error),traceback=traceback.format_exc());save()
    finally:
        if world is not None:
            try:world.stop()
            except Exception as error:report["stop_error"]=str(error);code=1;save()
        if app is not None:
            report["shutdown_requested_seconds"]=round(time.perf_counter()-started,3);save()
            app.close(wait_for_replicator=False,exit_code=code)
        faulthandler.cancel_dump_traceback_later()
    return code


if __name__=="__main__":raise SystemExit(main())
