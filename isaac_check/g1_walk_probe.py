"""Short, simulator-only portability probe of Unitree's G1 velocity policy.

Uses the official 29-DOF USD, CPU PhysX and CPU ONNX inference. This is a
local adapter, not Unitree's full Isaac Lab environment or a high-level RPC
server. There is no SDK/DDS import and nothing can be sent to a physical G1.
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=ROOT / "runs/g1_walk")
parser.add_argument("--scenario", choices=("short", "stationary", "forward", "turn"), default="short")
parser.add_argument("--gains", choices=("deployment", "training"), default="deployment")
parser.add_argument("--speed", type=float, default=.2, help="Forward velocity in m/s, within deployment limits")
args = parser.parse_args()
if not 0 < args.speed <= 1:
    parser.error("--speed must be positive and at most 1 m/s")
SCHEDULES = {
    "short": [("stationary", 2, [0, 0, 0]), ("forward", 3, [args.speed, 0, 0])],
    "stationary": [("stationary", 8, [0, 0, 0])],
    "forward": [("stationary", 2, [0, 0, 0]), ("forward", 8, [args.speed, 0, 0]), ("stop", 4, [0, 0, 0])],
    "turn": [("stationary", 2, [0, 0, 0]), ("turn", 6, [0, 0, .15]), ("stop", 4, [0, 0, 0])],
}
schedule, end = [], 0
for name, duration, command in SCHEDULES[args.scenario]:
    schedule.append({"name": name, "start_s": end, "end_s": end + duration, "command": command})
    end += duration
TOTAL_CONTROL_STEPS = round(end / .02)
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
POLICY = ROOT / "policies/unitree_g1_29dof_velocity_v0"
SOURCE = POLICY / "model/g1_29dof_rev_1_0.usd"
START = time.perf_counter()
report = {"phase": "starting", "pid": os.getpid(), "source": str(SOURCE),
          "robot_connected": False, "robot_commands_sent": False, "sdk_or_dds_used": False,
          "scope": "simulator portability probe; not real robot or full training-environment validation",
          "scenario": args.scenario, "gain_profile": args.gains,
          "physics_dt": 0.005, "control_dt": 0.02,
          "schedule": schedule,
          "diagnostic_criteria": {"upright_min_height_m": .55, "upright_min_up_z": .85,
             "stationary_or_stop_tail_speed_m_s": .08, "tracking_ratio_range": [.5, 1.5],
             "forward_tail_abs_yaw_rate_limit_rad_s": .08, "forward_tail_abs_lateral_velocity_limit_m_s": .08,
             "tail_window_seconds": 2, "note": "local smoke-test criteria, not certified robot performance"}}


def save():
    report["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (OUT / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


save()
faulthandler.enable()
faulthandler.dump_traceback_later(240, exit=True)
app = world = None
code = 1
try:
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 800, "height": 640,
        "multi_gpu": False, "limit_cpu_threads": 4, "renderer": "RealTimePathTracing",
        "enable_crashreporter": False, "shutdown_watchdog_timeout": 120,
        "extra_args": ["--/app/settings/persistent=false", "--/persistent/app/usd/muteUsdDiagnostics=false"]})
    import numpy as np
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import GroundPlane
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.rendering_manager import ViewportManager
    from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async, capture_viewport_to_file
    import omni.kit.renderer_capture
    from g1_policy_runtime import G1VelocityPolicy
    import cv2

    policy = G1VelocityPolicy(POLICY)
    report["policy_input_size"] = policy.input_size
    report["opencv_version"] = cv2.__version__
    report["phase"] = "loading_model"
    save()
    world = World(stage_units_in_meters=1, backend="numpy", device="cpu", physics_dt=.005, rendering_dt=.02)
    context = world.get_physics_context()
    context.enable_gpu_dynamics(False)
    context.set_broadphase_type("MBP")
    context.set_solver_type("TGS")
    context.set_gravity(-9.81)
    stage = app.context.get_stage()
    root = UsdGeom.Xform.Define(stage, "/World/G1").GetPrim()
    root.GetReferences().AddReference(str(SOURCE))
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError("Expected one articulation root: " + str([str(p.GetPath()) for p in roots]))
    articulation_root = roots[0]
    art_api = PhysxSchema.PhysxArticulationAPI.Apply(articulation_root)
    art_api.CreateEnabledSelfCollisionsAttr(True)
    art_api.CreateSolverPositionIterationCountAttr(8)
    art_api.CreateSolverVelocityIterationCountAttr(4)
    for prim in prims:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateLinearDampingAttr(0)
            body.CreateAngularDampingAttr(0)
            body.CreateMaxDepenetrationVelocityAttr(1)
    mat = PhysicsMaterial("/World/PhysicsMaterial", static_friction=1., dynamic_friction=1., restitution=0.)
    world.scene.add(GroundPlane("/World/Floor", size=10, z_position=0, physics_material=mat))
    robot = world.scene.add(SingleArticulation(str(articulation_root.GetPath()), name="g1_policy_probe", reset_xform_properties=False))
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(700)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2200)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25, -30, -35))
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateFocalLengthAttr(30)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
    ViewportManager.set_camera_view(camera, eye=[2.7, -3.5, 1.8], target=[.25, 0, .75])
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No viewport")
    viewport.set_texture_resolution((800, 640))
    viewport.camera_path = camera.GetPath()
    report["composition_errors"] = [str(e) for e in stage.GetCompositionErrors()]
    if report["composition_errors"]:
        raise RuntimeError("Model has composition errors")
    world.reset()
    names = list(robot.dof_names)
    if len(names) != 29 or set(names) != set(policy.joint_names):
        raise RuntimeError("Expected exactly the policy's 29 named joints")
    indices = np.array([names.index(name) for name in policy.joint_names], dtype=np.int32)
    default = np.zeros(29, dtype=np.float32)
    kp = default.copy()
    kd = default.copy()
    default[indices] = policy.default_positions
    kp[indices], kd[indices] = policy.kp, policy.kd
    if args.gains == "training":
        for i, name in enumerate(names):
            if name in ("waist_roll_joint", "waist_pitch_joint"):
                kp[i] = 40.
            if any(part in name for part in ("shoulder", "elbow", "wrist")):
                kd[i] = 1.
    robot.set_joint_positions(default)
    robot.set_joint_velocities(np.zeros(29, dtype=np.float32))
    robot.set_world_pose(position=np.array([0, 0, .8]), orientation=np.array([1., 0, 0, 0]))
    robot.get_articulation_controller().set_gains(kps=kp, kds=kd, save_to_usd=False)
    # Velocity-task implicit actuator limits from Unitree's pinned source. The
    # deployment YAML supplies gains; they differ from some training defaults.
    effort, velocity = [], []
    for name in names:
        if "hip_roll" in name or "knee" in name:
            effort.append(139.); velocity.append(20.)
        elif "hip_pitch" in name or "hip_yaw" in name or name == "waist_yaw_joint":
            effort.append(88.); velocity.append(32.)
        elif "wrist_pitch" in name or "wrist_yaw" in name:
            effort.append(5.); velocity.append(22.)
        else:
            effort.append(25.); velocity.append(37.)
    view = robot._articulation_view
    view.set_armatures(np.full((1, 29), .01, dtype=np.float32))
    view.set_max_efforts(np.array([effort], dtype=np.float32))
    view.set_max_joint_velocities(np.array([velocity], dtype=np.float32))
    foot_indices = {name: view.get_body_index(name) for name in view.body_names if name in ("left_ankle_roll_link", "right_ankle_roll_link")}
    if len(foot_indices) != 2:
        raise RuntimeError("Expected two ankle roll links for measured foot motion")

    def observe(command):
        pos, quat = robot.get_world_pose()
        w, x, y, z = np.asarray(quat, dtype=float)
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        q = np.asarray(robot.get_joint_positions())[indices]
        qd = np.asarray(robot.get_joint_velocities())[indices]
        inputs = (rotation.T @ np.asarray(robot.get_angular_velocity()),
                  rotation.T @ np.array([0., 0., -1.]), command, q, qd)
        return inputs, np.asarray(pos), rotation

    images = []

    def capture(name):
        world.pause()
        position, _ = robot.get_world_pose()
        # Keep the moving robot visible; captures do not advance physics.
        focus = np.asarray(position, dtype=float)
        ViewportManager.set_camera_view(camera, eye=(focus + [2.7, -3.5, 1.05]).tolist(), target=focus.tolist())
        for _ in range(12):
            app.update()
        output = OUT / (name + ".png")

        async def save_frame():
            await next_viewport_frame_async(viewport)
            job = capture_viewport_to_file(viewport, file_path=str(output))
            if not await job.wait_for_result(completion_frames=10):
                raise RuntimeError("Viewport capture failed")
            omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()

        app.run_coroutine(save_frame())
        images.append(output.name)
        world.play()

    # Flush teleported PhysX poses to the renderer with one held-pose step.
    # Otherwise the first paused screenshot can show stale USD transforms.
    robot.apply_action(ArticulationAction(joint_positions=default))
    world.step(render=False)
    policy.reset(*observe(np.zeros(3))[0])
    report.update({"phase": "policy_rollout", "runtime_dof_names": names,
                   "policy_joint_indices": indices.tolist(), "images": images,
                   "gain_source": "official deploy.yaml" if args.gains == "deployment" else "pinned UNITREE_G1_29DOF_CFG training gains",
                   "runtime_kp": kp.tolist(), "runtime_kd": kd.tolist(), "foot_link_indices": foot_indices,
                   "limits_and_armature_source": "pinned UNITREE_G1_29DOF_CFG",
                   "gravity": -9.81, "self_collision": True,
                   "initial_pose_sync_steps": 1})
    save()
    capture("00_initial")
    start_step = world.current_time_step_index
    start_sim_time = world.current_time
    trajectory = []
    fell = False
    _, initial_position, _ = observe(np.zeros(3))
    for control_step in range(TOTAL_CONTROL_STEPS):
        phase = next(p for p in schedule if p["start_s"] <= control_step * .02 < p["end_s"])
        command = np.array(phase["command"], dtype=float)
        inputs, _, _ = observe(command)
        action, targets = policy.step(*inputs)
        robot.apply_action(ArticulationAction(joint_positions=targets, joint_indices=indices))
        for _ in range(4):
            world.step(render=False)
        observed, pos, rotation = observe(command)
        if not np.isfinite(pos).all() or not np.isfinite(rotation).all():
            raise RuntimeError("Non-finite root state")
        linear_world = np.asarray(robot.get_linear_velocity())
        link_poses = np.asarray(view._physics_view.get_link_transforms())[0]
        trajectory.append({"t": round((control_step + 1) * .02, 4), "phase": phase["name"], "command": command.tolist(),
                           "position_m": pos.tolist(), "up_z": float(rotation[2, 2]),
                           "yaw_rad": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                           "linear_velocity_world_m_s": linear_world.tolist(),
                           "linear_velocity_body_m_s": (rotation.T @ linear_world).tolist(),
                           "angular_velocity_body_rad_s": observed[0].tolist(),
                           "feet_world_m": {name: link_poses[index, :3].tolist() for name, index in foot_indices.items()},
                           "joint_positions_policy_order_rad": observed[3].tolist(),
                           "action_abs_max": float(np.max(np.abs(action)))})
        if pos[2] < .35 or rotation[2, 2] < .5:
            fell = True
            break
        if control_step + 1 == round(phase["end_s"] / .02):
            capture(f"{schedule.index(phase) + 1:02d}_after_{phase['name']}")
    capture("99_final")
    (OUT / "trajectory.json").write_text(json.dumps(trajectory, indent=2), encoding="utf-8")
    forward_samples = [s for s in trajectory if s["phase"] == "forward"]
    forward_start = trajectory[99]["position_m"] if forward_samples and len(trajectory) >= 100 else None
    forward_dx = forward_samples[-1]["position_m"][0] - forward_start[0] if forward_samples else None
    time_steps = world.current_time_step_index - start_step
    phase_metrics = []
    for phase in schedule:
        samples = [s for s in trajectory if s["phase"] == phase["name"]]
        if not samples:
            continue
        tail = [s for s in samples if s["t"] > phase["end_s"] - 2]
        if not tail:
            tail = samples
        mean_v = np.mean([s["linear_velocity_body_m_s"] for s in tail], axis=0)
        mean_omega = np.mean([s["angular_velocity_body_rad_s"] for s in tail], axis=0)
        speeds = [np.linalg.norm(s["linear_velocity_body_m_s"][:2]) for s in tail]
        foot_ranges = {name: np.ptp([s["feet_world_m"][name] for s in tail], axis=0).tolist() for name in foot_indices}
        upright = all(s["position_m"][2] >= .55 and s["up_z"] >= .85 for s in samples)
        complete = samples[-1]["t"] == phase["end_s"]
        if phase["name"] == "forward":
            tracking = .5 <= mean_v[0] / args.speed <= 1.5
            direction_tracking = abs(mean_v[1]) < .08 and abs(mean_omega[2]) < .08
        elif phase["name"] == "turn":
            tracking = .5 <= mean_omega[2] / .15 <= 1.5
            direction_tracking = None
        else:
            tracking = np.mean(speeds) < .08 and abs(mean_omega[2]) < .08
            direction_tracking = None
        preceding = [s for s in trajectory if s["t"] <= phase["start_s"]]
        phase_start_position = np.asarray(preceding[-1]["position_m"]) if preceding else initial_position
        phase_metrics.append({"name": phase["name"], "complete": complete, "upright": upright,
             "displacement_world_m": (np.asarray(samples[-1]["position_m"]) - phase_start_position).tolist(),
             "mean_tail_linear_velocity_body_m_s": mean_v.tolist(),
             "mean_tail_angular_velocity_body_rad_s": mean_omega.tolist(),
             "mean_tail_planar_speed_m_s": float(np.mean(speeds)),
             "tail_foot_position_range_xyz_m": foot_ranges,
             "tail_tracking_passed": bool(tracking),
             "direction_tracking_passed": bool(direction_tracking) if direction_tracking is not None else None,
             "passed": bool(complete and upright and tracking)})
    report.update({"phase": "checks_complete", "control_steps": len(trajectory),
                   "observed_physics_steps": time_steps,
                   "observed_simulated_seconds": world.current_time - start_sim_time,
                   "fell_or_excessively_tilted": fell,
                   "final_position_m": trajectory[-1]["position_m"],
                   "forward_phase_dx_m": forward_dx,
                   "stationary_phase_position_m": forward_start,
                   "min_base_height_m": min(s["position_m"][2] for s in trajectory),
                   "min_up_z": min(s["up_z"] for s in trajectory),
                   "phase_metrics": phase_metrics,
                   "short_walk_check_passed": (not fell and len(trajectory) == 250 and forward_dx >= .15 and time_steps == 1000) if args.scenario == "short" else None,
                   "scenario_checks_passed": not fell and len(trajectory) == TOTAL_CONTROL_STEPS and time_steps == TOTAL_CONTROL_STEPS * 4 and all(p["passed"] for p in phase_metrics),
                   "direction_tracking_checked": args.scenario in ("short", "forward"),
                   "direction_tracking_passed": all(p["direction_tracking_passed"] is not False for p in phase_metrics) if args.scenario in ("short", "forward") else None,
                   "limitations": ["local port, not full Isaac Lab environment", "one run per configuration", "foot link trajectories are not contact-force or gait certification", "no physical or high-level API validation"]})
    report["all_diagnostic_checks_passed"] = report["scenario_checks_passed"] and report["direction_tracking_passed"] is not False and report["short_walk_check_passed"] is not False
    code = 0 if report["all_diagnostic_checks_passed"] else 1
    save()
except BaseException as exc:
    report.update({"phase": "error", "error": str(exc), "traceback": traceback.format_exc()})
    save()
finally:
    if world is not None:
        world.stop()
    if app is not None:
        report["shutdown_requested_at_seconds"] = round(time.perf_counter() - START, 2)
        save()
        app.close(wait_for_replicator=False, exit_code=code)
    faulthandler.cancel_dump_traceback_later()
raise SystemExit(code)
