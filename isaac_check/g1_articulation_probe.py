"""Local G1 articulation initialization and zero-gravity pose-hold probe.

Use the installed C:\\isaacsim\\python.bat. This is an in-simulator PhysX
joint-state check, not walking, balance, a registered G1 gesture, or a test of
the Unitree high-level API. It never imports the SDK or opens DDS channels.
The source scene is only read. No stage or source asset is saved or modified.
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
parser.add_argument("--source", type=Path, default=ROOT / "runs/g1_official/g1_scene_flat.usdc")
parser.add_argument("--output", type=Path, default=ROOT / "runs/g1_articulation")
parser.add_argument("--steps", type=int, default=60)
args = parser.parse_args()
if not 1 <= args.steps <= 240:
    parser.error("--steps must be in [1, 240]")
SOURCE = args.source.resolve()
if not SOURCE.is_file():
    parser.error("Source scene does not exist: " + str(SOURCE))
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
START = time.perf_counter()
report = {
    "phase": "starting", "pid": os.getpid(), "source": str(SOURCE),
    "test": "runtime articulation and zero-gravity hold of the reset pose",
    "physics_device": "cpu", "gravity_m_per_s2": 0.0,
    "physics_dt_seconds": 1 / 120, "steps_requested": args.steps,
    "robot_commands_sent": False, "physics_timeline_started": False,
    "not_tested": ["walking", "balance under gravity", "high-level API", "physical G1"],
}


def save():
    report["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (OUT / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


save()
faulthandler.enable()
faulthandler.dump_traceback_later(360, exit=True)
app = None
world = None
exit_code = 1
try:
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True, "width": 320, "height": 240,
        "multi_gpu": False, "limit_cpu_threads": 4,
        "renderer": "MinimalRendering", "disable_viewport_updates": True,
        "enable_crashreporter": False, "fast_shutdown": True,
        "shutdown_watchdog_timeout": 120, "open_usd": str(SOURCE),
        "extra_args": ["--/app/settings/persistent=false", "--/persistent/app/usd/muteUsdDiagnostics=false"],
    })
    import numpy as np
    from pxr import PhysxSchema, Usd, UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction

    report["startup_seconds"] = round(time.perf_counter() - START, 2)
    report["phase"] = "inspecting_articulation"
    stage = app.context.get_stage()
    model = stage.GetPrimAtPath("/World/G1")
    if not model.IsValid():
        raise RuntimeError("Expected /World/G1 in the saved scene")
    prims = list(Usd.PrimRange(model, Usd.TraverseInstanceProxies()))
    roots = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    expected_names = sorted(p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint))
    report["authored_articulation_roots"] = roots
    report["authored_revolute_joint_count"] = len(expected_names)
    report["composition_errors"] = [str(e) for e in stage.GetCompositionErrors()]
    root_path = "/World/G1/pelvis"
    if root_path not in roots:
        if len(roots) != 1:
            raise RuntimeError("Cannot unambiguously identify the G1 articulation root: " + str(roots))
        root_path = roots[0]
    report["articulation_root_used"] = root_path
    # Remove self contacts from this limited pose-hold check. This is a transient
    # simulator setting and does not change any robot file or physical hardware.
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(root_path)).CreateEnabledSelfCollisionsAttr(False)
    save()

    world = World(stage_units_in_meters=1.0, backend="numpy", device="cpu",
                  physics_dt=1 / 120, rendering_dt=1 / 60)
    context = world.get_physics_context()
    context.enable_gpu_dynamics(False)
    context.set_broadphase_type("MBP")
    context.set_gravity(0.0)
    robot = world.scene.add(SingleArticulation(
        prim_path=root_path, name="g1_probe", reset_xform_properties=False,
    ))
    report["phase"] = "initializing_physics"
    report["physics_timeline_started"] = True
    save()
    world.reset()
    if not robot.handles_initialized:
        raise RuntimeError("G1 PhysX articulation handles are not initialized")
    names = list(robot.dof_names)
    initial_q = np.asarray(robot.get_joint_positions(), dtype=float).copy()
    initial_pos, initial_orientation = robot.get_world_pose()
    initial_pos = np.asarray(initial_pos, dtype=float).copy()
    if initial_q.shape != (robot.num_dof,) or not np.isfinite(initial_q).all():
        raise RuntimeError("Invalid initial joint-state vector")
    report.update({
        "phase": "holding_pose", "handles_initialized": True,
        "runtime_dof_count": int(robot.num_dof), "runtime_body_count": int(robot.num_bodies),
        "runtime_dof_names": names, "expected_names_missing": sorted(set(expected_names) - set(names)),
        "unexpected_runtime_names": sorted(set(names) - set(expected_names)),
        "initial_joint_positions_rad": initial_q.tolist(),
        "initial_base_position_m": initial_pos.tolist(),
    })
    save()
    max_drift = 0.0
    max_base_displacement = 0.0
    finite = True
    start_step_index = world.current_time_step_index
    start_sim_time = world.current_time
    for step in range(args.steps):
        # The only target is the pose already observed after reset: no new gesture.
        robot.apply_action(ArticulationAction(joint_positions=initial_q, joint_velocities=np.zeros(robot.num_dof)))
        world.step(render=False)
        q = np.asarray(robot.get_joint_positions(), dtype=float)
        qd = np.asarray(robot.get_joint_velocities(), dtype=float)
        base_pos = np.asarray(robot.get_world_pose()[0], dtype=float)
        finite = bool(np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(base_pos).all())
        if not finite:
            raise RuntimeError("Non-finite physics state at step " + str(step + 1))
        max_drift = max(max_drift, float(np.max(np.abs(q - initial_q))))
        max_base_displacement = max(max_base_displacement, float(np.linalg.norm(base_pos - initial_pos)))
    # These are diagnostic tolerances for this zero-gravity probe, not operating
    # limits or stability guarantees for a physical robot.
    pose_hold_ok = max_drift <= 0.05 and max_base_displacement <= 0.02
    advanced_steps = world.current_time_step_index - start_step_index
    elapsed_sim_time = world.current_time - start_sim_time
    time_advanced = advanced_steps == args.steps and abs(elapsed_sim_time - args.steps / 120) < 1e-6
    articulation_ok = (
        robot.num_dof == 43 and set(names) == set(expected_names)
        and not report["composition_errors"] and finite and time_advanced
    )
    report.update({
        "phase": "checks_complete", "steps_completed": args.steps,
        "simulated_seconds": args.steps / 120, "all_states_finite": finite,
        "observed_physics_steps": advanced_steps, "observed_simulated_seconds": elapsed_sim_time,
        "physics_time_advanced": bool(time_advanced),
        "runtime_articulation_check_passed": bool(articulation_ok),
        "pose_hold_within_tolerance": bool(pose_hold_ok),
        "diagnostic_tolerances": {"joint_drift_rad": 0.05, "base_displacement_m": 0.02},
        "max_joint_drift_rad": max_drift,
        "max_base_displacement_m": max_base_displacement,
        "final_joint_positions_rad": q.tolist(), "final_joint_velocities_rad_s": qd.tolist(),
        "final_base_position_m": base_pos.tolist(),
        "passed": bool(articulation_ok and pose_hold_ok),
    })
    exit_code = 0 if report["passed"] else 1
    save()
except BaseException as exc:
    report.update({"phase": "error", "passed": False, "error": str(exc), "traceback": traceback.format_exc()})
    save()
finally:
    if world is not None:
        try:
            world.stop()
        except Exception as exc:
            report["stop_error"] = str(exc)
            exit_code = 1
            save()
    if app is not None:
        report["shutdown_requested_at_seconds"] = round(time.perf_counter() - START, 2)
        save()
        app.close(wait_for_replicator=False, exit_code=exit_code)
    faulthandler.cancel_dump_traceback_later()
raise SystemExit(exit_code)
