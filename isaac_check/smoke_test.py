"""Finite, local-only Isaac Sim startup and falling-cube smoke check.

Run using C:\\isaacsim\\python.bat, not the hackathon pixi environment.
No Unitree SDK, DDS, ROS bridge, robot commands or downloaded assets.
"""
import json
import os
from pathlib import Path
import threading
import time
import traceback

OUT = Path(__file__).resolve().parent
REPORT = OUT / "result.json"
START = time.perf_counter()
report = {"phase": "starting", "pid": os.getpid(), "tests": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save():
    report["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    temp = REPORT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(REPORT)


def deadline():
    report["phase"] = "time_limit"
    report["note"] = "Stopped after 180 seconds to respect the short user time budget."
    save()
    os._exit(124)


save()
timer = threading.Timer(180, deadline)
timer.daemon = True
timer.start()
app = None
exit_code = 0
try:
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True,
        "width": 320,
        "height": 240,
        "multi_gpu": False,
        "limit_cpu_threads": 4,
        "renderer": "MinimalRendering",
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
        "fast_shutdown": True,
        "shutdown_watchdog_timeout": 10,
        "extra_args": ["--/app/settings/persistent=false"],
    })
    report["tests"]["startup"] = {"passed": True, "seconds": round(time.perf_counter() - START, 2)}
    report["phase"] = "empty_stage"
    save()
    for _ in range(10):
        app.update()
    report["tests"]["empty_stage_updates"] = {"passed": True, "updates": 10}
    save()

    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, GroundPlane
    from isaacsim.core.api.materials import PhysicsMaterial

    report["phase"] = "physics"
    save()
    world = World(stage_units_in_meters=1.0, backend="numpy", device="cpu")
    material = PhysicsMaterial(prim_path="/World/PhysicsMaterial", restitution=0.0)
    world.scene.add(GroundPlane(prim_path="/World/Floor", size=5.0, physics_material=material))
    cube = world.scene.add(DynamicCuboid(
        prim_path="/World/Cube", name="test_cube", position=np.array([0.0, 0.0, 1.0]),
        size=0.2, mass=1.0, color=np.array([0.05, 0.6, 0.5]), physics_material=material,
    ))
    world.reset()
    initial = cube.get_world_pose()[0].tolist()
    minimum_z = initial[2]
    for _ in range(120):
        world.step(render=False)
        minimum_z = min(minimum_z, float(cube.get_world_pose()[0][2]))
    final = cube.get_world_pose()[0].tolist()
    passed = bool(np.isfinite(final).all() and initial[2] > 0.9 and 0.05 < final[2] < 0.2)
    report["tests"]["falling_cube"] = {
        "passed": passed, "steps": 120, "initial_position_m": initial,
        "final_position_m": final, "minimum_z_m": minimum_z, "physics_device": "cpu",
    }
    world.stop()
    app.context.get_stage().GetRootLayer().Export(str(OUT / "minimal_scene.usda"))
    report["phase"] = "checks_complete" if passed else "physics_check_failed"
    report["not_tested"] = ["GUI", "camera/RTX image rendering", "G1 model loading", "G1 high-level API integration"]
    exit_code = 0 if passed else 1
    save()
except BaseException as exc:
    report["phase"] = "error"
    report["error_type"] = type(exc).__name__
    report["error"] = str(exc)
    report["traceback"] = traceback.format_exc()
    exit_code = 1
    save()
finally:
    if app is not None:
        app.close(wait_for_replicator=False, exit_code=exit_code)
    timer.cancel()
raise SystemExit(exit_code)
