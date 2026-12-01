"""Read the bundled G1 USD in Isaac Sim; do not simulate or send commands."""
import json
import os
from pathlib import Path
import threading
import time
import traceback

OUT = Path(__file__).resolve().parent
SOURCE = Path(r"C:\isaacsim\exts\isaacsim.asset.transformer.rules\data\tests\G1\g1.usda")
START = time.perf_counter()
result = {"phase": "starting", "pid": os.getpid(), "source": str(SOURCE), "robot_commands_sent": False}


def save():
    result["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (OUT / "g1-result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def stop():
    result["phase"] = "time_limit"
    save()
    os._exit(124)


save()
timer = threading.Timer(100, stop)
timer.daemon = True
timer.start()
app = None
code = 1
try:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240,
        "multi_gpu": False, "limit_cpu_threads": 4, "renderer": "MinimalRendering",
        "disable_viewport_updates": True, "enable_crashreporter": False,
        "shutdown_watchdog_timeout": 10, "extra_args": ["--/app/settings/persistent=false"]})
    from pxr import Usd, UsdGeom

    result["phase"] = "loading_g1"
    save()
    opened = app.context.open_stage(str(SOURCE))
    for _ in range(10):
        app.update()
    stage = app.context.get_stage()
    errors = [str(error) for error in stage.GetCompositionErrors()]
    # The bundled model uses instanceable geometry. A default Traverse() omits
    # its instance proxies and incorrectly reports zero visual meshes.
    prims = list(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
    meshes = [str(prim.GetPath()) for prim in prims if prim.IsA(UsdGeom.Mesh)]
    root = stage.GetDefaultPrim()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(root).ComputeAlignedRange()
    passed = bool(opened and root and len(meshes) > 0 and not errors)
    result.update({"phase": "checks_complete", "passed": passed,
        "default_prim": str(root.GetPath()), "mesh_count": len(meshes),
        "instance_count": sum(prim.IsInstance() for prim in prims),
        "bounds_size_m": list(bounds.GetSize()), "composition_errors": errors,
        "usd_layers": len(stage.GetUsedLayers()),
        "not_tested": ["rendered appearance", "walking or joint control", "Unitree high-level API compatibility"]})
    code = 0 if passed else 1
    save()
except BaseException as exc:
    result.update({"phase": "error", "error": str(exc), "traceback": traceback.format_exc()})
    save()
finally:
    if app is not None:
        app.close(wait_for_replicator=False, exit_code=code)
    timer.cancel()
raise SystemExit(code)
