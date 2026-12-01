"""Render the NVIDIA catalog G1 and inventory its joints, without robot control.

Run with C:\\isaacsim\\python.bat. This script never starts a physics timeline,
imports Unitree SDK, or opens a DDS connection. Output is local to runs/.
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "runs" / "g1_latest"))
parser.add_argument("--renderer", choices=["MinimalRendering", "RealTimePathTracing"], default="RealTimePathTracing")
parser.add_argument("--timeout", type=int, default=600, help="Overall watchdog seconds; includes initial shader compilation")
parser.add_argument("--source", default="official", help="official NVIDIA asset catalog, or a USD path/URL")
args = parser.parse_args()
OUT = Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = args.source
START = time.perf_counter()
result = {"phase": "starting", "pid": os.getpid(), "source": str(SOURCE),
          "robot_commands_sent": False, "physics_timeline_started": False,
          "renderer": args.renderer, "minimal_shading_mode": 2,
          "resolution": [640, 640], "shutdown_watchdog_seconds": 120}


def save():
    result["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


save()
faulthandler.enable()
faulthandler.dump_traceback_later(args.timeout, exit=True)
app = None
code = 1
try:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 640,
        "multi_gpu": False, "limit_cpu_threads": 4, "renderer": args.renderer,
        "minimal_shading_mode": 2, "disable_viewport_updates": False,
        "enable_crashreporter": False, "fast_shutdown": True,
        "shutdown_watchdog_timeout": 120,
        "extra_args": ["--/app/settings/persistent=false"]})
    result["startup_seconds"] = round(time.perf_counter() - START, 2)
    result["phase"] = "loading_model"
    save()
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    from isaacsim.core.rendering_manager import ViewportManager
    from omni.kit.viewport.utility import (
        get_active_viewport, next_viewport_frame_async, capture_viewport_to_file,
    )
    import omni.kit.renderer_capture

    if SOURCE == "official":
        from isaacsim.storage.native import get_assets_root_path
        asset_root = get_assets_root_path()
        if not asset_root:
            raise RuntimeError("NVIDIA asset catalog is unavailable")
        SOURCE = asset_root + "/Isaac/Robots/Unitree/G1/g1.usd"
    result["source"] = SOURCE
    save()

    # Reference only the model's default prim, avoiding the source's saved
    # viewport cameras/render products. The original asset stays unchanged.
    stage = app.context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    root = UsdGeom.Xform.Define(stage, "/World/G1").GetPrim()
    if not root.GetReferences().AddReference(str(SOURCE)):
        raise RuntimeError("Could not reference the G1 asset")
    for _ in range(10):
        app.update()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(root).ComputeAlignedRange()
    lo, hi = bounds.GetMin(), bounds.GetMax()
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    mesh_faces = [{"path": str(p.GetPath()), "faces": len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get() or [])} for p in prims if p.IsA(UsdGeom.Mesh)]
    joints = []
    for prim in prims:
        if prim.IsA(UsdPhysics.Joint):
            row = {"path": str(prim.GetPath()), "name": prim.GetName(), "type": prim.GetTypeName()}
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joint = UsdPhysics.RevoluteJoint(prim)
                row.update({"axis": joint.GetAxisAttr().Get(),
                            "lower_degrees": joint.GetLowerLimitAttr().Get(),
                            "upper_degrees": joint.GetUpperLimitAttr().Get()})
            joints.append(row)
    (OUT / "joints.json").write_text(json.dumps(joints, indent=2), encoding="utf-8")
    result.update({"bounds_min_m": list(lo), "bounds_max_m": list(hi),
                   "bounds_size_m": list(bounds.GetSize()),
                   "mesh_count": sum(p.IsA(UsdGeom.Mesh) for p in prims),
                   "mesh_face_count_total": sum(m["faces"] for m in mesh_faces),
                   "mesh_face_count_range": [min(m["faces"] for m in mesh_faces), max(m["faces"] for m in mesh_faces)],
                   "joint_count": len(joints),
                   "joint_type_counts": {kind: sum(j["type"] == kind for j in joints) for kind in sorted({j["type"] for j in joints})},
                   "variants": {name: root.GetVariantSet(name).GetVariantSelection() for name in root.GetVariantSets().GetNames()},
                   "composition_errors": [str(e) for e in stage.GetCompositionErrors()]})

    # Simple local floor and lights; no external assets or physics are needed.
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], lo[2] - 0.025))
    floor.AddScaleOp().Set(Gf.Vec3f(200, 200, 0.05))
    mat = UsdShade.Material.Define(stage, "/World/Looks/Floor")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Floor/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    from pxr import Sdf
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.19, 0.23, 0.28))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat)
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(700)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2200)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25, -30, -35))
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateFocalLengthAttr(45)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000))
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport available in headless mode")
    viewport.updates_enabled = True
    viewport.set_texture_resolution((640, 640))
    viewport.camera_path = camera.GetPath()
    result["phase"] = "rendering"
    save()
    images = []
    for name, offset in [("g1_three_quarter", [2.4, -1.7, 0.55]), ("g1_front", [2.9, 0, 0.12])]:
        ViewportManager.set_camera_view(camera, eye=[center[i] + offset[i] for i in range(3)], target=center)
        for _ in range(35):
            app.update()
        path = OUT / (name + ".png")

        async def capture():
            await next_viewport_frame_async(viewport)
            job = capture_viewport_to_file(viewport, file_path=str(path))
            if not await job.wait_for_result(completion_frames=30):
                raise RuntimeError("Viewport capture did not complete")
            omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()

        app.run_coroutine(capture())
        if not path.exists() or path.stat().st_size < 1000:
            raise RuntimeError("Capture missing or unexpectedly small: " + str(path))
        images.append({"file": path.name, "bytes": path.stat().st_size})
        result["images"] = images
        save()
    stage.GetRootLayer().Export(str(OUT / "g1_scene.usda"))
    # A local geometry snapshot for this installed Isaac Sim. Any remaining
    # external materials still use their original resolver paths.
    stage.Flatten().Export(str(OUT / "g1_scene_flat.usdc"))
    result.update({"phase": "checks_complete", "structural_checks_passed": not result["composition_errors"] and result["mesh_count"] > 0 and result["joint_count"] > 0,
                   "image_files_written": True, "visual_review": "pending human or assistant image inspection",
                   "not_tested": ["articulation actuation", "balance or walking", "high-level API execution", "physical G1"]})
    code = 0 if result["structural_checks_passed"] else 1
    save()
except BaseException as exc:
    result.update({"phase": "error", "passed": False, "error": str(exc), "traceback": traceback.format_exc()})
    save()
finally:
    if app is not None:
        result["shutdown_requested_at_seconds"] = round(time.perf_counter() - START, 2)
        save()
        # Keep the installed default 120s shutdown watchdog. The process exit
        # code is recorded separately by the launcher, never inferred from PNGs.
        app.close(wait_for_replicator=False, exit_code=code)
    faulthandler.cancel_dump_traceback_later()
raise SystemExit(code)
