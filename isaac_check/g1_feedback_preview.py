"""Replay application feedback states as an Isaac Sim status lamp.

The G1 stays in its saved pose. Lamp changes are display feedback, not a
reproduction of built-in robot gestures. No Unitree SDK or DDS is used.
"""
import argparse
import faulthandler
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "gesture_lab"))
from feedback_demo import run_scenarios

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=ROOT / "runs/g1_feedback")
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / "runs/g1_official/g1_scene_flat.usdc"
START = time.perf_counter()
report = {"phase": "starting", "pid": os.getpid(), "source": str(SOURCE),
          "robot_connected": False, "api_called": False, "physics_timeline_started": False,
          "g1_joint_animation": False, "status_lamp_only": True}


def save():
    report["elapsed_seconds"] = round(time.perf_counter() - START, 2)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


save()
faulthandler.enable()
faulthandler.dump_traceback_later(240, exit=True)
app = None
code = 1
try:
    scenarios = run_scenarios()
    if not scenarios["passed"]:
        raise RuntimeError("Feedback scenario validation failed")
    (OUT / "scenarios.json").write_text(json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf-8")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 800, "height": 640,
        "multi_gpu": False, "limit_cpu_threads": 4, "renderer": "RealTimePathTracing",
        "display_options": 0, "enable_crashreporter": False,
        "shutdown_watchdog_timeout": 120, "open_usd": str(SOURCE),
        "extra_args": ["--/app/settings/persistent=false"]})
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from isaacsim.core.rendering_manager import ViewportManager
    from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async, capture_viewport_to_file
    import omni.kit.renderer_capture

    stage = app.context.get_stage()
    robot = stage.GetPrimAtPath("/World/G1")
    if not robot.IsValid():
        raise RuntimeError("Saved scene has no G1")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(robot).ComputeAlignedRange()
    lo, hi = bounds.GetMin(), bounds.GetMax()
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
    camera.CreateFocalLengthAttr(35)
    target = [center[0], center[1] - 0.18, center[2]]
    ViewportManager.set_camera_view(camera, eye=[target[0] + 3.3, target[1] - 2.2, target[2] + 0.7], target=target)
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport")
    viewport.updates_enabled = True
    viewport.set_texture_resolution((800, 640))
    viewport.camera_path = camera.GetPath()
    lamp = UsdGeom.Sphere.Define(stage, "/World/FeedbackLamp")
    lamp.CreateRadiusAttr(0.12)
    lamp.AddTranslateOp().Set(Gf.Vec3d(center[0] + 0.05, center[1] - 0.65, lo[2] + 0.9))
    post = UsdGeom.Cylinder.Define(stage, "/World/FeedbackPost")
    post.CreateRadiusAttr(0.025)
    post.CreateHeightAttr(0.8)
    post.AddTranslateOp().Set(Gf.Vec3d(center[0] + 0.05, center[1] - 0.65, lo[2] + 0.4))
    material = UsdShade.Material.Define(stage, "/World/Looks/Feedback")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Feedback/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    emission = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(lamp.GetPrim()).Bind(material)
    colors = {"awaiting_confirmation": (1.0, 0.48, 0.02), "confirmed": (0.03, 0.8, 0.12),
              "rejected": (0.08, 0.35, 1.0), "cancelled": (0.85, 0.06, 0.05),
              "timeout": (0.85, 0.06, 0.05), "feedback_failed": (0.55, 0.05, 0.9)}
    selected = [("candidate", "候補を復唱し、人の確認を待つ", scenarios["cases"][0]["steps"][0])]
    selected.extend((case["name"], case["title"], case["steps"][-1]) for case in scenarios["cases"])
    shots = []
    report.update({"phase": "rendering_feedback", "scenario_checks_passed": True,
                   "composition_errors": [str(e) for e in stage.GetCompositionErrors()],
                   "resolution": [800, 640], "shots": shots})
    save()
    for index, (name, title, step) in enumerate(selected, 1):
        state = step["snapshot"]["state"]
        color = Gf.Vec3f(*colors[state])
        diffuse.Set(color)
        emission.Set(color * 0.25)
        lamp.GetPrim().SetCustomDataByKey("feedback_state", state)
        lamp.GetPrim().SetCustomDataByKey("simulated_only", True)
        lamp.GetPrim().SetCustomDataByKey("message", step["snapshot"]["message"])
        for _ in range(15):
            app.update()
        output = OUT / f"{index:02d}_{name}.png"

        async def capture():
            await next_viewport_frame_async(viewport)
            job = capture_viewport_to_file(viewport, file_path=str(output))
            if not await job.wait_for_result(completion_frames=10):
                raise RuntimeError("Capture failed")
            omni.kit.renderer_capture.acquire_renderer_capture_interface().wait_async_capture()

        app.run_coroutine(capture())
        if not output.is_file() or output.stat().st_size < 1000:
            raise RuntimeError("Screenshot is missing")
        shots.append({"name": name, "title": title, "file": output.name, "state": state,
                      "message": step["snapshot"]["message"],
                      "gesture_request": step["snapshot"]["gesture_request"],
                      "lamp_color_rgb": list(colors[state]), "snapshot": step["snapshot"]})
        save()
    cards = []
    for shot in shots:
        gesture = shot["gesture_request"] or "なし"
        cards.append(f'<article><img src="{shot["file"]}" alt="G1と状態ランプ"><div><h2>{html.escape(shot["title"])}</h2><p class="state">{shot["state"]}</p><p>{html.escape(shot["message"])}</p><p>模擬ジェスチャー要求：{html.escape(gesture)}</p></div></article>')
    document = '''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 模擬応答の確認</title><style>
body{font:16px/1.65 "Yu Gothic UI",sans-serif;background:#101923;color:#e5edf2;margin:0;padding:32px;max-width:1280px;margin:auto}
h1{font-size:30px;margin:0}header{margin-bottom:30px}.sub{color:#b9ccd6}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:24px}
article{background:#1b2936;border-radius:12px;overflow:hidden}article img{width:100%;display:block}article div{padding:12px 24px 22px}h2{font-size:20px;margin:6px 0}.state{font-family:monospace;color:#8fd7ce}a{color:#89d7e8}footer{margin-top:28px}
</style><header><h1>G1 模擬応答の確認</h1><p class="sub">2026年11月28日 · 合成入力7シナリオ · Isaac Simによる状態表示</p>
<p>G1モデルは静止しています。横のランプはアプリの状態を示す説明用表示です。発話文とジェスチャー要求は模擬応答で、SDK通信・実機動作・歩行は行っていません。</p>
<p>黄：確認待ち / 緑：人の確認を受付 / 青：訂正 / 赤：取消・期限切れ / 紫：模擬応答失敗</p></header><main>'''
    document += "\n".join(cards)
    document += '</main><footer><a href="scenarios.json">全イベントと検査結果</a> · <a href="result.json">描画記録</a></footer></html>'
    (OUT / "index.html").write_text(document, encoding="utf-8")
    report.update({"phase": "checks_complete", "passed": not report["composition_errors"] and len(shots) == 8,
                   "visual_review": "pending image inspection", "saved_scene_reopened": True})
    code = 0 if report["passed"] else 1
    save()
except BaseException as exc:
    report.update({"phase": "error", "passed": False, "error": str(exc), "traceback": traceback.format_exc()})
    save()
finally:
    if app is not None:
        report["shutdown_requested_at_seconds"] = round(time.perf_counter() - START, 2)
        save()
        app.close(wait_for_replicator=False, exit_code=code)
    faulthandler.cancel_dump_traceback_later()
raise SystemExit(code)
