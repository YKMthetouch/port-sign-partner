"""Aggregate existing offline evidence; never run inference, SDK or simulation.

Usage: gesture_lab/.pixi/envs/default/python.exe isaac_check/offline_report.py
Outputs: isaac_check/runs/offline_suite/{index.html,summary.json}
The HTML contains its CSS/SVG and references sibling PNG/JSON evidence files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
WARNINGS = []


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        WARNINGS.append(f"{path.name}: {error}")
        return fallback if fallback is not None else {}


def href(path, root):
    return quote(Path(os.path.relpath(path, root)).as_posix(), safe="/.")


def link(path, root, label):
    return f'<a href="{href(path, root)}">{escape(label)}</a>'


def number(value, places=3):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return f"{value:.{places}f}"
    return "—"


def vector(value, index):
    return value[index] if isinstance(value, (list, tuple)) and len(value) > index else None


def flag(value, good="PASS", bad="未達"):
    label, css = (good, "ok") if value is True else (bad, "bad") if value is False else ("未評価", "unknown")
    return f'<span class="badge {css}">{label}</span>'


def chart(samples, field, index, command_index, title, unit):
    points = []
    for row in samples:
        t, observed, commanded = row.get("t"), vector(row.get(field), index), vector(row.get("command"), command_index)
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (t, observed, commanded)):
            points.append((t, observed, commanded))
    if not points:
        return '<div class="empty">時系列データは未生成です。</div>'
    width, height, left, right, top, bottom = 640, 230, 64, 18, 32, 39
    end = max(points[-1][0], .01)
    low = min(0, *(min(p[1:]) for p in points))
    high = max(0, *(max(p[1:]) for p in points))
    pad = max((high - low) * .08, .02)
    low, high = low - pad, high + pad
    x = lambda t: left + t / end * (width - left - right)
    y = lambda v: top + (high - v) / (high - low) * (height - top - bottom)
    svg = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">', f'<title>{escape(title)}：破線が指令、青線が実測。横軸はシミュレーション秒。</title>', f'<text x="{left}" y="18" class="plot-title">{escape(title)} [{unit}]</text>']
    for step in range(5):
        value = low + (high - low) * step / 4
        yy = y(value)
        svg.append(f'<line x1="{left}" x2="{width-right}" y1="{yy:.2f}" y2="{yy:.2f}" class="grid"/><text x="{left-8}" y="{yy+4:.2f}" text-anchor="end">{value:.2f}</text>')
    for step in range(5):
        t = end * step / 4
        xx = x(t)
        svg.append(f'<text x="{xx:.2f}" y="{height-15}" text-anchor="middle">{t:.1f}</text>')
    for coordinate, css in [(1, "observed"), (2, "command")]:
        path = " ".join(f'{"M" if i == 0 else "L"}{x(p[0]):.2f},{y(p[coordinate]):.2f}' for i, p in enumerate(points))
        svg.append(f'<path d="{path}" class="{css}"/>')
    svg.append(f'<text x="{width-right}" y="{height-1}" text-anchor="end">時間 [s]</text></svg>')
    return "".join(svg)


def collect_case(directory, root):
    result = read_json(directory / "result.json")
    samples = read_json(directory / "trajectory.json", []) if (directory / "trajectory.json").exists() else []
    try:
        exit_code = int((directory / "exit-code.txt").read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        exit_code = None
    phases = []
    schedules = {row["name"]: row for row in result.get("schedule", [])}
    for phase in result.get("phase_metrics", []):
        name = phase.get("name", "unknown")
        schedule = schedules.get(name, {})
        command = schedule.get("command", [])
        phases.append({
            "name": name, "command_vx_m_s": vector(command, 0),
            "observed_tail_vx_m_s": vector(phase.get("mean_tail_linear_velocity_body_m_s"), 0),
            "command_yaw_rad_s": vector(command, 2),
            "observed_tail_yaw_rad_s": vector(phase.get("mean_tail_angular_velocity_body_rad_s"), 2),
            "tail_tracking_passed": phase.get("tail_tracking_passed"),
            "direction_tracking_passed": phase.get("direction_tracking_passed"),
            "passed": phase.get("passed"), "complete": phase.get("complete"),
        })
    images = []
    if directory.name == "sim_forward_training_verified":
        wanted = ["00_initial.png", "02_after_forward.png", "99_final.png"]
    elif result.get("scenario") in ("stationary", "turn"):
        wanted = ["00_initial.png", "99_final.png"]
    else:
        wanted = []
    for filename in wanted:
        if (directory / filename).is_file():
            images.append(href(directory / filename, root))
    case = {
        "name": directory.name, "scenario": result.get("scenario"),
        "gain_profile": result.get("gain_profile"), "execution_phase": result.get("phase"),
        "exit_code": exit_code, "fell_or_excessively_tilted": result.get("fell_or_excessively_tilted"),
        "scenario_checks_passed": result.get("scenario_checks_passed"),
        "direction_tracking_passed": result.get("direction_tracking_passed"),
        "simulated_seconds": result.get("observed_simulated_seconds"),
        "final_position_m": result.get("final_position_m"),
        "final_yaw_rad": samples[-1].get("yaw_rad") if samples else None,
        "phases": phases, "result": href(directory / "result.json", root),
        "trajectory": href(directory / "trajectory.json", root) if samples else None,
        "source": result.get("source"), "images": images,
        "robot_commands_sent": result.get("robot_commands_sent"),
        "sdk_or_dds_used": result.get("sdk_or_dds_used"),
    }
    return case, result, samples


def render_case(case, result, samples, root):
    directory = root / case["name"]
    status = flag(case["scenario_checks_passed"], "記録上PASS", "記録上未達")
    phases = []
    for row in case["phases"]:
        phases.append(f'<tr><th>{escape(row["name"])}</th><td>{number(row["command_vx_m_s"])}</td><td>{number(row["observed_tail_vx_m_s"])}</td><td>{number(row["command_yaw_rad_s"])}</td><td>{number(row["observed_tail_yaw_rad_s"])}</td><td>{flag(row["tail_tracking_passed"])}</td><td>{flag(row["direction_tracking_passed"])}</td><td>{flag(row["passed"])}</td></tr>')
    direction = case["direction_tracking_passed"]
    phase_direction = [p["direction_tracking_passed"] for p in case["phases"] if p["direction_tracking_passed"] is not None]
    if direction is None and phase_direction:
        direction = all(phase_direction)
    fell = case["fell_or_excessively_tilted"]
    fall_label = flag(None if fell is None else not fell, "転倒・過大傾斜なし", "転倒・過大傾斜あり")
    source = Path(case["source"]) if case.get("source") else None
    source_link = link(source, root, "使用USD") if source and source.exists() else "使用USD未記録"
    criteria = result.get("diagnostic_criteria", {})
    seconds = criteria.get("tail_window_seconds", 2)
    cards = []
    image_labels = {"00_initial.png": "初期状態", "02_after_forward.png": "前進区間終了", "99_final.png": "最終状態"}
    for image in case["images"]:
        label = image_labels.get(Path(image).name, Path(image).name)
        cards.append(f'<figure><a href="{image}"><img src="{image}" alt="G1シミュレーション：{escape(label)}" loading="lazy"></a><figcaption>シミュレーション画像 · {escape(label)}</figcaption></figure>')
    return f'''<article id="{escape(case['name'])}" class="case">
      <div class="case-head"><h3>{escape(case['name'])}</h3>{status}</div>
      <p class="meta">gain={escape(str(case['gain_profile']))} · exit code={escape(str(case['exit_code']))} · {number(case['simulated_seconds'], 2)} 秒 · {fall_label} · 方向追従 {flag(direction)}</p>
      <p class="small">実行状態: {escape(str(case['execution_phase']))}。最終位置 xyz [m]: {escape(str(case['final_position_m']))}。最終yaw角 [rad]: {number(case['final_yaw_rad'])}</p>
      <div class="table-wrap"><table><thead><tr><th>区間</th><th>指令 vx<br>m/s</th><th>実測 body vx<br>m/s</th><th>指令 yaw<br>rad/s</th><th>実測 body yaw<br>rad/s</th><th>速度追従</th><th>方向追従</th><th>区間判定</th></tr></thead><tbody>{''.join(phases)}</tbody></table></div>
      <p class="small">実測は各区間末尾 {seconds} 秒の平均。判定は各 result.json のローカル診断基準。方向追従欄が「未評価」の旧結果を、直進性の合格として扱いません。</p>
      <p class="legend"><span class="blue">━ 実測</span>　<span class="red">┄ 指令</span>　シミュレーション時系列（平滑化なし）</p>
      <div class="plots">{chart(samples, 'linear_velocity_body_m_s', 0, 0, 'body vx', 'm/s')}{chart(samples, 'angular_velocity_body_rad_s', 2, 2, 'body yaw角速度', 'rad/s')}</div>
      <div class="images">{''.join(cards)}</div>
      <p class="links">{link(directory / 'result.json', root, '判定JSON')} · {link(directory / 'trajectory.json', root, '全時系列JSON')} · {link(directory / 'stdout.log', root, '実行ログ')} · {source_link}</p>
    </article>'''


CSS = '''
:root{color-scheme:light;--ink:#143047;--muted:#536878;--blue:#0879a5;--line:#dae4eb;--red:#bd5348}
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:var(--ink);font-family:Meiryo,"Yu Gothic",system-ui,sans-serif;line-height:1.65}main{max-width:1340px;margin:auto;padding:40px 30px 70px}h1{font-size:34px;line-height:1.3;margin:10px 0 16px}h2{margin:36px 0 14px;font-size:24px}h3{font-size:19px;margin:0;overflow-wrap:anywhere}p{margin:10px 0}a{color:#086b91;text-underline-offset:3px}.eyebrow{font-weight:bold;letter-spacing:.12em;color:#3d7188;font-size:12px}.lead{max-width:980px;font-size:18px}.notice{border-left:5px solid #c58a18;background:#fff8e4;padding:14px 18px;margin:20px 0}.scope{border-left:5px solid #0879a5;background:#e7f4fa;padding:13px 18px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:22px}.card,.case{background:white;border:1px solid var(--line);border-radius:12px;padding:22px}.card strong{display:block;font-size:29px;line-height:1.4}.card .label{font-size:13px;font-weight:bold;color:var(--muted)}.card p{font-size:14px}.case{margin:20px 0}.case-head{display:flex;justify-content:space-between;gap:14px;align-items:flex-start}.badge{display:inline-block;border-radius:20px;padding:2px 10px;font-size:12px;white-space:nowrap;font-weight:bold}.ok{background:#e1f3eb;color:#1a684a}.bad{background:#fbe8df;color:#a24522}.unknown{background:#e9edf0;color:#526271}.meta{font-size:14px}.small{font-size:12px;color:var(--muted)}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}thead{background:#edf4f7}td{font-variant-numeric:tabular-nums}.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px}svg{width:100%;background:#f9fbfc;border:1px solid #e4ebef;border-radius:6px}svg text{font:11px system-ui,sans-serif;fill:#526777}svg .plot-title{font-size:13px;font-weight:600;fill:#143047}.grid{stroke:#dfe8ed;stroke-width:1}.observed{fill:none;stroke:var(--blue);stroke-width:1.5}.command{fill:none;stroke:var(--red);stroke-width:2;stroke-dasharray:6 4}.legend{font-size:12px}.blue{color:var(--blue)}.red{color:var(--red)}.images{display:flex;gap:14px;flex-wrap:wrap;margin-top:18px}figure{margin:0;flex:1 1 260px;max-width:480px}img{display:block;width:100%;border-radius:7px;background:#e7edf0}figcaption{font-size:12px;color:var(--muted);padding-top:4px}.links{font-size:13px}.foot{margin-top:36px;padding-top:20px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}ul{padding-left:22px}.empty{padding:50px;color:var(--muted)}nav{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;margin:20px 0}
@media(max-width:800px){main{padding:22px 14px}h1{font-size:28px}.cards,.plots{grid-template-columns:1fr}.case{padding:15px}.case-head{display:block}.case-head .badge{margin-top:8px}}
@media print{body{background:white}main{padding:0}.case{break-inside:avoid}.cards{grid-template-columns:repeat(3,1fr)}a{color:inherit}nav{display:none}}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "runs/offline_suite")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = read_json(root / "app/summary.json")
    sdk = read_json(root / "sdk/summary.json")
    policy = read_json(root / "policy_diagnostics/comparison.json")
    manifest_path = HERE / "policies/unitree_g1_29dof_velocity_v0/manifest.json"
    manifest = read_json(manifest_path)
    cases = [collect_case(path, root) for path in sorted(root.glob("sim_*")) if path.is_dir() and (path / "result.json").is_file()]
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conclusion = "前進速度は training gains で改善しています。ただし直進時の方向ドリフトとその場旋回は未達であり、G1の全機能が合格した状態ではありません。"
    summary = {
        "generated_at_utc": generated,
        "overall_status": "partial_success_with_unresolved_motion_tracking",
        "conclusion_ja": conclusion,
        "scope": "Offline existing evidence aggregation only. No robot commands, live DDS transport or physical camera. Simulation images depict simulated G1.",
        "robot_commands_sent": False, "live_dds_transport_used": False,
        "app": {"passed": app.get("all_commands_passed"), "unit_tests": app.get("unittest_count"), "feedback_cases": app.get("feedback", {}).get("cases"), "result": "app/summary.json", "fixed_findings": app.get("review_findings", [])},
        "sdk": {"passed": sdk.get("passed"), "checks_passed": sdk.get("checks_passed"), "checks_total": sdk.get("checks_total"), "result": "sdk/summary.json"},
        "policy": {"passed": policy.get("passed"), "cases": policy.get("cases"), "maximum_absolute_output_difference": policy.get("maximum_absolute_output_difference"), "absolute_tolerance": policy.get("absolute_tolerance"), "result": "policy_diagnostics/comparison.json"},
        "simulation_cases": [case for case, _, _ in cases], "warnings": WARNINGS,
        "limitations": ["Each simulation configuration has limited runs; this is a local portability probe, not the full Isaac Lab training environment.", "CPU policy comparison uses two OpenCV environments; ONNX Runtime was unavailable.", "SDK checks use an in-memory RPC stub and CDR codecs; real network, audio, motion completion and firmware compatibility remain untested.", "Old phase PASS fields may omit direction tracking. Speed success alone does not imply straight walking.", "HTML/CSS/SVG are local; PNGs and detailed JSON/log evidence remain linked sibling files."],
    }
    feedback = app.get("feedback", {})
    feedback_count = feedback.get("cases")
    if isinstance(feedback_count, list):
        feedback_count = len(feedback_count)
    if feedback_count is None:
        feedback_count = len(feedback.get("scenarios", []))
    summary["app"]["feedback_cases"] = feedback_count
    count = app.get("unittest_count", "—")
    benchmarks = app.get("benchmark", {}).get("results", [])
    benchmark_text = " / ".join(f'{row.get("model")}: {number(row.get("mean_ms"), 2)} ms' for row in benchmarks)
    policy_url = next((row.get("source_url") for row in manifest.get("files", []) if row.get("path") == "exported/policy.onnx"), None)
    official = f'<a href="{escape(policy_url, quote=True)}">Unitree公式ポリシー（固定コミット）</a>' if policy_url else "公式ポリシー出典未記録"
    nav = "".join(f'<a href="#{escape(case["name"])}">{escape(case["name"])}</a>' for case, _, _ in cases)
    overview_rows = []
    for case, _, _ in cases:
        phase = next((row for row in case["phases"] if row["name"] == case["scenario"]), {})
        overview_rows.append(f'<tr><th><a href="#{escape(case["name"])}">{escape(case["name"])}</a></th><td>{number(phase.get("command_vx_m_s"))} → {number(phase.get("observed_tail_vx_m_s"))}</td><td>{number(phase.get("command_yaw_rad_s"))} → {number(phase.get("observed_tail_yaw_rad_s"))}</td><td>{flag(phase.get("tail_tracking_passed"))}</td><td>{flag(phase.get("direction_tracking_passed"))}</td><td>{case["exit_code"]}</td></tr>')
    difference = policy.get("maximum_absolute_output_difference")
    difference_text = f"{difference:.3g}" if isinstance(difference, (int, float)) else "—"
    html = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>G1 オフライン検証レポート</title><style>{CSS}</style></head><body><main>
    <div class="eyebrow">KITAKYUSHU PHYSICAL AI HACKATHON · LOCAL EVIDENCE</div>
    <h1>G1 オフライン検証レポート</h1>
    <p class="lead">認識アプリ、SDKの入出力形式、公式ポリシーのCPU推論、Isaac Sim内の歩行挙動を、保存済みの実行結果から確認しました。</p>
    <div class="notice"><strong>総合結果：一部成功・動作調整が必要</strong><p>{conclusion}</p></div>
    <div class="scope"><strong>実機送信なし・実DDS通信なし。</strong> SDKはメモリ内スタブとシリアライズの検証です。掲載するG1画像はシミュレーション画面です。借用機の低レベルAPIは使用していません。</div>
    <div class="cards">
      <div class="card"><span class="label">認識・確認フロー</span><strong>{count} テスト {flag(app.get('all_commands_passed'))}</strong><p>模擬応答 {feedback_count} ケース。異常終了時の確認待ち取消を修正し、回帰テストを追加済み。</p><p class="small">静止画CPU推論 {escape(benchmark_text)}。同一画像の反復測定であり、実カメラ精度・実時間性能の保証ではありません。</p>{link(root / 'app/summary.json', root, 'アプリ検証結果')}</div>
      <div class="card"><span class="label">高レベルSDK・CDR</span><strong>{sdk.get('checks_passed', '—')} / {sdk.get('checks_total', '—')} {flag(sdk.get('passed'))}</strong><p>RPCスタブ26件＋CDR往復17件。日本語TTS文字列やArm APIの値が保存されることを確認。実際の音声・動作は未確認です。</p>{link(root / 'sdk/summary.json', root, 'SDK検証結果')}</div>
      <div class="card"><span class="label">公式ONNX・CPU照合</span><strong>{policy.get('cases', '—')} 入力 {flag(policy.get('passed'))}</strong><p>OpenCVの2環境で同一ポリシーを照合。最大絶対差 {difference_text}、許容差 {policy.get('absolute_tolerance', '—')}。ビット完全一致ではありません。</p>{link(root / 'policy_diagnostics/comparison.json', root, '推論比較結果')}</div>
    </div>
    <h2>シミュレーションの速度・方向追従</h2><p>各ケースの指令と実測を分けて表示します。exit code、転倒の有無、速度追従、方向追従は別の判定です。旧結果の「記録上PASS」は、後から追加した方向判定を含まない場合があります。</p>
    <div class="table-wrap"><table><thead><tr><th>ケース・主区間</th><th>vx 指令 → 実測 [m/s]</th><th>yaw 指令 → 実測 [rad/s]</th><th>主軸速度</th><th>方向</th><th>exit</th></tr></thead><tbody>{''.join(overview_rows)}</tbody></table></div>
    <p class="small">主区間末尾の平均を比較。初回trainingとverifiedは同じ軌跡で、verifiedではカメラ追従と方向診断を追加しています。exit=0だけでは方向追従の成功を意味しません。</p>
    <nav>{nav}</nav>{''.join(render_case(*case, root) for case in cases)}
    <h2>残る確認事項</h2><ul><li>直進時のyawドリフトと、yaw指令に対するその場旋回の追従。学習環境との設定差を引き続き確認します。</li><li>実カメラの人物認識・照明・複数人環境、借用機のサービス互換性、実際の発話と動作完了は未検証です。</li><li>SDKのMove／StopMoveはタイムアウト戻り値を捨てる実装です。Noneを成功の根拠にできません。TtsMakerのtts_indexも固定版の実装上の注意点です。</li></ul>
    <h2>出典と検証条件</h2><p>{official} · {link(manifest_path, root, '取得元・ハッシュ記録')} · {link(HERE / 'offline_report.py', root, 'レポート生成スクリプト')} · {link(root / 'summary.json', root, '集約JSON')}</p>
    <p class="small">公式ポリシーのコミット: {escape(str(manifest.get('policy_repository_commit', '未記録')))}。シミュレーションはローカル移植の確認で、学習時のIsaac Lab環境全体を再現した認定試験ではありません。接触力や歩容の認証も行っていません。</p>
    <div class="foot">生成日時（UTC）: {generated}。この処理は保存済みファイルの読み込みとHTML/JSON生成のみで、テスト・シミュレータ・通信を起動しません。画像と詳細JSONは相対参照のため、閲覧・共有時にはoffline_suiteフォルダも維持してください。</div>
    </main></body></html>'''
    (root / "index.html").write_text(html, encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"html": str(root / "index.html"), "summary": str(root / "summary.json"), "simulation_cases": len(cases), "warnings": WARNINGS}, ensure_ascii=False))


if __name__ == "__main__":
    main()
