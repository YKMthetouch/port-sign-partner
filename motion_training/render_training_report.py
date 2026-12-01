"""Create a static Japanese report from existing offline PPO run artifacts.

Standard library only. Does not train, simulate, launch a browser, access the
network, or manufacture missing results. Keep report.html beside its artifacts.
"""
from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "motion_training/runs/ppo_tracking_20261128"
UNAVAILABLE = "未取得"


def text(value):
    return escape(str(value if value is not None else UNAVAILABLE), quote=True)


def number(value, digits=3):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return UNAVAILABLE
    return f"{value:,.{digits}f}"


def yesno(value, yes="あり", no="なし"):
    return yes if value is True else no if value is False else UNAVAILABLE


def degrees(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return UNAVAILABLE
    return number(math.degrees(value), 2)


def rmse(record):
    record = record if isinstance(record, dict) else {}
    value = record.get("position_rmse_rad")
    return f"{number(value, 4)} rad / {degrees(value)}°" if number(value) != UNAVAILABLE else UNAVAILABLE


def finite_max(values):
    found = [value for value in values if type(value) in (int, float) and math.isfinite(value)]
    return max(found) if found else None


def _load(run, relative, expected_type, issues):
    path = run / relative
    if not path.is_file():
        issues.append(f"{relative}：未取得")
        return expected_type()
    try:
        def invalid(value):
            raise ValueError(f"non-finite JSON number: {value}")
        data = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid)
        if not isinstance(data, expected_type):
            raise ValueError("unexpected JSON structure")
        return data
    except (OSError, ValueError) as exc:
        issues.append(f"{relative}：読み取り失敗（{exc}）")
        return expected_type()


def _episodes(result, key):
    value = result.get(key)
    value = value if isinstance(value, dict) else {}
    entries = value.get("episodes", [])
    return {str(row["id"]): row for row in entries if isinstance(row, dict) and "id" in row}


def _artifact(run, relative, label):
    return f'<a href="{quote(relative, safe="/")}">{text(label)}</a>' if (run / relative).is_file() else f"{text(label)}：未取得"


def _table(headers, rows, *, class_name=""):
    head = "".join(f"<th scope=\"col\">{text(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table class="{class_name}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _history_chart(history):
    points = []
    for row in history:
        if not isinstance(row, dict):
            continue
        step, error = row.get("environment_training_steps"), row.get("position_rmse_rad")
        if (type(step) in (int, float) and type(error) in (int, float)
                and math.isfinite(step) and math.isfinite(error) and step >= 0 and error >= 0):
            points.append((step, math.degrees(error)))
    if not points:
        return '<p class="muted">途中評価のグラフ：未取得</p>'
    points.sort()
    max_x, max_y = max(1, max(p[0] for p in points)), max(1, max(p[1] for p in points) * 1.15)
    coords = [(64 + 590*x/max_x, 212 - 175*y/max_y) for x, y in points]
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    circles = "".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4"/>' for x, y in coords)
    return f'''<svg class="chart" viewBox="0 0 700 260" role="img" aria-label="学習ステップ数と中央区間評価の関節角誤差">
<title>中央400ステップずつの評価。全区間の最終評価とは異なります。</title>
<line x1="64" y1="212" x2="654" y2="212" stroke="#8a9aaf"/>
<line x1="64" y1="37" x2="64" y2="212" stroke="#8a9aaf"/>
<text x="10" y="26">RMSE (°)</text><text x="32" y="216">0</text>
<text x="10" y="43">{max_y:.1f}</text><text x="64" y="241">0</text>
<text x="520" y="241">{max_x:,.0f} steps</text>
<polyline fill="none" stroke="#007f82" stroke-width="3" points="{polyline}"/>
<g fill="#007f82">{circles}</g></svg>'''


def _video_offsets(video, config):
    """Use reported control counts only when they exactly explain video frames."""
    segments = video.get("segments", [])
    fps, hz = video.get("fps"), config.get("control_hz")
    if type(fps) not in (int, float) or type(hz) not in (int, float) or fps <= 0 or hz <= 0:
        return {}
    stride = hz / fps
    if not math.isfinite(stride) or not stride.is_integer() or stride < 1:
        return {}
    offsets, cursor = {}, 0
    for segment in segments:
        if not isinstance(segment, dict) or type(segment.get("physics_control_steps")) is not int or segment["physics_control_steps"] <= 0:
            return {}
        count = math.ceil(segment["physics_control_steps"] / stride)
        offsets[str(segment.get("id"))] = (cursor / fps, (cursor + count) / fps)
        cursor += count
    return offsets if cursor == video.get("frames") else {}


def build_report(run_dir):
    run = Path(run_dir).resolve()
    if not run.is_dir():
        raise ValueError("Run directory does not exist")
    issues = []
    result = _load(run, "evaluation.json", dict, issues)
    config = _load(run, "config.json", dict, issues)
    dataset = _load(run, "dataset/dataset.json", dict, issues)
    history = _load(run, "validation_history.json", list, issues)
    diagnostics = _load(run, "error_diagnostics.json", dict, issues) if (run / "error_diagnostics.json").is_file() else {}
    front_view = (run / "learned_policy_front.mp4").is_file()
    video_filename = "learned_policy_front.mp4" if front_view else "learned_policy.mp4"
    video_metadata = "learned_policy_front.json" if front_view else "learned_policy.json"
    preview_prefix = "front_policy_preview_" if front_view else "policy_preview_"
    video = _load(run, video_metadata, dict, issues) if front_view else result.get("video", {})
    if not isinstance(video, dict):
        video = {}
    if not video and (run / video_metadata).is_file():
        video = _load(run, video_metadata, dict, issues)
    clips = [c for c in dataset.get("clips", []) if isinstance(c, dict)]
    learned = result.get("learned_policy") if isinstance(result.get("learned_policy"), dict) else {}
    initial = result.get("initial_policy") if isinstance(result.get("initial_policy"), dict) else {}
    baseline = result.get("zero_residual_baseline") if isinstance(result.get("zero_residual_baseline"), dict) else {}
    learned_rows, initial_rows, baseline_rows = (_episodes(result, key) for key in
                                               ("learned_policy", "initial_policy", "zero_residual_baseline"))
    trained = result.get("training_performed") is True and result.get("parameters_changed") is True
    status = "PPOの学習・評価結果" if trained else "学習・評価結果は未取得／未確認"
    criterion = yesno(learned.get("criterion_passed"), "達成", "未達成")
    completed = sum(row.get("completed") is True for row in learned_rows.values())
    completion = f"{completed} / {len(clips)}" if learned_rows and clips else UNAVAILABLE
    not_sent = result.get("robot_execution_allowed") is False and learned.get("robot_commands_sent") is False
    hardware = "実機へ未送信（評価記録）" if not_sent else "実機送信は無効（設定）" if config.get("robot_execution_allowed") is False else "実機送信状態：未取得"
    maximum_error = finite_max(row.get("peak_abs_error_rad") for row in learned_rows.values())
    maximum_actual_speed = finite_max(row.get("peak_actual_joint_speed_rad_s") for row in learned_rows.values())
    maximum_reference_speed = finite_max(clip.get("upper_body_peak_reference_speed_rad_s") for clip in clips)

    comparison = []
    for clip in clips:
        ident = str(clip.get("id", UNAVAILABLE))
        row = learned_rows.get(ident, {})
        comparison.append([text(ident), rmse(initial_rows.get(ident)), rmse(baseline_rows.get(ident)), rmse(row),
            text(yesno(row.get("completed"), "完走", "未完走")), number(row.get("steps"), 0),
            rmse({"position_rmse_rad": row.get("peak_abs_error_rad")}),
            number(row.get("peak_actual_joint_speed_rad_s"), 3), number(row.get("numerical_warnings"), 0)])
    if comparison:
        comparison.append(["<strong>全区間の集計</strong>", rmse(initial), rmse(baseline), f"<strong>{rmse(learned)}</strong>",
                           text(completion), number(learned.get("environment_steps"), 0),
                           rmse({"position_rmse_rad": maximum_error}), number(maximum_actual_speed, 3), "—"])
    compare_html = _table(["記録ID", "学習前PPO", "PDのみ", "学習後PPO", "学習後の完走", "評価ステップ", "最大角度誤差", "最大観測角速度 rad/s", "数値警告"], comparison) if comparison else '<p class="muted">各記録の比較：未取得</p>'
    comparable = all(x.get("all_clips_completed") is True for x in (learned, initial, baseline))
    comparison_note = ("全方式が完走した同じ区間を比較しています。" if comparable else
                       "未取得または途中終了した評価があります。誤差の大小だけで優劣を判断できません。")
    diagnosis_rows = []
    for clip in diagnostics.get("clips", []):
        if not isinstance(clip, dict):
            continue
        sample = clip.get("worst_sample", {})
        sample = sample if isinstance(sample, dict) else {}
        diagnosis_rows.append([text(clip.get("id")), text(sample.get("joint")),
            rmse({"position_rmse_rad": sample.get("absolute_error_rad")}),
            number(sample.get("conditioned_time_seconds"), 2), number(sample.get("reference_frame"), 0),
            number(sample.get("target_rad"), 4), number(sample.get("actual_rad"), 4)])
    diagnosis_html = (_table(["記録ID", "最大誤差の関節", "角度のずれ", "調整後の時刻 秒", "参照フレーム", "目標角 rad", "実際の角 rad"], diagnosis_rows)
                      if diagnosis_rows else '<p class="muted">関節ごとの最大誤差の診断：未取得</p>')

    history_rows = [[number(row.get("environment_training_steps"), 0), number(row.get("optimization_epochs"), 0),
                     rmse(row), text(yesno(row.get("all_clips_completed"), "全件完走", "未完走あり"))]
                    for row in history if isinstance(row, dict)]
    video_available = (run / video_filename).is_file()
    verified_video = trained and video.get("kinematic_pose_replay") is False and video.get("base_fixed") is True
    video_caption = ("学習済みPPOがMuJoCoのモータートルクを制御した物理シミュレーションです。元の関節角を直接代入する再生動画ではありません。"
                     if verified_video else "動画の生成条件を示す評価メタデータは未取得です。動画だけでは学習や物理追従を確認できません。")
    player = (f'<video class="main-video" controls preload="metadata" src="{video_filename}">動画を再生できません。</video>'
              if video_available else '<div class="missing-media">学習済み方策の動画：未取得</div>')
    offsets = _video_offsets(video, config)
    cards = []
    for index, clip in enumerate(clips):
        ident = str(clip.get("id", UNAVAILABLE))
        preview = f"{preview_prefix}{index+1}.png"
        image = (f'<img src="{preview}" alt="記録 {text(ident)} の学習済み方策による物理シミュレーション画像" loading="lazy">'
                 if (run / preview).is_file() else '<div class="missing-media">プレビュー画像：未取得</div>')
        target = video_filename
        if ident in offsets:
            start, end = offsets[ident]
            target += f"#t={start:.3f},{end:.3f}"
            video_link = f'<a href="{target}">この記録の動画を見る（{start:.1f}–{end:.1f}秒）</a>'
        elif video_available:
            video_link = f'<a href="{video_filename}">全体の動画を見る</a>'
        else:
            video_link = '<span class="muted">動画：未取得</span>'
        cards.append(f'<article class="preview-card"><h3>{text(ident)}</h3>{image}<p>{video_link}</p></article>')

    clip_details = []
    for clip in clips:
        metadata = [
            ("元データ", f'{number(clip.get("source_frames"), 0)} frames / {number(clip.get("source_fps"), 0)} fps / {number(clip.get("source_duration_seconds"), 2)}秒'),
            ("学習用参照", f'{number(clip.get("frames"), 0)} frames / {number(clip.get("fps"), 0)} fps / {number(clip.get("duration_seconds"), 2)}秒'),
            ("時間の引き伸ばし倍率", number(clip.get("time_scale"), 3)),
            ("平滑化 σ（元データの秒）", number(clip.get("gaussian_sigma_source_seconds"), 3)),
            ("平滑化による最大角度変化 rad", number(clip.get("maximum_smoothing_change_rad"), 4)),
            ("参照の最大角速度 rad/s", number(clip.get("upper_body_peak_reference_speed_rad_s"), 4)),
            ("参照の最大角加速度 rad/s²", number(clip.get("upper_body_peak_reference_acceleration_rad_s2"), 4)),
            ("角度のクリッピング", yesno(clip.get("angle_clipping_applied"))),
            ("脚の参照", "最初の平滑化フレームを保持" if clip.get("lower_body_reference") == "first smoothed frame held constant" else str(clip.get("lower_body_reference", UNAVAILABLE))),
            ("元ZIP SHA256", clip.get("source_archive_sha256", UNAVAILABLE)),
            ("元参照JSON SHA256", clip.get("source_reference_sha256", UNAVAILABLE)),
        ]
        table = _table(["項目", "記録値"], [[text(key), text(value)] for key, value in metadata], class_name="metadata-table")
        clip_details.append(f'<details class="clip-details"><summary>{text(clip.get("id", UNAVAILABLE))} の全メタデータ</summary>{table}<details><summary>記録されたJSONを表示</summary><pre>{text(json.dumps(clip, ensure_ascii=False, indent=2))}</pre></details></details>')

    settings = [
        ("方策", config.get("algorithm", UNAVAILABLE)), ("骨盤固定", yesno(config.get("base_fixed"))),
        ("床", yesno(config.get("ground_present"))), ("学習対象の関節数", number(config.get("trained_joint_count"), 0)),
        ("制御 / 物理更新 Hz", f'{number(config.get("control_hz"), 0)} / {number(config.get("physics_hz"), 0)}'),
        ("実際の学習ステップ数", number(result.get("environment_steps"), 0)),
        ("実際の物理ステップ数", number(result.get("physics_training_steps"), 0)),
        ("PPO最適化エポック数", number(result.get("optimization_epochs"), 0)),
        ("optimizer更新数", number(result.get("optimizer_minibatch_steps"), 0)),
        ("重みの変化を確認", yesno(result.get("parameters_changed"))),
        ("処理時間 秒", number(result.get("elapsed_seconds"), 1)),
        ("最終評価seed", number(learned.get("evaluation_seed"), 0)),
        ("未知の収録データで評価", yesno(result.get("held_out_recordings"))),
        ("並列化", config.get("environment_parallelism", UNAVAILABLE)),
        ("データSHA256", dataset.get("dataset_sha256", UNAVAILABLE)),
        ("モデルSHA256", config.get("source_model_sha256", UNAVAILABLE)),
    ]
    links = [_artifact(run, relative, label) for relative, label in [
        ("evaluation.json", "最終評価JSON"), ("config.json", "学習設定JSON"),
        ("dataset/dataset.json", "学習用参照のメタデータ"), ("validation_history.json", "途中評価JSON"),
        ("error_diagnostics.json", "関節ごとの誤差診断JSON"),
        ("learning_log.jsonl", "学習ログ"), ("policy_best.zip", "選択されたPPO方策"),
        ("policy_initial.zip", "学習前の方策"), ("policy_latest.zip", "最後の方策"),
        (video_filename, "学習済み方策の動画（表示中）"), (video_metadata, "表示中の動画の生成記録")]]
    issue_html = '<aside class="notice"><strong>不足している記録</strong><ul>' + "".join(f"<li>{text(issue)}</li>" for issue in issues) + '</ul><p>値を補完せず「未取得」と表示しています。</p></aside>' if issues else ""
    history_table = _table(["学習ステップ", "最適化エポック", "中央区間RMSE", "完走状況"], history_rows) if history_rows else ""
    criterion_text = learned.get("criterion", UNAVAILABLE)
    if criterion_text == "All six complete without numerical warnings and aggregate tracking RMSE < 0.12 rad; not a hardware criterion":
        criterion_text = "全6記録を数値警告なしで完走し、集計RMSEが0.12 rad未満。実機の評価基準ではありません。"
    metadata_heading = f"全{len(clips)}記録の元データと調整内容" if clips else "各記録の元データと調整内容（未取得）"
    front_caption = ""
    if front_view:
        front_caption = ('<p class="muted">前方カメラ・明るい照明で描画した動画を表示しています。物理条件を変更した学習結果ではありません。</p>'
                         if verified_video else '<p class="muted">前方表示用の動画ファイルを優先していますが、生成条件は未確認です。</p>')

    return f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 モーション追従の学習結果 — {text(run.name)}</title>
<style>
:root{{color-scheme:light;--ink:#172d42;--muted:#52687b;--line:#d8e2eb;--accent:#007f82;--paper:#fff;--bg:#edf3f7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 system-ui,"Meiryo",sans-serif}}
main{{max-width:1240px;margin:auto;padding:36px 24px 60px}}header{{margin-bottom:24px}}.eyebrow{{color:var(--accent);font-weight:700;letter-spacing:.08em}}
h1{{font-size:30px;line-height:1.4;margin:8px 0}}h2{{font-size:22px;margin:0 0 14px}}h3{{font-size:16px;margin:0 0 10px}}p{{margin:10px 0}}
section{{background:var(--paper);padding:24px;margin:22px 0;border:1px solid var(--line);border-radius:14px}}a{{color:#006d82;text-underline-offset:3px}}
.muted{{color:var(--muted)}}.badges{{display:flex;gap:8px;flex-wrap:wrap}}.badge{{background:#d9eeec;border-radius:18px;padding:4px 12px;font-size:13px}}
.notice{{background:#fff5df;border-left:4px solid #bd8d2d;padding:16px 20px;border-radius:6px;margin:20px 0}}.notice ul{{margin:8px 0;padding-left:22px}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.metric{{background:#f1f7fa;padding:16px;border-radius:10px}}.metric strong{{display:block;font-size:24px;line-height:1.5;margin-top:8px}}
.table-scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}th{{background:#edf4f7;white-space:nowrap}}td{{overflow-wrap:anywhere}}.metadata-table td:first-child{{width:34%}}
.chart{{width:100%;max-width:750px;display:block;margin:0 auto;font:13px system-ui,sans-serif}}.main-video{{width:100%;max-height:640px;background:#101b2b;border-radius:8px}}
.previews{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:20px}}.preview-card{{border:1px solid var(--line);border-radius:10px;overflow:hidden;padding:14px}}.preview-card img{{display:block;width:100%;height:auto;border-radius:5px}}.preview-card p{{font-size:13px}}
.missing-media{{min-height:150px;background:#f0f3f6;color:var(--muted);display:grid;place-items:center;padding:20px;text-align:center}}.clip-details{{padding:12px 0;border-top:1px solid var(--line)}}summary{{cursor:pointer;font-weight:600}}pre{{overflow:auto;background:#f2f5f8;padding:16px;font-size:12px}}.artifact-links{{display:flex;flex-wrap:wrap;gap:10px 24px}}
@media(max-width:800px){{main{{padding:20px 12px}}section{{padding:18px}}.metrics{{grid-template-columns:repeat(2,1fr)}}.previews{{grid-template-columns:repeat(2,1fr)}}h1{{font-size:25px}}}}
@media(max-width:480px){{.previews{{grid-template-columns:1fr}}.metric strong{{font-size:20px}}}}
@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid}}.main-video{{display:none}}details{{display:block}}}}
</style></head><body><main>
<header><div class="eyebrow">G1 / OFFLINE MOTION TRACKING</div><h1>{status}</h1>
<p class="muted">実験: {text(run.name)} · 保存された結果ファイルから生成した静的レポート</p>
<div class="badges"><span class="badge">条件付きGMR形式</span><span class="badge">骨盤固定・17関節</span><span class="badge">未知動作への汎化は未確認</span><span class="badge">{text(hardware)}</span></div></header>
{issue_html}
<aside class="notice"><strong>この結果が示す範囲</strong><p>関節順・単位はGMR互換形式という仮定に基づきます。収録ツールと正式な合図名は未確認です。骨盤を空間に固定し、腰と腕の17関節を追従させる実験です。脚の目標角度は最初の平滑化フレームに固定し、立位バランスや歩行は学習していません。</p>
<p>評価は学習と同じ収録データを使い、初期誤差・外乱のseedを変えています。未知の動作・環境への汎化や実機の安全性を示す結果ではありません。このレポートから実機へ送信する機能はありません。</p></aside>
<section><h2>結果の確認</h2><div class="metrics">
<div class="metric">学習後の関節角RMSE<strong>{degrees(learned.get("position_rmse_rad"))}°</strong><span>{number(learned.get("position_rmse_rad"), 4)} rad</span></div>
<div class="metric">全区間を完走した記録<strong>{text(completion)}</strong><span>学習後PPO</span></div>
<div class="metric">実験内の評価基準<strong>{text(criterion)}</strong><span>実機への合格判定ではありません</span></div>
<div class="metric">PPOの学習ステップ<strong>{number(result.get("environment_steps"), 0)}</strong><span>{number(result.get("optimization_epochs"), 0)} 最適化エポック</span></div></div>
<p>評価基準: {text(criterion_text)}</p>
<p>学習前PPOに対するRMSE改善率: <strong>{number(result.get("learned_vs_initial_rmse_improvement_percent"), 2)}%</strong> ／ PDのみに対する改善率: <strong>{number(result.get("learned_vs_PD_rmse_improvement_percent"), 2)}%</strong>。負の値は誤差の増加を表します。</p></section>
<aside class="notice"><strong>平均誤差の合格は、各瞬間の姿勢が十分に一致したことを意味しません</strong>
<p>学習後の最大角度誤差は <strong>{degrees(maximum_error)}°（{number(maximum_error, 4)} rad）</strong> です。参照の最大角速度は {number(maximum_reference_speed, 3)} rad/sですが、物理シミュレーション中の最大観測角速度は <strong>{number(maximum_actual_speed, 3)} rad/s</strong> でした。参照を低速化しても、実際の関節速度がその値以下になる保証はありません。</p>
<p>最大観測角速度は50Hzの制御・評価時点での記録値です。すべての物理サブステップの速度上限や実機の安全性を保証する指標ではありません。</p></aside>
<section><h2>学習前・PDのみ・学習後の比較</h2><p>同じ各記録の全区間を評価しています。RMSEは腰・腕17関節の誤差を集計した値です。{comparison_note}</p>{compare_html}
<p class="muted">集計値は評価したステップ数で重み付けした二乗誤差から計算しています。下半身の追従や転倒しない能力を評価する指標ではありません。</p></section>
<section><h2>各記録で残った最大の姿勢誤差</h2><p>集計値に埋もれる短い区間のずれを示します。学習用に調整した時間軸での位置であり、元の収録動画の時刻ではありません。</p>{diagnosis_html}</section>
<section><h2>学習済み方策の物理シミュレーション</h2><p>{video_caption}</p>{front_caption}{player}
<p class="muted">動画: {number(video.get("duration_seconds"), 2)}秒 / {number(video.get("frames"), 0)}フレーム / {number(video.get("fps"), 0)} fps。各記録の活動量が大きい区間を抜粋しており、全区間評価の代わりではありません。</p>
<div class="previews">{"".join(cards) if cards else '<p class="muted">各記録のプレビュー：未取得</p>'}</div></section>
<section><h2>学習途中の評価</h2><p>各記録の中央400ステップずつの評価です。全区間を使う最終評価とは区間が異なります。</p>{_history_chart(history)}{history_table}</section>
<section><h2>{metadata_heading}</h2><p>元データを残したまま、別の学習用参照に平滑化・低速化を適用しています。角速度と加速度は参照の値であり、ロボットが実際に達成した値とは異なります。</p>{"".join(clip_details) if clips else '<p class="muted">記録ごとのメタデータ：未取得</p>'}</section>
<section><h2>学習設定と追跡情報</h2>{_table(["項目", "記録値"], [[text(key), text(value)] for key, value in settings], class_name="metadata-table")}
<details><summary>保存された学習設定を表示</summary><pre>{text(json.dumps(config, ensure_ascii=False, indent=2)) if config else UNAVAILABLE}</pre></details></section>
<section><h2>成果物を開く</h2><div class="artifact-links">{"".join(f'<span>{link}</span>' for link in links)}</div><p class="muted">HTMLと同じフォルダの成果物を参照します。外部通信・JavaScript・追加ライブラリは使いません。</p></section>
</main></body></html>'''


def write_report(run_dir, output=None):
    run = Path(run_dir).resolve()
    output = (Path(output) if output else run / "report.html").resolve()
    if output.parent != run or output.suffix.lower() != ".html":
        raise ValueError("Write the .html report in the run directory beside its assets")
    content = build_report(run)
    output.write_text(content, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(write_report(args.run_dir, args.output))


if __name__ == "__main__":
    main()
