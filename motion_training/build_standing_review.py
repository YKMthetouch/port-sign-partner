"""Hash-bound local viewer and summary for saved surrogate standing tests."""
import argparse
import html
import json
from pathlib import Path
from arms_evaluation import digest,targets_digest

ROOT=Path(__file__).resolve().parents[1]
NAMES={'2611280003_1':'提供1・左への水平移動','2611280004_2':'提供2・右への水平移動',
 '2611280005_3':'提供3・巻き上げ','2611280006_4':'提供4・巻き下げ',
 '2611280008_6':'提供6・急停止の合図','2611280009_7':'提供7・作業完了',
 'derived_stop_from_2611280005_3_f486':'派生STOP・停止（提供3のframe 486）'}

def build(run):
    run=Path(run);report=json.loads((run/'standing_sensitivity.json').read_text(encoding='utf8'))
    visual=run/'visual_review';view=json.loads((visual/'visual_review.json').read_text(encoding='utf8'))
    if view['source_report_sha256']!=digest(run/'standing_sensitivity.json'):raise ValueError('Report changed after rendering')
    library_path=ROOT/'motion_training/runs/arms14_ppo_hand_v1/exported/library.json'
    library=json.loads(library_path.read_text(encoding='utf8'));proof=[]
    for item in library['motions']:
        for kind in ('artifact','source_archive','checkpoint','evaluation_report'):
            if digest(ROOT/item[kind+'_path'])!=item[kind+'_sha256']:raise ValueError('Frozen artifact content differs from manifest')
        artifact=json.loads((ROOT/item['artifact_path']).read_text(encoding='utf8'))
        expected=targets_digest(artifact['frames'])
        episodes=[e for e in report['episodes'] if e['reference_id']==item['reference_id']]
        if not episodes or any(e['source_targets_sha256']!=expected for e in episodes):raise ValueError('Standing commands differ from frozen learned artifact')
        proof.append({'reference_id':item['reference_id'],'artifact_sha256':item['artifact_sha256'],'targets_sha256':expected,
           'checkpoint_sha256':item['checkpoint_sha256'],'source_archive_sha256':item['source_archive_sha256'],'identical_to_frozen_learned_target_array':True})
    episodes=report['episodes'];nominal=[e for e in episodes if e['domain']['name']=='nominal' and e['reference_id']!='neutral_60s']
    summary={'format':'g1_standing_diagnostic_summary/v1','source_report_sha256':digest(run/'standing_sensitivity.json'),
       'physics_model':report['physics_model'],'model_description':'Original 29DoF hand_v4 collision-enabled model; NOT the separate rev1 model.','rev1_model_evaluated':False,
       'visual_review_sha256':digest(visual/'visual_review.json'),'frozen_library_sha256':digest(library_path),
       'episodes':len(episodes),'completed':sum(e['completed'] for e in episodes),'surrogate_screen_passed':sum(e['screen_passed'] for e in episodes),
       'nominal_motions':len(nominal),'nominal_motions_passed':sum(e['screen_passed'] for e in nominal),
       'maximum_nominal_tilt_deg':max(e['maximum_tilt_deg'] for e in nominal),'maximum_nominal_base_xy_m':max(e['maximum_base_xy_m'] for e in nominal),
       'maximum_nominal_foot_xy_m':max(e['maximum_foot_xy_m'] for e in nominal),'arm_target_proof':proof,
       'failure_cases':[{'reference_id':e['reference_id'],'domain':e['domain'],'failure':e['failure_last_state'],'self_penetration_m':e['maximum_self_penetration_m']} for e in episodes if not e['screen_passed']],
       'controller_config':nominal[0]['config'],'saved_videos':len(view['records']),
       'robot_commands_sent':False,'robot_execution_approved':False,'installed_balance_firmware_validated':False,
       'current_live_thresholds_modified':False,'frozen_learned_artifacts_modified':False,
       'scope':'Full free-base and ground dynamics under an explicitly modified substitute ONNX controller, with original frozen PPO-derived arm command arrays. Not the installed robot balance controller.',
       'root_cause':'Joint mapping/defaults/IMU audit matched pinned policy configuration. Feeding large independently commanded arms into a whole-body locomotion policy was incompatible; correcting last_action alone did not fix it. Neutralizing only its arm observation/history channels while retaining actual arm physics resolved falls, but caused large drift on clips6/7. Position feedback and a waist-pitch target bias removed drift/contact in nominal tests. Lower-body PD sensitivity is separately recorded.',
       'code_sha256':{n:digest(ROOT/'motion_training'/n) for n in ['arms_standing_diagnosis.py','arms_standing_position_hold.py','arms_standing_hold_sweep.py','arms_standing_gain_probe.py','render_standing_diagnostic.py','build_standing_review.py']}}
    (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    cards=[];rows=[]
    by_id={e['reference_id']:e for e in nominal}
    for item in view['records']:
        ref=item['reference_id'];e=by_id[ref];m=item['motion_interval_excluding_2s_start_5s_end']
        video=visual/item['video']
        if digest(video)!=item['video_sha256']:raise ValueError('Video hash mismatch')
        title=html.escape(NAMES[ref]);safe=html.escape(ref)
        rows.append(f'<tr><td><a href="#{safe}">{title}</a></td><td>{m["max_roll_or_pitch_rad"]:.3f}</td><td>{m["max_gyro_axis_rad_s"]:.3f}</td><td>{m["max_leg_joint_speed_rad_s"]:.3f}</td><td>{e["maximum_base_xy_m"]*100:.1f}</td></tr>')
        cards.append(f'<article id="{safe}"><h2>{title} <small>仮対応</small></h2><p><code>{safe}</code></p><video controls preload="metadata" playsinline poster="{safe}_free_base.png"><source src="{html.escape(item["video"])}" type="video/mp4"></video><p><a href="{html.escape(item["video"])}">MP4を開く</a> · 学習済み腕目標は同一 · 動画は物理計算時間の2倍速</p></article>')
    page='''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="script-src 'none'; connect-src 'none'; object-src 'none'; base-uri 'none'"><title>G1・全身物理シミュレーションの合図</title><style>body{font:16px/1.7 Meiryo,'Yu Gothic',sans-serif;color:#17333f;background:#f0f4f6;margin:0}main{max-width:1150px;margin:auto;padding:24px}h1{line-height:1.4}article,.box{background:white;border:1px solid #d8e2e7;border-radius:10px;padding:18px;margin:20px 0}video{display:block;width:100%;background:#101719}small{font-size:13px;color:#647782}a{color:#14688c}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px;border-bottom:1px solid #d8e2e7}code{overflow-wrap:anywhere}strong{color:#9b3422}</style></head><body><main>
<h1>7つの合図・全身物理シミュレーション</h1>
<p>胴体を固定せず、接地・重力・慣性・手の外形接触を含むモデルで、学習済みの腕目標をそのまま再生しました。</p>
<p><strong>この全身試験は元の29自由度 hand_v4 モデルです。別途行った rev1 モデルの固定胴体試験とは異なり、rev1 の全身姿勢保持を検証した結果ではありません。</strong></p>
<div class="box"><p><strong>実機の内蔵姿勢制御とは別の代理制御です。実機のガード条件は現地では未確認で、この動画から実機動作の許可は出しません。</strong></p>
<p>脚・腰は代理のONNX制御、腕14関節は凍結済みPPO学習出力です。代理制御は腕の観測入力を中立値へ分離し、位置保持指令と腰pitch目標への−0.05radバイアスを加えています。モデルの腕や質量を中立化したわけではありません。脚・腰PDの倍率は下の設定に記載し、腕PDは60/1.5を維持しています。</p>
<p>左右はG1基準です。正面では画面左がG1の右。合図名は仮対応で、提供1と2の現場の左右の意味は別途確認してください。派生STOPは独立収録ではありません。急停止の合図は機体の非常停止ボタンではありません。</p>
<p>動画は保存された物理姿勢の表示です。2倍速で、冒頭2秒の接地待機と末尾5秒の休止も省かず表示します。初期接地の瞬間と合図中の測定値は分けて評価します。外部通信・自動再生・ロボット送信操作はありません。</p></div>'''
    page+=f'<div class="box"><p>探索用物理スクリーニング：{summary["surrogate_screen_passed"]}/{summary["episodes"]}条件。名目合図：{summary["nominal_motions_passed"]}/7本。実機承認：なし。</p><p>代理設定：<code>{html.escape(json.dumps(summary["controller_config"]))}</code></p><p>XML：<code>{html.escape(report["physics_model"]["path"])}</code><br>SHA256：<code>{report["physics_model"]["sha256"]}</code></p><p><a href="../summary.json">要約JSON</a> · <a href="../standing_sensitivity.json">全物理条件</a> · <a href="visual_review.json">動画・初期接地と合図中の測定値</a></p></div>'
    page+='<div class="box"><h2>合図中の最大値（冒頭2秒・末尾5秒を除く）</h2><p>比較する現行値：roll/pitch 0.20rad、gyro各軸0.30rad/s、脚関節速度0.20rad/s。50Hz保存値での比較です。値が範囲内でも実機内蔵制御や通信中断時の引継ぎの検証にはなりません。</p><table><thead><tr><th>合図</th><th>roll/pitch [rad]</th><th>gyro [rad/s]</th><th>脚dq [rad/s]</th><th>base XY [cm]</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    page+=''.join(cards)+'</main></body></html>'
    (visual/'index.html').write_text(page,encoding='utf8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=build(a.run);print(json.dumps({k:r[k] for k in ['episodes','surrogate_screen_passed','nominal_motions_passed','saved_videos']}))
