"""Three rev1 videos with explicit all29 legacy motor-dynamics assumption."""
import json
from pathlib import Path
import render_standing_diagnostic_v2 as render
from arms_standing_rev1_single_floor import single_floor
from arms_evaluation import digest,targets_digest

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'motion_training/runs/arms14_standing_rev1_single_floor_full29_v2'
SELECTED=['2611280005_3','2611280008_6','2611280009_7']
NAMES=['提供3・巻き上げ','提供6・急停止の合図','提供7・作業完了']

def main():
    render.build_model=single_floor
    view=render.analyze_and_render(RUN,RUN/'visual_review',selected_ids=SELECTED,model_label='rev1 (legacy motors assumed)')
    report=json.loads((RUN/'standing_sensitivity.json').read_text(encoding='utf8'))
    guards=json.loads((RUN/'guard_review/visual_review.json').read_text(encoding='utf8'))
    library=json.loads((ROOT/'motion_training/runs/arms14_ppo_hand_v1/exported/library.json').read_text(encoding='utf8'))
    proof=[]
    for item in library['motions']:
        path=ROOT/item['artifact_path']
        if digest(path)!=item['artifact_sha256']:raise ValueError('Frozen source artifact changed')
        frames=json.loads(path.read_text(encoding='utf8'))['frames'];expected=targets_digest(frames)
        episode=next(e for e in report['episodes'] if e['reference_id']==item['reference_id'])
        if expected!=episode['source_targets_sha256']:raise ValueError('Rev1 arm command mismatch')
        proof.append({'reference_id':item['reference_id'],'targets_sha256':expected,'frozen_artifact_sha256':item['artifact_sha256'],'identical':True})
    summary={'format':'g1_rev1_standing_transfer_summary/v1','physics_model':report['physics_model'],
      'compiled_model':report['revision_transfer']['compiled_model'],'report_sha256':digest(RUN/'standing_sensitivity.json'),
      'guard_report_sha256':digest(RUN/'guard_review/visual_review.json'),'visual_report_sha256':digest(RUN/'visual_review/visual_review.json'),
      'nominal_only':True,'episodes':len(report['episodes']),'passed':sum(e['screen_passed'] for e in report['episodes']),
      'maximum_tilt_deg':max(e['maximum_tilt_deg'] for e in report['episodes']),
      'maximum_base_xy_m':max(e['maximum_base_xy_m'] for e in report['episodes']),
      'maximum_self_penetration_m':max(e['maximum_self_penetration_m'] for e in report['episodes']),
      'all7_motion_intervals_inside_comparison_thresholds':all(e['motion_interval_excluding_2s_start_5s_end']['samples_exceeding_thresholds']==0 for e in guards['records']),
      'motor_dynamics':'All29 rotor armature, damping and friction inherited from old official simulation; not measured or verified on this revision.',
      'real_balance_firmware_reproduced':False,'hardware_verified':False,'robot_execution_approved':False,
      'source_artifacts_modified':False,'robot_commands_sent':False,'arm_target_proof':proof,
      'important_control':'The arms14-only inherited-motor control still failed before arm motions with one floor. Full29 inherited-motor result is conditional on that explicit simulation assumption.',
      'saved_videos':len(view['records'])}
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    cards=[]
    for ref,name in zip(SELECTED,NAMES):
        row=next(v for v in view['records'] if v['reference_id']==ref)
        cards.append(f'<article><h2>{name}（仮対応）</h2><p>{ref}</p><video controls preload="metadata" poster="{ref}_free_base.png"><source src="{row["video"]}" type="video/mp4"></video><p><a href="{row["video"]}">MP4を開く</a> · 物理計算時間の2倍速</p></article>')
    page='''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="script-src 'none';connect-src 'none';object-src 'none'"><title>rev1モデル・条件付き全身再生</title><style>body{font:16px/1.7 Meiryo,sans-serif;background:#eff4f6;color:#183643;margin:0}main{max-width:1100px;margin:auto;padding:24px}article,.note{background:white;padding:20px;margin:24px 0;border-radius:10px}video{width:100%;display:block}strong{color:#983922}a{color:#12688b}code{overflow-wrap:anywhere}</style></head><body><main><h1>rev1モデル・条件付き全身再生</h1>
<div class="note"><p><strong>実機での確認ではありません。全29関節のモータ慣性・粘性・摩擦には、旧公式シミュレーションの値を仮定しています。</strong></p>
<p>公式rev1の剛体慣性・メッシュ・原点を使い、床を一つにした全身モデルです。脚・腰は代理ONNX制御、学習済み腕14関節の目標配列は元の成果物と同一です。脚・腰PDを1.4倍、腰pitch目標に−0.05radを加え、位置保持の速度指令を使っています。実機内蔵姿勢制御とは異なります。</p>
<p>中立60秒と名目7合図は8/8完走・自己接触ゼロ。全7の合図区間は比較するroll/pitch・gyro・脚速度の範囲内でした。初期接地直後8サンプルの超過は別に記録しています。質量・摩擦等の追加条件56件をこのrev1モデルで検証したわけではありません。</p>
<p>対照として、腕だけ旧モータ係数を与え脚腰を未設定にしたモデルは、単一床でも開始前に破綻しました。今回の成功は全29モータ係数という仮定を含み、実機適合の保証にはなりません。</p>
<p>動画は保存された物理姿勢の表示です。正面では画面左がG1の右。合図名は仮対応で、急停止の合図は機体の非常停止操作ではありません。自動再生・外部通信・ロボット操作はありません。</p>
<p><a href="../summary.json">要約・モデルSHA</a> · <a href="../standing_sensitivity.json">名目8試験</a> · <a href="../guard_review/visual_review.json">全7のガード比較値</a> · <a href="../../arms14_standing_gain_all_v2/visual_review/index.html">旧hand_v4モデルの7動画・56条件</a></p></div>'''
    page+=''.join(cards)+'</main></body></html>'
    (RUN/'visual_review/index.html').write_text(page,encoding='utf8')
    print(json.dumps({k:summary[k] for k in ['episodes','passed','maximum_tilt_deg','saved_videos']}))

if __name__=='__main__':main()
