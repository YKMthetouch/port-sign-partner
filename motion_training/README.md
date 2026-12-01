# G1モーションの取り込み・腕追従RL・再生検証

2026年11月29日の構成。受領したG1モーション6本を保管したまま、接触回避とゆっくりした参照を別データとして作り、MuJoCoの物理演算中にPPOを学習しています。今回の要件は、カメラ・文字・音声の合図と**学習済みの独自腕モーション**を同じreference IDで結ぶことです。元収録の直接再生や既存の右腕上げへの置き換えを完了扱いしません。

## 手の外形を含む腕14関節の候補

[最新候補レビュー](runs/arms14_ppo_hand_v1/review_summary.json)は `arms14_demo_hand_v4` と `arms14_ppo_hand_v1` です。公式rubber-hand凸形状を衝突判定へ加え、提供1の非動作側の肩を前・外へ逃がして再学習しました。今回の追加は524,288環境ステップ・1,280最適化エポック。接触回避参照への関節角RMSEは0.517°、PDのみは1.730°です。

- 全7動作を固定胴体で完走し、[保存指令の再生](runs/arms14_ppo_hand_v1/replay/replay_evaluation.json) は8条件×7本、56条件で接触0です。最大実関節速度は1.583rad/sで、目標角の速度0.414rad/sとは別です。
- 手は公式rubber-hand凸形状で、Dex3/Inspireや会場G1の形状確認は未了です。実機の脚・腰・立位保持ファームウェアは再現していません。
- 制御権の取得・返却は支えが残る仮説の35条件が成立し、トルクOFF仮説は7条件で不成立でした。これは実機ファームウェアの返却動作を確認した結果ではありません。自由基体の代替立位制御も不成立です。
- [原本との手首比較](runs/arms14_ppo_hand_v1/fidelity/fidelity.json) では、提供1〜4の動作側の学習後差は最大約2.1〜2.6cm、提供1の非動作側左手は約16.4cm残ります。原本の意味と左右基準は仮対応です。

[7本の比較動画manifest](runs/arms14_ppo_hand_v1/comparison/comparison_manifest.json)・[全フレーム復号確認](runs/arms14_ppo_hand_v1/comparison/video_validation.json)。原本腕FK・接触回避参照・PPOの指令目標・物理追従actual_qを同じsource_phaseで並べます。比較7本は合計160.267秒。1×は遅く調整したrollout時間で、人の収録速度ではありません。

| 仮対応 | 最新比較動画 |
| --- | --- |
| 左移動 | [提供1](runs/arms14_ppo_hand_v1/comparison/2611280003_1_comparison.mp4) |
| 右移動 | [提供2](runs/arms14_ppo_hand_v1/comparison/2611280004_2_comparison.mp4) |
| 巻き上げ | [提供3](runs/arms14_ppo_hand_v1/comparison/2611280005_3_comparison.mp4) |
| 巻き下げ | [提供4](runs/arms14_ppo_hand_v1/comparison/2611280006_4_comparison.mp4) |
| 急停止 | [提供6](runs/arms14_ppo_hand_v1/comparison/2611280008_6_comparison.mp4) |
| 作業完了 | [提供7](runs/arms14_ppo_hand_v1/comparison/2611280009_7_comparison.mp4) |
| 停止 | [提供3 f486から派生](runs/arms14_ppo_hand_v1/comparison/derived_stop_from_2611280005_3_f486_comparison.mp4) |

[巻き上げと停止の全体再生](runs/arms14_ppo_hand_v1/comparison/full_sequence_hoist_stop.mp4) は59.533秒で、中立姿勢からの接続と復帰を含みます。[発表用の巻き上げ39秒](runs/arms14_ppo_hand_v1/comparison/hoist_learned_full_for_slides.mp4) も同じ保存済みactual_qの可視化です。動画生成で追加の物理試験や実機送信は行いません。

[原本時間へ戻した合成投影](runs/arms14_ppo_hand_v1/fidelity/recognition_projection.json) は4段階×7合図×3視点×3速度の252条件中243一致。原本、修正参照、物理追従actual_qは各63/63、PD補償用の指令目標は提供1で9条件未検出でした。分類器をこの目標値へ合わせて緩めていません。これは人の実写認識率でも、遅い実時間再生をカメラで見る精度でもありません。

## 履歴：手の衝突判定追加前のIK/PPO

**このrunは置き換え前の中間結果です。** 手の外形を衝突判定へ加えた追加probeで、提供1の左手と左股関節の接触が判明しました。以下の動画や数値はその前のモデルの記録です。最新の手形状モデルは上記へ分けて保存しています。

[当時の評価](runs/arms14_ppo_ik_v1/evaluation.json)は `arms14_demo_ik_v5` の短縮参照を使う腕14関節実験です。追加524,288環境ステップ、1,280最適化エポックを実施し、固定胴体で7動作を完走しました。参照への関節角RMSEは0.622°、同じ参照のPDのみは1.728°です。全7動作の接触は当時の有効な衝突判定形状に対して0件でした。表示用の手先等の全外形、実機や自立姿勢の合格を意味しません。[手首比較](runs/arms14_ppo_ik_v1/fidelity/fidelity.json)も当時の記録です。

[比較動画manifest](runs/arms14_ppo_ik_v1/comparison/comparison_manifest.json)・[復号確認](runs/arms14_ppo_ik_v1/comparison/video_validation.json)。合図区間の比較7本は合計160.267秒です。1×は遅く調整した保存済みrolloutの時間基準で、人の原収録速度ではありません。

| 仮対応 | 比較動画 |
| --- | --- |
| 左移動 | [提供1](runs/arms14_ppo_ik_v1/comparison/2611280003_1_comparison.mp4) |
| 右移動 | [提供2](runs/arms14_ppo_ik_v1/comparison/2611280004_2_comparison.mp4) |
| 巻き上げ | [提供3](runs/arms14_ppo_ik_v1/comparison/2611280005_3_comparison.mp4) |
| 巻き下げ | [提供4](runs/arms14_ppo_ik_v1/comparison/2611280006_4_comparison.mp4) |
| 急停止 | [提供6](runs/arms14_ppo_ik_v1/comparison/2611280008_6_comparison.mp4) |
| 作業完了 | [提供7](runs/arms14_ppo_ik_v1/comparison/2611280009_7_comparison.mp4) |
| 停止 | [提供3 f486から派生](runs/arms14_ppo_ik_v1/comparison/derived_stop_from_2611280005_3_f486_comparison.mp4) |

[巻き上げと停止の全体再生](runs/arms14_ppo_ik_v1/comparison/full_sequence_hoist_stop.mp4)は59.533秒で、開始時の中立姿勢からの接続と最後の復帰を省略していません。[全体再生manifest](runs/arms14_ppo_ik_v1/comparison/full_sequence_manifest.json)。[発表用の巻き上げ39秒](runs/arms14_ppo_ik_v1/comparison/hoist_learned_full_for_slides.mp4)は同じ記録の1動作を切り出したものです。いずれも保存したactual_qの可視化で、新たな物理試験や実機通信は行いません。

[原本位相に戻した合図検査](runs/arms14_ppo_ik_v1/fidelity/recognition_projection.json)は、原本固定胴FK・修正参照・指令・物理追従の4段階×7合図×3視点×3速度、計252条件です。同じカメラ分類器で期待するref/intentを各1回検出しました。これは時間を元に戻したロボットFKの合成投影であり、人の実写認識率や、遅い実時間再生をカメラで見るときの精度ではありません。

## 腕14関節 v1 benchmark（比較基準）

[学習の評価](runs/arms14_ppo_v1/evaluation.json)・[設定](runs/arms14_ppo_v1/config.json)・[保存指令の物理再生](runs/arms14_ppo_v1/replay/replay_evaluation.json)・[原本との手首比較](runs/arms14_ppo_v1/fidelity/fidelity.json)。

- UnitreeのG1 29DoFモデルを使い、胴体・脚・腰を固定して左右の腕14関節を動かす試験です。重力9.81m/s²、物理500Hz、制御50Hz。PPOはPD制御の目標を補正します。実機のバランスファームウェアは再現していません。
- 6収録と派生STOPの7参照について、524,288環境ステップ、5,242,880物理学習ステップ、1,280最適化エポックを実施しました。初期と学習後の重みハッシュが変化し、保存checkpointを評価しています。
- 固定胴体の評価で全7区間を完走し、関節角の集計RMSEは約0.786°でした。同じ収録の評価であり、未見の人の合図や未知モーションへの汎化結果ではありません。
- 保存したPPO出力指令を、質量・ゲイン・初期誤差・外乱等の6条件×7参照、計42条件で物理再生し、全条件で接触0を確認しました。再生時にPPO推論は行わず、学習で得た制限処理後の目標角をPDへ渡しています。この42条件は実機に対応するパラメータ同定ではありません。
- 原本との差は手首で約8〜17cm残ります。v1は肩roll中心の接触回避を使った比較基準です。原本の腕軌跡へ近づける複数関節IK修正と、不要待機を除く短縮版は上記の追加PPO実験に保存しています。

自由基体で別の立位policyを組み合わせた試験では姿勢が崩れており、固定胴体の成功から実機の全身保持へ一般化できません。制御権取得・解除時の保持仮説にも不確実性が残ります。初期誤差を加えた固定胴体テストだけでは、実機rest姿勢からの接続を検証したことになりません。

[実行用ライブラリ](../gesture_lab/config/learned_arm_motions.json) はハッシュ付き成果を読むアプリの登録先です。最新候補の個別manifestは各runのexported/library.jsonを参照します。実機再生には29DoF／23DoFと手形状の確認、読み取りで得たrest姿勢、取得→動作→復帰→解除のMuJoCo検査、意味・左右の一度の照合が必要です。固定胴体の合格やmock再生を実機適合の宣言に使いません。

## v1 benchmarkの比較動画と共通の可視化方式

[比較manifest](runs/arms14_ppo_v1/comparison/comparison_manifest.json)・[動画の復号確認](runs/arms14_ppo_v1/comparison/video_validation.json)。7本、合計252.867秒、15fps、保存済みrolloutの1×です。完全rollout371.04秒から開始接続62.70秒と終了復帰56.24秒を除いた合図区間252.10秒に、動画の端点保持を加えています。[時間照合](runs/arms14_ppo_v1/comparison/timing_audit.json)。

| 仮対応 | 動画 | サムネイル |
| --- | --- | --- |
| 提供1・左移動 | [4列比較](runs/arms14_ppo_v1/comparison/2611280003_1_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280003_1_comparison.png) |
| 提供2・右移動 | [4列比較](runs/arms14_ppo_v1/comparison/2611280004_2_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280004_2_comparison.png) |
| 提供3・巻き上げ | [4列比較](runs/arms14_ppo_v1/comparison/2611280005_3_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280005_3_comparison.png) |
| 提供4・巻き下げ | [4列比較](runs/arms14_ppo_v1/comparison/2611280006_4_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280006_4_comparison.png) |
| 提供6・急停止 | [4列比較](runs/arms14_ppo_v1/comparison/2611280008_6_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280008_6_comparison.png) |
| 提供7・作業完了 | [4列比較](runs/arms14_ppo_v1/comparison/2611280009_7_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/2611280009_7_comparison.png) |
| 提供3 f486から派生したSTOP | [4列比較](runs/arms14_ppo_v1/comparison/derived_stop_from_2611280005_3_f486_comparison.mp4) | [画像](runs/arms14_ppo_v1/comparison/derived_stop_from_2611280005_3_f486_comparison.png) |

各列は原本腕FK、接触回避参照、PPOの制限後指令、保存済み物理追従です。原本位相を一致させ、G1正面・左右、原本時刻、胴体基準の手首軌跡、3D手首差、比較区間の最大角速度を示します。全列を同じ固定胴体で表示し、元の全身移動は転写しません。原本の列は物理合格を意味しません。開始／終了のneutral接続はこの比較動画の区間外で、別の物理再生評価に含めます。

`render_arm_comparison.py` は原本・dataset・checkpoint・rollout・モデルのハッシュを照合し、保存配列だけを描画します。学習や実機通信を開始しません。実行時ソースは比較フォルダの `renderer_source.txt` に保持しています。crop版もsource_phaseは原本全長の0..1を維持し、派生STOPは元frame486を固定表示します。

## アプリとの対応と現地確認

[共有ラベル設定](../gesture_lab/config/crane_reference_labels.json) のcanonical reference IDを、カメラ認識・文字音声指示・学習成果の照合で共有します。設定は `labels_confirmed=false`。提供1/2は同じ右腕を使うため、動かす腕の左右からクレーンの移動方向を決めません。提供6は両腕の上下反復、7は寄せ保持として仮対応しています。STOPは提供3の4.86秒時点の右腕を3秒保持し、左腕を共通neutralにした派生参照で、新しい収録ではありません。

原本の条件付きFKを投影した認識テストは、実際の人間映像の認識精度を示しません。学習後も原本との方向・反復・保持の意味が保たれているかを別に確認します。掌と指先、標準図との一致、合図者／クレーン側の左右基準は現地で照合します。

アプリの `GET /api/motion-training` はrunの実更新数・評価・成果を読み取り専用で表示します。初期の17関節runと腕14関節runを混同せず、表示されたrunとscopeを確認してください。[操作ガイド](../gesture_lab/DESK_GUIDE.md)。

## 履歴：骨盤固定・腰腕17関節の初期実験

以下は腕14関節benchmarkより前に行った実験です。現行成果の性能値や実機準備完了を示すものではありません。

### 初期17関節PPOの実学習結果

[動画と比較レポート](runs/ppo_tracking_20261128/report.html)、[正面寄りの物理再生動画（48秒）](runs/ppo_tracking_20261128/learned_policy_front.mp4)、[評価の全数値](runs/ppo_tracking_20261128/evaluation.json)、[最大誤差の診断](runs/ppo_tracking_20261128/error_diagnostics.json)、[学習済み方策](runs/ppo_tracking_20261128/policy_best.zip)。

- MuJoCo 3.3.7、Stable-Baselines3 2.7.1、Torch 2.8 CPU。Unitree公式のG1 29DoFモデルを使用し、重力9.81m/s²・500Hzの物理演算・50Hzの制御で学習した。骨盤固定、床なし。実験用PD制御に対する目標角補正17個をPPOが出力する。
- 262,144環境ステップ、640最適化エポック、5,120ミニバッチ更新を実施。初期/学習後の重みSHAが変化し、保存した方策を再読込して評価した。学習環境内の`mj_step`による関節状態の変化も独立テスト済み。姿勢を各フレームへ直接代入するだけの再生ではない。
- 全6記録の全区間で完走し、数値警告0。関節角の集計RMSEは初期方策6.451°、PDのみ6.446°、学習後3.021°。初期方策比53.17%改善。同じ収録データで初期誤差・外乱の乱数を変更した評価で、未知モーションへの汎化は未評価。
- 平均誤差だけで十分とは判断しない。6番の左肩pitchは最大40.19°、7番の腰pitchは最大25.75°の誤差が残る。50Hzの評価時点で観測した最大実関節速度は約4.59rad/sで、参照速度の上限とは別。全物理サブステップの速度上限や実機での穏やかさを保証する値ではない。
- 原本を変更せず、学習用データだけをガウス平滑化（元時間でσ=0.12秒）、約2.4〜5.1倍の時間伸長、50Hz再標本化した。参照上半身の最大速度は約0.953rad/s、最大加速度は約1.80rad/s²。開始/終了の接続、自己接触、全身バランス、各姿勢の誤差は今後の調整対象。

実行条件、原本・モデル・データのハッシュは[config.json](runs/ppo_tracking_20261128/config.json)と[dataset.json](runs/ppo_tracking_20261128/dataset/dataset.json)に保存した。実際の学習時点の3ソースは`source_snapshot/`に保持した。現在のアプリは`GET /api/motion-training`から学習更新数・評価・成果物を読み取り専用で表示する。元記録の`training_performed=false`は生データ自身の属性で、学習結果は別の実験記録に保存する。

```powershell
# 独立環境の確認
& integrations/motion_rl/.venv/Scripts/python.exe integrations/motion_rl/check_setup.py
# 再学習は新しいrunディレクトリへ保存する（既存checkpointへ上書きしない）
& integrations/motion_rl/.venv/Scripts/python.exe motion_training/train_tracking.py --run-dir motion_training/runs/ppo_tracking_new --total-steps 262144
# 保存済み方策の正面動画・静的レポート
& integrations/motion_rl/.venv/Scripts/python.exe motion_training/render_policy_front.py motion_training/runs/ppo_tracking_20261128
& integrations/motion_rl/.venv/Scripts/python.exe motion_training/render_training_report.py --run-dir motion_training/runs/ppo_tracking_20261128
```

MuJoCo環境は`integrations/motion_rl/.venv`へ分離しており、既存Isaac Simは変更していない。[セットアップ・公式モデルの取得元](../integrations/motion_rl/SETUP.txt)。下記のIsaac Lab経路は全身追従の別候補で、今回の固定骨盤PPOとは別の実装である。

## 受領したRobotMotionカプセル

`motion`内の6 ZIPを再検査し、すべてMetadata.jsonとRobotMotion.pklを正常に読み込めた。全100Hz、合計7,057フレーム、各記録の最初から最後までの長さの合計70.51秒。root位置3列・root回転4列・関節位置29列が一致した。`5`のZIPは存在しない。原本は変更していない。過去の0 bytesだったファイルは今回の差替えで解消したが、動作の意図や収録の成功までは数値の正常性だけで確定しない。

| 番号 | フレーム | 秒 | 観察による低信頼の候補 |
| --- | ---: | ---: | --- |
| 1 | 1,212 | 12.11 | 左への水平移動 |
| 2 | 1,372 | 13.71 | 右への水平移動 |
| 3 | 1,138 | 11.37 | 巻上げ |
| 4 | 1,133 | 11.32 | 巻下げ |
| 6 | 1,449 | 14.48 | 急停止（両腕の上下反復） |
| 7 | 753 | 7.52 | 作業完了（両手を寄せて保持） |

候補は原本の腕軌跡の観察による。掌の向き、クレーン側の方向、正式な合図名は未確認で、生の収録カタログは全件`signal_intent=unassigned`を維持する。アプリの仮ラベル設定は別のファイルで、確定登録ではない。[6本のカタログと根拠](runs/capsules_20261128_v2/catalog.json)。

- `capsule_import.py`：ZIPを展開せず、サイズ・パス・メタデータの一致を検査する。PickleのNumPy数値復元だけを不活性なローカル処理へ置換し、任意のglobal呼出し・object型・NaN・不正shape等を拒否する。初期読込は関節順・単位・Quaternion順を未知のまま保持。
- `capsule_to_reference.py`：明示的な`gmr_g1_29dof_xyzw`プロファイルと`--acknowledge-unverified-source`が揃った場合だけ、確認用のG1参照形式へ変換。承認済みの実機動作という意味ではない。生の数値・fps・全フレームを維持する。
- `capsule_kinematics.py`：固定GMR XMLの関節軸・位置から全フレームの骨格点を計算する。生成元は不明なので、モデル解釈の仮定を常に表示する。
- アプリの「収録モーション」：一覧更新、0バイト表示、記録の読込、タイムライン、29列の数値とroot軌跡、条件付き骨格図をPC内で再生する。画像・音声・登録腕動作の実行経路へは接続しない。

7番は観察上、両腕を頭上へ上げ、両手を寄せ、その後下げる。`WORK_COMPLETE`の候補だが、標準合図の頭上交差や元の意図は確定していない。収録自体の確定割当は維持せず、アプリは別ファイルの仮対応を使う。番号だけから意味を確定しない。今後の割当は原本SHA256に結び付け、ファイル差替え後に古い割当を再利用しない。

[条件付き変換と品質](runs/capsules_20261128/7_hypothesis/interpretation.json)、[全フレーム骨格](runs/capsules_20261128/kinematics_7/body_preview.json)、[8時点の模式図](runs/capsules_20261128/kinematics_7/contact_sheet.png)、[Isaacモデルの6時点表示](../isaac_check/runs/capsule_7_hypothesis_v3/index.html)。Isaac表示は関節名で並べ替えて値を設定した静止姿勢の可視化で、重力下の追従・バランス・接触・RLではない。

仮定したrad単位ではピーク関節速度9.42rad/s、加速度807rad/s²。原値を勝手にクリップしていない。今回の品質閾値を超えるため、生成元・合図・関節解釈を確認した後にノイズ、時間尺度、開始/終了姿勢を調整し、改めて学習用参照を検証する。USD側の関節範囲とGMRリターゲット用の狭い範囲は異なるため、両者の検査結果を同一視しない。

```powershell
# 数値・形式のみ。SDK・カメラ・マイク・実機接続なし。
python motion_training/capsule_import.py motion/2611280009_7.zip --report motion_training/runs/capsule_check.json
# アプリの録画レビュー
gesture_lab/start_dimos_desk.cmd
```

## 追加資料から確認したMEVAの取得経路

2026年11月28日、作業フォルダに追加されたe-skin MEVAのPDF 3点とExcelを確認した。これらは人体モーション計測の資料で、G1のカメラ映像・LiDAR点群を取得する仕様ではない。以前のSlimeVRとは別の入力候補として扱い、今回MEVA機材を利用できるかは未確認。資料自体には収録済みのモーションは含まれていない。

1. **ファイルで受け取る経路**：MEVA Launcherの`Output to`でBVH・CSV・SBCを指定して収録する。BVHを既存の`inspect_bvh.py`へ渡すと、関節名、チャンネル順、fps、フレーム数を検査できる。CSVはセグメント位置・Quaternion・関節角度・接地確率等の照合用、SBCはMEVA側の設定付き再生用として保持する。実際のBVH/CSVサンプルとの互換性はまだ確認していない。[マニュアル](../251031_MEVA_manual.pdf)：PDF 14ページ（印刷13ページ）の出力設定、PDF 20ページ（印刷19ページ）の収録・出力、PDF 22ページ（印刷21ページ）のSBC。
2. **リアルタイムで受け取る経路**：MEVA PCのLauncherで`Stream data`を有効にし、同じLANのクライアントから`<MEVA PCのIP>:23042`へTCP接続する。接続直後にSkeleton Config、以降Skeleton Updateが届く。位置XYZ、姿勢Quaternion WXYZ、左右のつま先/かかとの接地確率4値を取得できる。Skip factorは0で100Hz、1で50Hz、2で約33Hz。MEVAサーバーは送信専用でクライアントの送信内容を無視する仕様。[日本語仕様](../Streaming%20Protocol%20%28JP%29.pdf)：1〜6ページ。[英語仕様](../Streaming%20Protocol%20%28Eng%29_v1.1.pdf)：1〜8ページ。受信プログラムや実MEVAとの通信試験はまだ行っていない。

ハンドサインには上半身のデータが必要なため、MEVA側は利用する実機構成に合うFB17（全身・頭部なし）またはFB18（全身）を確認する。LBは下半身のみで、手・前腕の収録には使えない。Excelの`Segment_パラメータリスト`には左右のHand、Forearm、UpperArmの位置とQuaternionが定義されている。`全パラメータ出力リスト!I1:J4`は位置m・角度deg・角速度rad/sec・加速度m/s²の定義。CSVの単位を、仕様に明記されていないBVH/ストリームの単位へ自動的に流用しない。[パラメータ辞書](../MEVA_ParameterList_JP_2604.xlsx)。

ストリームは`MARS`＋uint16の総メッセージ長で区切る。TCPの1回の受信と1メッセージは一致するとは限らない。Configの受信順・セグメント名を保持してUpdateを解釈し、固定の18セグメント配列を前提にしない。英語版5〜8ページの実バイト例はlittle-endianと整合するが、座標軸・回転の基準・時刻情報等は実データと校正姿勢で確認する。左右・単位・基準姿勢を確認してからG1用へリターゲティングし、既存のsimulation-onlyなRL準備へ進める。MEVAの骨格や関節角度をG1の29関節へ直接コピーしない。

## できたもの

- `inspect_bvh.py`：SlimeVR等のBVHの関節名・チャンネル・fps・フレーム数・有限値を検査。人の骨格からG1への変換は行わない。
- `motion_contract.py`：リターゲティング済みG1の29関節、単位、座標系、root姿勢を検査。関節名から並びを正規化し、角速度・加速度・可動幅・root移動量を算出する。
- 同スクリプトのCSV出力：公式 `csv_to_npz.py` に渡す36列（root位置3、姿勢xyzw4、SDK順29関節）。NPZはリンク姿勢・速度が必要なため、検査コードで捏造せず公式コンバーターに生成させる。
- `prepare_training.py`：小規模PPO試験の引数案、環境の不一致、未解決事項をJSONへ保存する。起動・学習・実機通信はしない。
- `reference/`：固定コミットの公式ソース7ファイル約65KBとSHA-256。実行せず、関節順とデータ形式の照合に使う。
- `examples/synthetic_reference.json`：形式試験用の合成データ。人のモーキャプでも訓練用データでもない。

## データを受け取ったら

SlimeVRはBVH録画を公開機能として案内している。[SlimeVR公式](https://docs.slimevr.dev/misc/compatibility.html)。元のBVHをそのまま保管し、最初に構造を確認する。

```powershell
python motion_training/inspect_bvh.py path/to/take.bvh --report motion_training/runs/take/intake.json
```

記録時のトラッカー配置、キャリブレーション、被験者の身長、原点/正面、位置の単位を合わせて残す。腕・手首・下半身の記録があっても、G1の関節回転へは体格と関節軸を考慮したリターゲティングが必要。最初は短いゆっくりした合図を、開始と終了に中立姿勢を含めて切り出す。骨格対応や足裏接触が分からない状態で、BVH列をG1の関節角として直接読む機能は設けない。

変換先は `motion.schema.json` と `examples/synthetic_reference.json` の形式。名前付き29関節、絶対関節角rad、root位置m、右手系Z-up/X-forward、rootクォータニオンxyzw、均一サンプルfpsを明示する。指関節はこの29自由度契約に含まれない。入力名の並び替えは許可するが、欠損関節を0で補わず、単位・座標・関節対応も推測しない。

```powershell
python motion_training/motion_contract.py path/to/retargeted.json --report motion_training/runs/take/quality.json --export-csv motion_training/runs/take/reference.csv
python motion_training/prepare_training.py path/to/retargeted.json --output-dir motion_training/runs/take
```

CSVは既存ファイルへ上書きしない。レポートと入力ファイルは別名にする。BVH等からJSONへのリターゲティング本体はデータの骨格構成に合わせてこれから追加する。

## 穏やかな動きの確認

初期のレビュー目安として、関節速度1rad/s、加速度4rad/s²、root速度0.25m/s、root回転速度0.5rad/s、root移動幅0.25m、脚/腰の可動幅0.2rad、1クリップ20秒を超えた箇所に警告を付ける。**これらはプロジェクト内のデータ選別用の仮値で、メーカー限界値でも安全認定基準でもない。** 大きい値を勝手にクリップして動きを変えることはしない。

関節上限/下限、自己衝突、足裏滑り、接触切替え、転倒、トルク、開始/終了姿勢の接続は別途シミュレーションで確認する。モデルと実機の一致確認も別に必要。データ検査に通っても `robot_execution_allowed` は常にfalse。

## 公式RLタスクと環境差

取得済み公式重みのコミットに、`Unitree-G1-29dof-Mimic-Gangnanm-Style` というG1モーション追従タスクがある。目標リンク姿勢・速度を追従する報酬、関節位置アクション、PPOの設定を確認した。ダンスの記録を使うという意味ではなく、今後受け取る参照モーションでこの追従構成を再利用する候補。[タスク](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/gangnanm_style/tracking_env_cfg.py)、[PPO設定](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/agents/rsl_rl_ppo_cfg.py)。

固定版READMEはIsaac Sim **5.1.0 / Isaac Lab 2.3.0** を示している。このPCの **6.0.1 RC** に、そのままインストールして動作することは確認していない。既存Isaac Simを置換せず、対応版の独立環境か互換移植を確認してから学習する。[公式README](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/README.md)。

公式CSVコンバーターはシミュレーター上でG1のリンク姿勢と速度を取り出し、追従用NPZを作る。入力関節はSDK順、出力配列はシミュレーターの関節順なので、CSVをNPZへ単純に詰め替えるだけでは互換にならない。[コンバーター](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/scripts/mimic/csv_to_npz.py)。

初回の学習動作確認は32並列環境・5反復の候補に抑え、VRAMと時間を計測してから広げる。これはRTX 5060 Laptopの8GB VRAMに必ず収まるという保証ではなく、収束を測る規模でもない。学習の本番反復数は、未使用区間の追従誤差・完走率・接触・転倒等を測定して決める。現在の公式velocity ONNXは歩行速度指令用で、今回のモーション追従policyの代わりにはならない。

## 実機の境界

今のアプリは高レベルの登録動作IDを呼ぶ経路。学習policyの関節目標配列を登録動作APIへ渡す機能はない。公式の実機deploy例は組込制御を停止して独自controllerを動かす経路を示しており、借用機の現在の制約にそのまま適用しない。今回作るものはsimulation-onlyで、SDK/DDS/実機への送信コードを含めない。

## 初期の準備試験と現在の確認

今回の受入れ・変換・データ契約テスト47件、RL用の実データ・物理演算テスト12件が成功。アプリの実HTTP読込でも6本の元データと条件付きFKをSHA照合し、mockの待機状態が変化しないことを確認した。レポート生成、学習状況API、UIにも別途テストを追加している。

初期の準備段階では`python -m unittest discover -s motion_training/tests -v`の15件が成功した。単位・軸・欠損/重複関節・非有限値・クォータニオン・速度/加速度の不連続・CSV順・合成データで学習済みとしないこと・BVH不整合を確認した。

合成121フレーム/60Hzの検査、36列CSV出力、学習準備計画の生成まで実行済み。[品質レポート](runs/preparation/quality.json)、[学習準備計画](runs/preparation/training_plan.json)。Sim、GPU、実機、RL訓練はこの準備試験では使っていない。

## アプリの合図順を使った別のシミュレーション

同日、[近似姿勢の画像・数値レポート](../isaac_check/runs/day2_handsigns_v2/index.html)を作成した。アプリのmockログを読み、右手挙上→復帰→両手挙上→復帰の順で、手動の関節目標をIsaac Sim 6.0.1 RCのPhysXで8秒・1600ステップ再生した。4区間の数値確認と5枚の画像確認を完了。CSVは400時点・65列。

固定ベース・重力0の条件であり、実機の組込モーションの軌跡を再現したものでも、受領前のモーキャプでRLを実行したものでもない。腕上げの最終目標誤差は右手0.00967rad、両手0.00639rad、復帰は最大0.00209rad。初回の未達結果も`isaac_check/runs/day2_handsigns/`に残した。接触・バランス・実機の安全性はこの結果から判断しない。

```powershell
& C:/isaacsim/python.bat isaac_check/g1_handsign_probe.py --events gesture_lab/runs/port_task_validation/workflow_events.jsonl --output isaac_check/runs/day2_handsigns_new
```
