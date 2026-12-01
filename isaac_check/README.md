# G1 / Isaac Sim 検証結果

2026年11月28日、既存の Isaac Sim 6.0.1-rc.7 で、G1の描画、模擬応答、SDKのオフライン試験、物理初期化、公式ポリシーを用いた短時間の移動試験を実施しました。実機接続とDDS通信は行っていません。

## 最新：腕デモの検証記録と動画

[説明動画（2分1秒）](../deliverables/20261128_G1_review/index.html) / [動作のみ（16秒・0.5倍速）](../deliverables/20261128_G1_review/G1_motion_only_half_speed.mp4) / [元の数値レポート](runs/day2_handsigns_v2/index.html)

右腕上げ→復帰→両腕上げ→復帰の4区間は、固定ベース・重力0・手作業の近似姿勢で合格。最終目標誤差は最大0.00967 radですが、途中の追従誤差は最大約9.7度、最大記録関節速度は3.206 rad/sです。実機の登録軌道、重力下のバランス、衝突・接触の安全性を確認した結果ではありません。

動画は元の8秒・50 Hzの実測関節角をIsaac Simで再描画したもので、新規の動力学試験ではありません。1280×720・30fpsで収録し、0.5倍速の表示を入れました。アプリ連携、人格・ボイス、dimOSの準備状況も説明しています。元の記録は変更せず、収録条件とハッシュを[runs/video_capture_20261128/capture.json](runs/video_capture_20261128/capture.json)に保存しました。

## 以前の総合試験：歩行に未達事項あり

[画像・時系列グラフ付きの結果](runs/offline_suite/index.html) / [集約JSON](runs/offline_suite/summary.json)

- アプリ59テスト・模擬応答7ケースが成功。カメラ異常終了時に確認待ちがログへ残る不具合を修正し、取消と元の例外を保持する回帰試験を追加。
- 静止画で人物1人を検出、合図はUNKNOWN。CPU推論平均はLite約18.1ms、Full約20.1ms。実カメラの認識精度試験ではない。
- 実SDKの模擬RPC26項目とIDLバイナリ往復17項目、合計43項目が成功。DDS・ソケット生成試行0。
- OpenCV 4.13/5.1に同じ480入力を40ケース与え、29出力の最大絶対差は約9.54e-7。公式ONNXRuntimeとの比較は未実施。
- 14秒の前進・停止試験では、学習時ゲインで末尾前進速度約0.25m/s（指令0.2m/s）、停止後の末尾平面速度約0.032m/s。転倒判定なし。ただし直進中の向きのずれがあり、その場旋回の速度追従も未達。

同じ14秒・同じモデルで比較した配布用ゲインでは、前進中の末尾速度はほぼ0で、足も動かなくなった。学習時設定では腰roll/pitchのKpを200→40、腕・手首のKdを10→1へ変更する。これらを同時に変えたため寄与は未分離で、**このローカルシミュレーションの結果から実機用deploy.yamlが誤りとは判断しない**。取得した公式ファイルは変更していない。

`scenario_checks_passed`は姿勢と主軸速度などの限定判定。前進の方向保持は`direction_tracking_passed`、全診断は`all_diagnostic_checks_passed`で別に記録する。新しい確認回の終了コード1は直進精度の基準未達で、例外やクラッシュではない。前進区間の変位は停止区間を含めず計算する。初回14秒の記録にある`forward_phase_dx_m`は停止区間も含んでおり、更新後の`sim_forward_training_verified`を参照する。

```powershell
& .\humanoid_hackathon_env\.pixi\envs\default\python.exe .\isaac_check\sdk_serialization_check.py
& C:\isaacsim\python.bat .\isaac_check\g1_walk_probe.py --scenario forward --gains training --output .\isaac_check\runs\forward_new
& C:\isaacsim\python.bat .\isaac_check\g1_walk_probe.py --scenario turn --gains training --output .\isaac_check\runs\turn_new
& .\gesture_lab\.pixi\envs\default\python.exe .\isaac_check\offline_report.py
```

試験は順番に実行し、GPUプロセスを重ねない。以下の5秒試験等は、今回の切り分けに至る前の記録として保持する。

## 公式ポリシーの取得と短時間の移動試験

追加の依頼に合わせ、Unitree公式の29自由度向けONNXポリシーと設定、対応USDモデルを取得しました。
[取得物・出典・測定結果](policies/unitree_g1_29dof_velocity_v0/README.md)にまとめています。合計約28.6MiBで、追加パッケージは入れていません。

CPU推論は入力480・出力29で12項目成功。合成入力100回の中央値は約0.21msでした。
さらに、指の可動関節を含まない公式29自由度モデルで、物理200Hz・policy50Hzの5秒試験を行いました。
前半2秒は静止指令、後半3秒は前方0.2m/sの指令です。転倒判定は出ませんでしたが、前進指令中の変位は約8〜12.5cmで、設定した15cmの基準に未達でした。
**公式重みを取得してシミュレーターへ接続するところまでは確認済みですが、歩行性能は未確認のままです。**
確認回の終了コード1は、この前進量の基準未達を示します。例外・終了タイムアウトではありません。
移動は実機APIを使わないシミュレーター内のものです。実機G1への低レベル制御には使いません。

- [確認回の物理試験結果](runs/g1_walk_checked/result.json)
- [確認回の初期姿勢](runs/g1_walk_checked/00_initial.png) / [5秒後](runs/g1_walk_checked/02_final.png)
- [CPU推論テスト](runs/policy_inference/result.json) / [取得元とSHA-256](policies/unitree_g1_29dof_velocity_v0/manifest.json)

## 追加確認：模擬応答・SDK・実行時の関節

同日午前、以下の追加確認を実施しました。ここでの関節目標はシミュレーター内の初期姿勢保持だけです。実機通信はありません。

| 検証 | 結果と範囲 |
| --- | --- |
| 企画アプリ | 当初54テスト成功（後続の異常終了回帰試験を含む最新は59）。候補復唱と確認後応答を分離、古い返答・重複・取消・復唱失敗を検査 |
| 合成入力 | 確認受付／訂正／追跡消失／期限切れ／確認後応答エラー／応答タイムアウト／復唱失敗の7ケース成功 |
| Isaac Simへの状態表示 | アプリと同じGate・模擬adapterの出力で説明用ランプを切替え、8画像を保存。G1モデルは静止 |
| 実SDKのオフライン契約試験 | 固定SDKの上位メソッドとRPC要求生成を通し、送受信だけメモリ内stubに置換。26項目成功。DDS初期化・ソケット生成なし |
| PhysX実行時の関節 | CPUで43 DOF・46 bodiesを初期化。USD定義と関節名が一致 |
| 初期姿勢保持 | 重力0・自己衝突OFFで60ステップ、実際の物理時刻が約0.5秒進むことを確認。角度・ベース位置の変化は今回の読取値では0 |
| 終了 | 模擬応答描画・関節確認のプロセスは終了コード0 |

- [画像付きの模擬応答レポート](runs/g1_feedback_final/index.html)
- [正常・異常のイベント記録](runs/g1_feedback_final/scenarios.json)
- [実SDKの26項目](runs/sdk_contract/result.json)
- [PhysXの関節・時間進行結果](runs/g1_articulation_timed/result.json)

SDK試験で特に注意する値は、腕/TTSの模擬タイムアウトが3104、送信失敗が3102であることです。
`Move()` / `StopMove()` は成功・タイムアウトとも戻り値がNoneでした。`PlayStop()`も内部の非0結果を捨てて0を返します。
これらの戻り値を動作成功・停止完了の確認に使うことはできません。TTSのindexが初期値0から増えない固定SDKの実装も再確認しました。
クライアントconstructor/InitにはDDS開始の副作用があるため呼ばず、登録情報は試験側で与えています。実際のサービス対応・音声・動作時間は現地確認が必要です。

初期調査では、この版の同梱歩行controllerはH1/Go2/Spot/ANYmal向けで、G1用一式は見つかりませんでした。
H1の19自由度向けpolicyへG1のUSDだけを差し替えることはできません。
現行Isaac Labには29自由度G1向けタスクがありますが、対応するモデル・観測・駆動設定・学習済みpolicyが必要です。
調べたmainはIsaac Sim 6.2.0.0を前提にしており、このPCの6.0.1 RCにそのまま追加して動くとは確認できません。
その後、上記のUnitree公式ONNXとUSDだけを取得し、既存環境での最小移植試験に進めました。追加のIsaac LabやPyTorchは導入していません。重力0の姿勢保持を、重力下のバランスや歩行成功とは扱いません。

根拠：[同版のpolicy例一覧](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/robot_simulation/ext_isaacsim_robot_policy_example.html)、
[Isaac LabのG1タスク定義](https://github.com/isaac-sim/IsaacLab/blob/5a9126d35450acb1887828b3c12bb92bf5827a0f/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/g1/__init__.py)、
[調査版の依存関係](https://github.com/isaac-sim/IsaacLab/blob/5a9126d35450acb1887828b3c12bb92bf5827a0f/pyproject.toml)。

再実行は作業フォルダーから次を使用します。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\feedback_demo.py
& .\humanoid_hackathon_env\.pixi\envs\default\python.exe .\isaac_check\sdk_offline_contract_check.py
& C:\isaacsim\python.bat .\isaac_check\g1_feedback_preview.py
& C:\isaacsim\python.bat .\isaac_check\g1_articulation_probe.py
```

カメラアプリでも模擬adapterへイベントを渡すコードを実装しましたが、今回の動作確認は合成入力とカメラを差し替えた統合テストです。実カメラ認識・実発話・実機応答は含みません。

## 今回確認できたこと

| 項目 | 結果 |
| --- | --- |
| 使用モデル | NVIDIA カタログ `Isaac/Robots/Unitree/G1/g1.usd` |
| バリアント | SimplifiedPhysX、左右 ThreeFinger、Sensors、Thor=None |
| 描画 | RealTimePathTracing、画面なし、640×640、正面・斜めの2画像を目視確認 |
| 起動時間 | 約29.75秒。先行試験でシェーダーキャッシュ作成済み |
| USD参照構成 | エラー0、71メッシュ。インスタンス内も探索 |
| 関節定義 | 本体29＋指7×2＝回転関節43。手首と手掌の固定接続2を含めJoint primは45 |
| 形状データ | USD探索で計1,094,342面。衝突用等も含む探索値で、描画面だけの値ではない |
| 終了 | 標準120秒の終了監視を設定し、タイムアウトせず終了コード0 |
| GPUメモリ | 3秒間隔の観測中最大1,282MiB。厳密な瞬間ピークではない |
| プロセスメモリ | 同観測中最大約4.81GiB（Windows Working Set） |
| 保存容量 | 今回の成果・ログ約38.5MiB。Isaac Simの共有キャッシュ増分は含まない |

この表の関節数はUSD定義の集計です。後続の追加確認ではPhysXの実行時43 DOFも確認しました。借用するG1とハンド・ファームウェア・機能が一致するかは現地確認が必要です。

## 画像とファイル

- [斜めからのG1画像](runs/g1_official/g1_three_quarter.png)
- [正面のG1画像](runs/g1_official/g1_front.png)
- [検証結果](runs/g1_official/result.json)、[目視・終了の確認記録](runs/g1_official/verification.json)
- [関節名・軸・可動範囲の一覧](runs/g1_official/joints.json)
- [保存シーン（参照形式）](runs/g1_official/g1_scene.usda)
- [保存シーン（形状を展開したローカル版、約37.8MiB）](runs/g1_official/g1_scene_flat.usdc)
- [実行ログ](runs/g1_official/stdout.log)、[終了コード](runs/g1_official/exit-code.txt)、[資源観測](runs/g1_official/resources.csv)

画像は実際のIsaac Simの描画です。生成AIの構想イラストでも実機写真でもありません。保存シーンには静止したG1、床、照明、カメラを含みます。通常の画面で開く場合は、Isaac Sim の File → Open から `g1_scene_flat.usdc` を選び、`/World/Camera` を使用します。保存シーンのheadless再読込は追加試験で成功しました。GUI操作とネットを切断した状態での再読込は未検証です。

## 失敗の切り分けと以前の結果の訂正

最初に見つけた `C:\isaacsim\exts\isaacsim.asset.transformer.rules\data\tests\G1\g1.usda` は、外観表示用の完全なG1ではなくvariant処理のテスト用データでした。本体baseの全41メッシュは各10三角形だけで、形状の小片が各部に分布しています。メッシュ数・全体BBox・関節数のチェックだけでは、この欠落を見抜けませんでした。

`runs/g1_visual/`（MinimalRendering）と `runs/g1_rtx/`（RealTimePathTracing）は、このテスト資産を描画した比較記録です。どちらも画像保存と正常終了はできましたが、**全身外観の検証としては失敗**です。レンダラ変更でも同じ断片になり、正式カタログ資産への変更で全身が描画できたため、テスト資産の形状省略が原因と判断しました。MinimalRendering自体の不具合を確認したものではありません。

古い `g1-result.json` や `runs/g1_visual/result.json` の `passed` は構造・保存処理の確認だけを示します。全身描画や正常終了まで保証する項目ではありません。今回のスクリプトでは構造チェック・画像保存・目視評価を分けています。

初回の描画試験はシェーダーコンパイル待ちを含め起動約214秒でした。以前の10秒設定での終了タイムアウトは再現せず、今回の3回の描画試験はいずれも終了コード0でした。ただし、以前の異常の原因が10秒不足だったと断定するものではありません。

## 再実行

作業フォルダーで次を実行します。正式アセットはNVIDIAの配信先から必要な参照データが読み込まれるため、初回にはネット接続が必要です。大きなアセット一式やUnitree公式sim環境は追加インストールしていません。

```powershell
& C:\isaacsim\python.bat .\isaac_check\g1_visual_check.py --source official --output .\isaac_check\runs\g1_latest
```

全体の監視上限は600秒、終了処理の監視上限は120秒です。スクリプトはタイムラインを再生しません。出力の `structural_checks_passed` と `image_files_written` に加え、画像の確認とプロセス終了コードの確認が必要です。

VRAMは8GBです。今回の静止モデル1体の成功は、大きな工場シーン、複数体、学習や歩行制御まで動く保証ではありません。以前確認した同梱checkerの最低10GB・公開要件16GBには届いていません。今回ドライバやパッケージを変更していません。

## 高レベルAPIと企画への使い方

[API互換性の調査メモ](API_COMPATIBILITY.md) に根拠をまとめました。モデルを読み込んでも、実機の発話・登録ジェスチャー・移動サービスが自動で使えるわけではありません。確認したUnitree公式simの通信実装も、今回の高レベルAPIサンプルとは直接互換ではありません。

「合図の復唱パートナー」は、認識候補・人の確認・取消の状態を模擬応答に変換し、G1モデルの横に表示するところまで実装・確認しました。実機用のアダプターは未実装です。実機では許可された発話・既成ジェスチャーへ割り当てます。模擬表示・人の確認・API成功・実機の動作完了は別々に扱います。

## モデルの出典

- [NVIDIA Isaac Sim 6.0のロボット一覧](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/assets/usd_assets_robots.html)：G1は45 joints / 43 DOFs、BSD-3表記。
- [NVIDIAのG1入口USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Robots/Unitree/G1/g1.usd)：検証で使用した配信先。
- 配信ルートはローカル `isaacsim.storage.native/config/extension.toml` の設定を `get_assets_root_path()` で取得。

保存した派生シーンは、この配信元のモデルを使った手元の検証用シーンです。
