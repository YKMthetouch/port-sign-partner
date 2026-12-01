# Unitree公式 G1 29自由度 velocity policy

2026年11月28日、公式配布元から重み・設定・モデルを取得し、CPU推論と短い物理試験まで実施しました。
追加のPythonパッケージは入れず、既存OpenCV DNNとIsaac Simを使用しています。

## 後続の14秒試験（最新）

同じモデル・同じ0.2m/s指令で、配布用gainと学習時`UNITREE_G1_29DOF_CFG`のgainを比較しました。
配布用gainは前進区間末尾の速度がほぼ0へ収束。学習時gainでは持続前進と停止指令後の減速を確認しました。
末尾2秒の前進速度は約0.253m/s、停止後は平面速度約0.032m/s。足リンクの上下動も約2.7〜2.9cmありました。
ただし前進終了時の向きは約25度ずれ、その場旋回も指令を追従しませんでした。全動作の合格ではありません。

学習時gainとの差は腰roll/pitchのKp（配布用200、学習40）と腕・手首のKd（配布用10、学習1）です。
2点を同時に変更したローカル移植試験であり、実機用設定の誤りや実機歩行性能は判断しません。
`g1_walk_probe.py --gains training`で切り替え、取得した`deploy.yaml`はそのまま保持しています。

- [総合レポートと速度グラフ](../../runs/offline_suite/index.html)
- [前進・停止の確認回](../../runs/offline_suite/sim_forward_training_verified/result.json)
- [その場旋回](../../runs/offline_suite/sim_turn_training/result.json)
- [公式ソースとの照合](../../runs/offline_suite/policy_diagnostics/source_audit.json)
- [OpenCV 4.13/5.1の40入力比較](../../runs/offline_suite/policy_diagnostics/comparison.json)（最大差約9.54e-7、ONNXRuntime未比較）

以下は最初の5秒試験と取得内容の記録です。

## 取得物

| ファイル | 出典・用途 |
| --- | --- |
| `exported/policy.onnx` | Unitree公式 `unitree_rl_lab` のvelocity/v0。1,658,204 bytes |
| `params/deploy.yaml` | 同じcommitの観測・履歴・関節順・ゲイン・行動変換設定 |
| `LICENCE.upstream` | 同じリポジトリのApache-2.0ライセンス原文 |
| `model/` のUSD4ファイル | Unitree公式 `unitree_model` のG1 29自由度モデル。28,350,110 bytes |
| `manifest.json` | 全取得ファイルの固定URL・サイズ・SHA-256 |

全体は約28.6MiBです。モデルのbase USDは配信メタデータのSHA-256とも一致しました。
ここでの29自由度モデルは、本体29関節を持ち、指の可動関節14個は含みません。以前のNVIDIAカタログ43自由度モデルとは分けてあります。

出典：

- [公式ポリシーの固定commit](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0)
- [公式モデルの固定revision](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/323e350252b9c3aee9c40acbfdad84f6ce46a5ac/G1/29dof/usd/g1_29dof_rev_1_0)
- [学習対象ロボット・駆動設定](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py)

## CPU推論の確認

[g1_policy_runtime.py](../../g1_policy_runtime.py) で、入力`(1,480)`から出力`(1,29)`を得られました。
履歴の順番、前回行動、関節名対応、有限値、無効入力時の状態維持など12項目が成功しました。
既存gesture環境のOpenCV 5.1で100回の推論は中央値約0.21ms、p95約0.31msでした。
合成した静止状態でのCPU計算の測定で、物理計算・画像描画や実機の制御周期を含みません。
[測定結果](../../runs/policy_inference/result.json)

設定上のポイント：

- 角速度3、重力方向3、速度指令3、関節角差29、関節速度29、前回行動29の各項目に5履歴。項目ごとに古い→新しい履歴を並べます。
- 制御周期20ms。関節位置目標は `0.25 × action + offset`。
- gain配列はSDK motor順、offsetと行動はpolicy順。`joint_ids_map`で対応を取ります。
- `joint_names`の29関節を名前で照合します。43自由度の配列へそのまま代入する実装にはしていません。

## 物理シミュレーションの結果

[g1_walk_probe.py](../../g1_walk_probe.py) でCPU PhysXへ接続しました。
物理200Hz・policy50Hz、重力-9.81m/s²、自己衝突ON、solver 8/4、armature 0.01です。
2秒の静止指令に続き、3秒間だけ前方0.2m/sを指令しました。物理時刻が実際に5秒進んだことも確認しています。

| 試験 | 結果 |
| --- | --- |
| 初回 | 前進指令中に約12.5cm、転倒判定なし |
| 初期描画の同期を修正した確認回 | 前進指令中に約8.0cm、転倒判定なし |
| 各回の制御更新 | 250回、物理1000ステップ |
| 設定した前進量の基準 | 3秒の前進指令区間で15cm以上。両回とも未達 |
| 終了コード | 1。前進量の基準未達を表すもので、例外や終了タイムアウトではない |

**重みの取得・推論・物理への接続は確認できましたが、歩行性能の確認は完了していません。**
指令どおりの速度なら3秒で約60cmが目安ですが、この試験は約8〜12.5cmでした。
転倒判定はベース高さ0.35m未満または胴体の上向き成分0.5未満で判定した限定的なものです。
足の接触・滑り・歩容の評価、長時間の安定性、外乱への耐性は調べていません。

これはローカルに作成した最小の移植試験で、公式Isaac Lab環境の完全再現ではありません。
gainは公開`deploy.yaml`、effort/velocity上限とarmatureは同commitの`UNITREE_G1_29DOF_CFG`を使っています。
deployと学習設定には腕などのgainの差があり、床の接触条件・初期状態も含めて照合が残っています。
初回の最初の画像は、PhysXへ設定した位置が描画へ反映される前の画像でした。確認回では1ステップの姿勢保持で同期してから撮影し、この差も記録しています。

- [確認回の結果](../../runs/g1_walk_checked/result.json) / [時系列](../../runs/g1_walk_checked/trajectory.json)
- [初期姿勢](../../runs/g1_walk_checked/00_initial.png) / [5秒後](../../runs/g1_walk_checked/02_final.png)
- [初回の結果](../../runs/g1_walk/result.json)

## 今回のハッカソンとの関係

このpolicyはシミュレーター内の関節目標を計算するもので、実機の `LocoClient.Move` を実装するものではありません。
借用G1へ送る低レベル制御としては利用しません。実機側は引き続き配布資料で認められた高レベルAPIを使う計画です。
本ファイル群にDDS・実機SDKの接続処理はありません。

作業フォルダーから再実行できます。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\isaac_check\g1_policy_runtime.py --self-test --joints-json .\isaac_check\runs\g1_official\joints.json
& C:\isaacsim\python.bat .\isaac_check\g1_walk_probe.py --output .\isaac_check\runs\g1_walk_latest
```

Isaac Sim側の試験は240秒の全体監視、120秒の終了監視を設定しています。
