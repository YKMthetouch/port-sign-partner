# 開発・シミュレーション再開ガイド

このガイドはチームの人と開発支援AIの両方に向けたものです。コマンドは公開ソースのルートでPowerShellから実行します。公開整理時に、別の作業コピーでアプリ・SDKのPixi新規導入、3モデルのダウンロードとハッシュ、音声資産の展開、preflight成功を確認しています。ただし空の別Windows PCから全工程を実行した結果ではありません。

最初に[README](../README.md)で最終デモの構成、[HANDOVER](../HANDOVER.txt)で操作上の注意、[AGENTS.md](../AGENTS.md)で開発時の方針を確認してください。

## 何を再開するか

| 作業 | 必要なもの |
| --- | --- |
| 文字入力・PCカメラの模擬デモ | Windows、Pixiのアプリ環境とSDK環境、姿勢モデル、`app-assets` |
| マイク入力 | 上記に`integrations/local_speech`の環境とWhisperモデルを追加 |
| G1センサー表示 | SSH用環境、機体別ローカル設定、機体の認証情報・ホスト鍵 |
| 独自モーションのCPU学習 | `integrations/motion_rl`の環境、公式モデル、`simulation-assets`、`training-results` |
| 元キャプチャの解析・候補出力 | 上記に`motion-data`を追加 |
| 発表資料の閲覧・再編集 | `presentation` |

**今回のPPO学習にIsaac Sim、Isaac Lab、WSL、CUDAは必須ではありません。** 現行学習はWindows上のMuJoCoとCPU版PyTorchです。Isaac Simは別のモデル・描画・既存ポリシー検証に使用したもので、主経路の再構築に混ぜる必要はありません。

## Windowsの環境を作る

展開先は`C:\dev\port-sign-partner`など短いパスを使ってください。深い作業フォルダではPyTorch導入時にWindowsのMAX_PATH制限で失敗しました。Windows設定を変える前提にはせず、短い展開先で回避します。Simulation用の構築スクリプトも長すぎるパスを検出します。

標準の構築入口は`tools/setup_workspace.ps1`です。`-Profile App`はアプリ、`Simulation`は物理学習、`All`は両方を対象にします。Pixi自体が未導入なら`-InstallPixi`を指定します。パッケージ取得のためインターネットが必要です。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\setup_workspace.ps1 -Profile All -InstallPixi
```

`All`では基本資産も取得します。追加取得や復元には、同じReleaseの資産を指定します。以下はアプリ用Pythonを用意した後の取得例です。GitHubのソースZIPだけには音声・学習結果・原本モーションは入りません。ZIPを取得済みなら構築時に`-AssetDirectory`でそのディレクトリを指定できます。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\fetch_release_assets.py --bundle app-assets
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\fetch_release_assets.py --bundle simulation-assets
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\fetch_release_assets.py --bundle training-results
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\fetch_release_assets.py --bundle motion-data
```

配布資産を取得できない場合は、同じ版のRelease ZIPを手動でリポジトリ直下へ展開します。違う版のmanifest・WAV・学習datasetを混ぜないでください。

### アプリ環境を個別に確認する

以下は既存のPixi定義と実際のCLIです。SDKも分離環境に置きます。

```powershell
pixi install --locked --manifest-path .\gesture_lab\pixi.toml
pixi install --locked --manifest-path .\humanoid_hackathon_env\pixi.toml
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\prepare_pose_models.py
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\prepare_pose_models.py --check-only
pixi run --manifest-path .\humanoid_hackathon_env\pixi.toml verify-sdk
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\preflight.py --motion-backend builtin
```

姿勢モデル2本に加え、既定では人物検出モデルも取得します。`--skip-object-detector`なら姿勢2本だけです。`--check-only`は通信・書き込みをせず、byte数とSHA256を検証します。モデル取得は検証済みの一時ファイルを最後に置き換えるため、途中で失敗しても元ファイルを上書きしません。

アプリは`START_PORT_PARTNER.cmd`で起動します。既定はMockで、実機出力は行いません。音声入力を追加する場合の実際の導入スクリプトは次です。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\integrations\local_speech\setup_local_speech.ps1
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\speech_selftest.py
```

### MuJoCo環境を個別に確認する

学習用の環境はPython 3.12です。`setup_workspace.ps1 -Profile Simulation`ではPixiから専用Pythonを用意し、`integrations/motion_rl/.venv`を作ります。アプリ用PythonやロボットSDK環境へ学習パッケージを混ぜません。

既存の`integrations/motion_rl/setup.ps1`は、その場所に仮想環境がなければPATH上の`python`で作成します。手動実行では先にPythonの版を確認してください。スクリプトはCPU版PyTorch、固定版依存関係、Unitree公式モデルを導入して検証します。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\integrations\motion_rl\setup.ps1
& .\integrations\motion_rl\.venv\Scripts\python.exe -m pip install -r .\motion_training\requirements_arms_extra.lock.txt
& .\integrations\motion_rl\.venv\Scripts\python.exe -m pip check
& .\integrations\motion_rl\.venv\Scripts\python.exe .\integrations\motion_rl\check_setup.py
```

主な固定版はMuJoCo 3.3.7、Stable-Baselines3 2.7.1、PyTorch 2.8.0 CPUです。腕学習用の追加依存は`requirements_arms_extra.lock.txt`のSciPyとOpenCVです。`check_setup.py`の成功は物理環境の導入確認であり、PPOを学習した証拠ではありません。

初期導入時のこの分離環境は約3.4GiBでした。パッケージキャッシュ、成果物、Release資産は別に容量を使います。学習はCPUを使い、既定の8環境も`DummyVecEnv`による逐次ステップです。8プロセス並列ではありません。

## コードの入口

| パス | 主な責務 |
| --- | --- |
| `gesture_lab/start_port_demo.ps1` | Mock／ReadOnly／Trialの起動、事前確認、ローカル設定の受け渡し |
| `gesture_lab/dimos_desk.py` | ブラウザUIと限定ツール接続口のサーバー起動。dimOS本体やLLMは起動しない |
| `gesture_lab/desk.py` / `desk_runtime.py` | HTTPルートとアプリの状態・各入力経路の統合 |
| `gesture_lab/web/index.html` / `web/app.js` | ブラウザ画面、入力、進行状況、センサー表示 |
| `gesture_lab/camera_source.py` / `static_crane_vision.py` | PC映像、姿勢推定、最終6ポーズ、繰り返し抑制 |
| `gesture_lab/intent_commands.py` / `command_runtime.py` | 定義済みのクレーン指示と進行管理 |
| `gesture_lab/speech_input.py` / `speech_worker.py` | 録音要求とオフラインASRの分離プロセス |
| `gesture_lab/signal_catalog.py` / `command_audio.py` | 声・人格・速度・復唱文と音声クリップの対応 |
| `gesture_lab/builtin_crane.py` | 最終実機で使った7つの既存動作の割当、音声→動作→復帰 |
| `gesture_lab/bridge_client.py` / `robot_bridge.py` | 別Python環境に置いたSDKとの通信 |
| `gesture_lab/sensor_source.py` / `g1_sensor_ssh_worker.py` / `g1_sensor_remote.py` | G1センサーの読み取りとブラウザ表示用データ |
| `gesture_lab/locomotion_intents.py` | 「G1、右へ5度旋回」など、G1を明示した言語指示の解析 |
| `motion_training/train_arms.py` / `arms_env.py` | 腕14関節のPPO学習とMuJoCo環境 |
| `motion_training/arms_replay.py` / `export_arms.py` | 保存指令の再シミュレーション、照合済み候補の書き出し |

## 変更後に行うオフライン試験

まず変更した経路の試験を選びます。以下のPythonコマンドは既存環境で実際に実行し、2026-12-02の整理時点で55件成功しました。公開コピーを新PCへ導入した結果とは区別してください。

```powershell
Push-Location .\gesture_lab
& .\.pixi\envs\default\python.exe -m unittest discover -s tests -p test_intent_commands.py -v
& .\.pixi\envs\default\python.exe -m unittest discover -s tests -p test_static_crane_vision.py -v
& .\.pixi\envs\default\python.exe -m unittest discover -s tests -p test_builtin_crane.py -v
Pop-Location
& .\gesture_lab\.pixi\envs\default\python.exe -m unittest discover -s motion_training\tests -p test_capsule_import.py -v
```

フロントエンドの試験はNode.jsを使います。アプリを動かすだけならNodeは不要ですが、CJSテストを実行するには`node`がPATHにあることが必要です。共有コピーでは既存Nodeの実行ファイルを明示して11本のCJS試験を実施し、成功しました。既定の声を四国めたんへ変更した際の古いHaruka期待値も修正済みです。

```powershell
node .\gesture_lab\tests\test_builtin_crane_frontend.cjs
node .\gesture_lab\tests\test_static_pose_frontend.cjs
```

全Python試験を広げる場合は`pixi run --manifest-path .\gesture_lab\pixi.toml test`です。開発途中の成果物や任意環境を必要とする試験もあるため、資産不足をアプリの回帰と取り違えないでください。`preflight.py`の既定は`learned_arm`なので、最終構成の確認では必ず`--motion-backend builtin`を指定します。

共有コピーでは関連するPython95件、CJS11本、`handsign_smoke.py`、`port_task_smoke.py`、資産展開の10検査が成功しました。一部の古いテストは平坦importを使うため、まとめて実行する際は`gesture_lab`と`gesture_lab/tests`の両方を`PYTHONPATH`へ含めます。

物理環境の再構築後は次で、7参照の物理演算と、新しい小型方策の256ステップの最適化を確認できます。保存済み方策は上書きしません。この短い試験は精度評価や実機試験の代わりではありません。

```powershell
& .\integrations\motion_rl\.venv\Scripts\python.exe .\tools\verify_simulation.py --ppo-smoke
```

## 学習を再開する

共有した学習資産のうち、最新候補は次の組です。旧14関節候補や10関節候補を混ぜず、同じReleaseに含まれるデータ・方策・モデルを使います。

- 別PC用dataset: `motion_training/runs/arms14_demo_hand_v4_portable`
- 学習run: `motion_training/runs/arms14_ppo_hand_v1`
- 方策: 上記run内の`policy_best.zip`
- 結果: `evaluation.json`、`replay/replay_evaluation.json`、`review_summary.json`
- 候補ライブラリ: `exported/library.json`

この実験は固定胴体・固定腰脚における14関節の参照追従です。portable版は元の配列・幾何を維持し、XML内の作成PCの絶対meshdirを相対化した別datasetです。元の方策や評価結果のハッシュを成功扱いのために書き換えません。データの読み込み、物理モデルのハッシュ照合、必要なメッシュが成立した状態で、別runへ学習できます。次のCLIは実際に`--help`を確認したものです。出力先は存在しない新規ディレクトリにします。

```powershell
& .\integrations\motion_rl\.venv\Scripts\python.exe .\motion_training\train_arms.py --dataset .\motion_training\runs\arms14_demo_hand_v4_portable --output .\motion_training\runs\team_arms14_run01 --steps 524288 --envs 8 --evaluation-every 65536
```

既存方策を読み込んで追加学習するときは、上のコマンドに次のオプションを追加します。

```text
--resume .\motion_training\runs\arms14_ppo_hand_v1\policy_best.zip
```

`--steps`は新しい実行で要求するステップ数です。小さな値にすれば学習処理の試験はできますが、学習前後と最後の評価には別途時間がかかります。少数ステップで品質を確保できるとは限りません。途中停止は対象の新規runに`stop_requested`という空ファイルを作る方式がコードにあります。既存の成果物を削除する方式ではありません。

学習完了後、保存した指令を新しい物理エピソードで再生評価します。

```powershell
& .\integrations\motion_rl\.venv\Scripts\python.exe .\motion_training\arms_replay.py --dataset .\motion_training\runs\arms14_demo_hand_v4_portable --run .\motion_training\runs\team_arms14_run01 --output .\motion_training\runs\team_arms14_run01\replay
```

その評価に合格し、元ZIPも復元できている場合に候補を別ディレクトリへ書き出します。`export_arms.py`は元ZIP、方策、評価、rollout、モデルの同一性を検査します。自動で実機へ登録・送信する処理ではありません。

```powershell
& .\integrations\motion_rl\.venv\Scripts\python.exe .\motion_training\export_arms.py --dataset .\motion_training\runs\arms14_demo_hand_v4_portable --run .\motion_training\runs\team_arms14_run01 --output .\motion_training\runs\team_arms14_run01\exported --candidate
```

確認する記録は`status.json`の実ステップ数と最適化回数、`evaluation.json`の重み変化・PD比較・接触・追従誤差、`replay/replay_evaluation.json`の条件別結果です。評価値はそのモデル・条件内での結果であり、実機適合のフラグへ自動変換しません。

### 元モーションから取り込む

`motion-data`を展開すると、元ZIPが`motion/`へ戻ります。取り込みは制限付きの解析処理を使用します。任意のpickleを直接`pickle.load`する手順へ置き換えません。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\motion_training\batch_capsules.py --input .\motion --output .\motion_training\runs\team_capsules01 --assumed-profile gmr_g1_29dof_xyzw --acknowledge-unverified-source
```

`--acknowledge-unverified-source`は、提供データの生成ツールが未確定であることを踏まえたオフライン解釈の指定です。関節順や合図の意味を実証した宣言ではありません。元6本から7指示にする際、停止は提供3のframe486から派生した保持参照です。

最新datasetの作成は、取り込み→IK調整→短縮・速度調整→手の衝突形状を含む再調整→再学習という複数段階です。単にZIPを取り込んだだけで最新候補を再現しません。`arms_dataset.py`などには既存catalogの固定パスも残るため、別データを使用する際は入口を明示的に引数化することが次の課題です。

### 動画を作る

`render_arm_comparison.py`は保存済み配列を描画する処理で、学習や実機送信をしません。比較には元catalog `motion_training/runs/capsules_20261128_v2`と対応する参照も必要です。dataset・runだけの取得では不足する場合があります。

```powershell
& .\integrations\motion_rl\.venv\Scripts\python.exe .\motion_training\render_arm_comparison.py --run .\motion_training\runs\team_arms14_run01 --dataset .\motion_training\runs\arms14_demo_hand_v4_portable --output .\motion_training\runs\team_arms14_run01\comparison --fps 15 --speed 1.25
```

動画の再生速度を変えても学習品質や実機での動作速度が変わったとは説明しません。シミュレーション動画と最終実機の既存動作は別の成果です。

## 実機と接続する場合

環境構築やオフラインテストから実機接続へ自動で進めません。今回の依頼に実機試験が含まれるときに、機体と設定に応じて明示します。

`start_port_demo.ps1 -Mode ReadOnly`は腕出力OFFですが、音声送信は可能です。`-Mode Trial -MotionBackend Builtin`は既存腕動作の試験用です。G1本体の移動・旋回はさらに`-EnableLocomotion`が必要で、カメラポーズから移動は要求しません。SSH設定と機体側条件はREADMEを参照してください。

独自モーションを使う`LearnedArm`は実験経路です。最終のデモ成功実績を、独自モーションの実機成功として使わないでください。特に固定胴体の合格だけでは、実機の立位保持や制御権を返した後の挙動は分かりません。

## 既知の問題と次の開発候補

| 項目 | 現状と次の作業 |
| --- | --- |
| 新PCへの完全導入 | 空のWindows環境で全工程は未再実行。モデル取得・資産展開・依存導入・Mock起動を継続的に確認する |
| 履歴とportable dataset | 新規学習にはportable版を使用。旧datasetの個人絶対パスを含むXMLは公開から除外したため、旧exportは履歴として保存し、そのまま独自モーションの検証・実機起動には使用しない。Builtin経路への影響はない |
| 元ZIPから最新datasetまで | 途中catalog・IKキャッシュ・前段runへの依存がある。一つの設定ファイルから再生成できるよう工程を整理する |
| ポーズ判定 | 使いやすさを優先した静止ポーズ。人・服装・照明・画角を変えた実測精度と誤認識率は未計測 |
| 連続入力と遅延 | 中立姿勢による再入力条件、音声と腕の応答待ちが体感遅延に影響する。各段階の時刻を計測して改善する |
| 独自モーション | 学習・固定胴体再生は実施済み。全身バランス、実機制御の取得／返却、実際の手形状との差は別検証が必要 |
| G1センサー | カメラ・LiDARは表示経路。人物との距離、時刻同期、校正、自動回避は未完成 |
| 人への注意 | 最終デモでは注意音声OFF。再開するなら遅延と誤警報を評価してから用途を決める |
| LLM・dimOS | 連携の検証資産はあるが最終経路では未稼働。導入する場合は提案と実行を区別するインターフェースから設計する |
| 音声の新規生成 | 再生はWAVで完結。VOICEVOX COREを新規導入する自動化は別途整理が必要 |

成果を報告するときは「コードがある」「Mockが通る」「物理学習・評価済み」「実機で目視・聴取した」を分けます。次の担当者がどこから再開できるかが明確になります。
