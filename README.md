# 港の合図パートナー

利用条件：許可されたチームメンバーの非商用利用・改変を対象とします。[LICENSE.md](LICENSE.md) / [第三者の権利・出典](THIRD_PARTY.md)。公開閲覧は可能ですが、一般向けのOSSライセンスではありません。

北九州市フィジカルAIハッカソンで制作した、港湾作業の合図を人とヒューマノイドで共有するデモです。PCカメラのポーズ、音声、文字から指示を受け取り、G1が音声でクレーンの動きを知らせ、腕の既存動作で応答します。

人が使い慣れた合図と、表情のある声・身振りを組み合わせることがコンセプトです。最終デモの入力ポーズは認識しやすい形へ簡略化し、G1の応答も既存動作へ置き換えています。標準クレーン合図をそのまま再現する完成品ではなく、クレーン本体の操作には接続していません。

## 最終デモでできること

| 項目 | 最終構成・確認範囲 |
| --- | --- |
| カメラ入力 | PCカメラとMediaPipeで6種類の静止ポーズを認識 |
| 音声・文字入力 | 左右移動、巻き上げ、巻き下げ、停止、非常停止、作業完了の7種類。音声認識はローカルのfaster-whisper small |
| 復唱 | クレーンの動きを周囲へ案内。既定の声は四国めたん。声、話し方、速度を変更可能 |
| G1の腕 | 高レベルAPIの既存動作7種類と腕の復帰。会場で音声と実動作を確認 |
| G1カメラ・LiDAR | SSH経由で機体内の既存カメラ・ROS 2点群を読み取り、ブラウザに表示。PCのポーズ認識とは別経路 |
| 周囲の人への注意 | 人物検出を試作。最終デモでは接近時の注意音声をOFFにし、センサー欄を残した |
| G1本体の移動・旋回 | 明示的にG1を呼ぶ言語指示用の機能を実装。既定では出力OFF。会場では短い右旋回と停止を確認し、並進移動は未確認 |
| 独自モーション | MuJoCo上でPPO学習と評価を実施。最終実機デモには採用せず、既存動作で代用 |
| dimOS・LLM | 連携検証コードと限定したツール接続口あり。最終アプリはdimOSランタイムやLLMを起動せず、定義済みの指示を処理 |

各ディレクトリのREADMEや試験記録には、開発途中の仕様も残っています。最終デモの範囲はこのREADMEと[HANDOVER.txt](HANDOVER.txt)を参照してください。

開発を再開する方は[環境構築・学習ガイド](docs/DEVELOPMENT.md)、AIエージェントは[AGENTS.md](AGENTS.md)から始めてください。[確認結果](docs/VALIDATION.md)と[Discord向け案内・AIへの指示例](docs/SHARE_WITH_TEAM.md)もあります。

## 構成

```mermaid
flowchart LR
  PC[PCカメラ] --> Pose[MediaPipe・静止ポーズ判定]
  Mic[PCマイク] --> ASR[faster-whisper]
  Text[文字入力] --> Intent[指示の解釈]
  ASR --> Intent
  Pose --> Flow[復唱・応答の進行管理]
  Intent --> Flow
  Flow --> Voice[生成済み音声WAV]
  Voice --> SDK[Unitree高レベルAPI]
  Flow --> SDK
  SDK --> G1[G1のスピーカー・既存腕動作]
  Sensor[G1カメラ・LiDAR] --> SSH[読み取り専用SSH中継]
  SSH --> UI[ブラウザのセンサー表示]
  Capture[独自モーションデータ] --> RL[MuJoCo・PPO学習]
  RL --> Video[評価・シミュレーション動画]
```

## WindowsでPCデモを開く

Windows 64bitと、コマンドが使用できるPixiが必要です。最初の導入はインターネットに接続して行います。アプリ用Python 3.11とSDK用Python 3.10を別環境に作成します。既存の仮想環境を他PCへコピーする構成ではありません。

**展開先は`C:\dev\port-sign-partner`など短いパスを推奨します。** 深いフォルダではPyTorch導入時にWindowsのパス長制限へ達したため、特にシミュレーションを使う場合は短い場所に置いてください。AIによる環境構築・開発再開とPPO学習の手順は[開発ガイド](docs/DEVELOPMENT.md)、AI向けの入口は[AGENTS.md](AGENTS.md)です。

1. このリポジトリを取得し、書き込み可能なフォルダに展開します。
2. 同じ版のReleaseから`app-assets.zip`を取得し、リポジトリ直下へ展開します。`gesture_lab/assets/audio/manifest.json`と各WAVが配置されることを確認してください。GitHubの「Download ZIP」だけでは音声ファイルは入りません。
3. リポジトリ直下でPowerShellを開き、2つの環境を導入します。

```powershell
pixi install --locked --manifest-path .\gesture_lab\pixi.toml
pixi install --locked --manifest-path .\humanoid_hackathon_env\pixi.toml
```

4. モデルを取得します。取得元・固定リビジョン・SHA256は`gesture_lab/models/manifest.json`と`object_detector_manifest.json`にあります。取得処理はハッシュを確認して保存します。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\tools\prepare_pose_models.py
```

姿勢モデルは`pose_landmarker_lite.task`と`pose_landmarker_full.task`、人物検出用は`efficientdet_lite0_int8.tflite`です。
5. SDKとローカル資産を確認します。次の確認ではカメラ、スピーカー、実機通信を開始しません。

```powershell
pixi run --manifest-path .\humanoid_hackathon_env\pixi.toml verify-sdk
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\check_runtime.py
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\preflight.py --motion-backend builtin
```

6. `START_PORT_PARTNER.cmd`を開きます。ブラウザに模擬実行版が表示されます。画面の案内に従って準備し、「カメラを開始」でPCカメラを開いてください。最初のクリックでブラウザの音声再生も有効になります。

模擬実行でもSDK環境と音声資産が必要です。G1には送信せず、PCで入力・復唱・処理状況を確認できます。既定の画面は`http://127.0.0.1:8765`ですが、使用中なら空きポートへ切り替わります。実際に開いたURLを使ってください。

### 音声入力を追加する

文字入力とPCカメラの確認後、必要に応じて実行してください。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\integrations\local_speech\setup_local_speech.ps1
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\speech_selftest.py
```

セットアップは分離した仮想環境へ依存関係を導入し、固定版の`Systran/faster-whisper-small`をダウンロードします。通常の認識処理ではダウンロードせず、録音を外部サービスに送信しません。「音声で入力」でマイクを許可し、10秒以内の指示を録音して送ります。例えば「右へ移動してください」「巻き上げてください」「作業完了です」を使用できます。

声の再生はReleaseに含める生成済みWAVを使用します。四国めたんの再生だけならVOICEVOXエンジンの常駐は不要です。新しい発話の生成環境は別途必要で、`integrations/voicevox/prepare_voices.py`だけではVOICEVOX本体を導入できません。

## カメラのポーズ

左右は操作者自身の左右です。頭、肩、肘、両手が画角に入る位置で、ポーズを短く保ってください。PC音声の「合図をどうぞ」が入力開始の目安です。

| 指示 | 最終版の入力ポーズ |
| --- | --- |
| 右への水平移動 | 左手を腰へ、右腕を右へ伸ばす |
| 左への水平移動 | 右手を腰へ、左腕を左へ伸ばす |
| 巻き上げ | 左手を腰へ、右腕を上へ伸ばす |
| 巻き下げ | 両腕を下げ、左右へ開いて「ハ」の字にする |
| 停止 | 両腕を上げる。音声は「停止」、G1の応答は拒否ポーズを使用 |
| 作業完了 | 両手で頭上に丸を作る |

**同じ合図をもう一度出す前には、両腕を下げた中立姿勢を一度挟んでください。** 繰り返し送信を防ぐ仕組みです。G1が動作・復帰している間は、通常の次の動作をキューにためません。カメラの停止ポーズは停止・非常停止を統合していますが、文字・音声では両者を指定できます。

G1の応答は「合図を受け付けた」という意味付けです。右＝right hand up、左＝x-ray、巻き上げ＝high wave、巻き下げ＝clap、停止＝hands up、非常停止＝reject、作業完了＝high fiveです。応答動作そのものは荷の移動方向を再現しません。

## G1へ再接続するとき

公開セットにはパスワード、秘密鍵、会場機体のSSHホスト鍵、実行中セッションを含めません。別PCから実機接続する場合は、使用する機体と現場の条件に合わせた設定が必要です。配布資料と機体管理者の案内を確認してください。当日のPC設定は`192.168.123.99/24`、ゲートウェイ空欄でした。

センサー取得用Python環境は`integrations/g1_sensor_ssh/.venv`です。確認済み環境はPython 3.12で、依存関係は同ディレクトリの`requirements.lock.txt`に記載されています。機体内には追加インストールせず、既存のPython・OpenCV・ROS 2を使用します。

`integrations/g1_sensor_ssh/config.example.json`を基に、機体の接続先、既存カメラデバイス、ROS設定、LiDARトピックを記載したローカル設定を作成してください。`known_hosts`はその機体について確認したSSHホスト鍵のファイルを指す必要があります。元の会場用`notes/`参照は公開セットでは復元しません。パスワードは起動時の非表示入力、またはローカル鍵を使用します。

設定後は、まず腕出力を無効にした起動が可能です。`<ローカル設定JSONの絶対パス>`は実際のパスへ置き換えてください。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\gesture_lab\start_port_demo.ps1 -Mode ReadOnly -MotionBackend Builtin -SensorConfig "<ローカル設定JSONの絶対パス>"
```

`ReadOnly`は腕出力を無効にするモードで、案内音声の送信は可能です。G1カメラ・LiDARは画面の開始操作で接続します。腕の試験用モードは同スクリプトの`Trial`です。移動・旋回の出力はさらに別の明示的なオプションで、標準起動では有効にしません。

最終会場試験では、G1カメラの640×480映像と`/utlidar/cloud_livox_mid360`の点群を確認しました。映像は最大約3fps、点群は表示用に間引きます。カメラと点群の校正・人物までの距離の統合推定・自動回避は完成していません。

## 独自モーションと物理学習

`motion_training/`に前処理・学習・評価のコード、`integrations/motion_rl/`にMuJoCo環境の導入コードがあります。Unitree公式G1モデルを用い、MuJoCoの物理ステップとPPOの更新を行った学習です。映像を描画しただけの処理とは区別しています。

最終の腕学習は体幹・腰・脚を固定した条件です。学習結果は直立バランス、歩行、接地の乱れへの耐性を実証するものではありません。**学習済み独自モーションは最終実機デモへ採用していません。** 実機動作の成功実績とシミュレーションの評価を分けて扱ってください。

元のモーションZIPはソース本文へ入れず、Releaseの`motion-data`として別添します。生成ツールの仕様は未確定で、解析時の関節順・回転形式は条件付きの解釈です。別PCでの学習には、Releaseに含める`arms14_demo_hand_v4_portable`を使用します。原本・学習成果を保持し、メッシュパスを移植した別datasetです。元ZIPから最新datasetまでの工程には既存catalogや中間成果への依存があり、完全な一括再生成は未整理です。具体的な構築・再学習は[開発ガイド](docs/DEVELOPMENT.md)を参照してください。

## 主なディレクトリ

| パス | 内容 |
| --- | --- |
| `gesture_lab/` | ブラウザUI、認識、指示解釈、復唱、G1への進行管理、テスト |
| `humanoid_hackathon_env/` | SDK環境とサンプル。主催提供資料とREADMEに差がある場合は主催資料を優先 |
| `integrations/local_speech/` | オフライン音声認識の導入・モデル取得 |
| `integrations/voicevox/` | 生成済み音声の作成コード・クレジット |
| `integrations/g1_sensor_ssh/` | 読み取り専用センサー中継の設定例・依存関係・参考資料 |
| `integrations/motion_rl/` | 独立した物理学習環境・公式G1モデルの取得処理 |
| `motion_training/` | 独自モーションの前処理・学習・評価 |

## 共有・クレジット

ソースはGitHub、音声・動画・発表資料・元モーション・学習成果など大きなファイルはGitHub Releases、連絡とURL案内はDiscordに分けて共有する構成です。主催者配布のPDF・Excel、個人の認証情報、仮想環境、私的な実行ログは公開ソースに含めません。

主な技術はPython、Pixi、MediaPipe、OpenCV、Unitree SDK2 Python、faster-whisper、VOICEVOX、Paramiko、ROS 2、MuJoCo、PyTorch、Stable-Baselines3です。Isaac SimとdimOSは別途検証に使用しました。第三者コード・モデルには各配布元のライセンスが適用されます。含まれるライセンスファイルと取得元記録を維持してください。

音声クレジット：**VOICEVOX:四国めたん / VOICEVOX:ずんだもん**。実装にはMicrosoft Haruka用の生成経路もあります。公開音声パッケージの収録内容はReleaseの説明を参照してください。音声の再配布・新規生成は各提供元の条件を確認してください。
