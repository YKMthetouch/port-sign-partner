# G1 高レベル API と Isaac Sim の接続可否

調査日：2026年11月28日（JST）

## 結論

今回の `arm_gesture.py`・`say_hello.py` を、接続先だけ変更して Isaac Sim の G1 に実行することはできないと判断する。G1 の USD モデルを読み込めても、実機が提供する腕・音声・移動の高レベル RPC サービスが自動で追加されるわけではない。

Unitree 公式 `unitree_sim_isaaclab` の調査対象版にも、今回の `G1ArmActionClient`・`AudioClient`・`LocoClient` と対応する RPC サーバーは、確認した起動経路と通信実装では見つからなかった。公式 sim の DDS と今回のサンプルでは、トピック名・メッセージ型・呼び出し方法が異なる。IP アドレスや DDS Domain の変更だけでは互換にならない。

今回の合図確認デモでは、アプリの応答を模擬環境用と実機用に分ける方式を採用した。後続作業で模擬用の `SimFeedbackAdapter` を実装し、合成入力7シナリオとIsaac Simでの状態表示を確認した。実機用アダプターは未実装。[追加検証結果](README.md)を参照。

## 調査対象と環境

| 対象 | 確認した内容 |
| --- | --- |
| ローカル開発環境 | `../humanoid_hackathon_env` のサンプル、`pixi.lock`、インストール済み SDK ソース |
| SDK 固定版 | `unitree_sdk2_python` コミット `814556d15970dd2ecf1c9984e845ca02ab07e206`（`pixi.lock` に記録） |
| 公式 sim | `unitree_sim_isaaclab` コミット `84a15e52b30953313f728b2157060d32b4f1fcbd`（調査時の main） |
| ローカル Isaac Sim | `C:\isaacsim`、`6.0.1-rc.7+release.42383.32955d8d.gl` |
| PC | NVIDIA GeForce RTX 5060 Laptop GPU、VRAM 約 8 GB、物理メモリ約 32 GB |
| 最初に調べたローカル G1 アセット | `C:\isaacsim\exts\isaacsim.asset.transformer.rules\data\tests\G1\g1.usda`（形状を省略したテスト資産） |

後続の描画確認では、NVIDIA正式カタログの `Isaac/Robots/Unitree/G1/g1.usd` へ切り替え、全身描画と正常終了を確認した。[検証結果](README.md)を参照。この変更は以下の高レベルAPI互換性の結論には影響しない。

ローカル環境値は [environment.json](environment.json) の記録を参照した。公式 sim をこの PC に導入して動作検証したものではない。モデルの読み込み・描画・終了試験は、同じフォルダーの別の検証結果で扱う。

公式 sim の対象版は Isaac Sim **6.2.0**、Isaac Lab **3.0.0**、Python **3.12**、PyTorch **2.11.0** を前提とする。ローカルの Isaac Sim **6.0.1 RC** とは一致しないため、そのまま追加導入して動作するとはいえない。README には Isaac Sim 4.5 / 5.0 / 5.1 向けの別ブランチ案内があるが、今回そのブランチの互換性は調べていない。環境更新や大きな依存関係の導入は行っていない。

出典：[公式 sim README の環境要件（固定コミット）](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/README.md#L153)

## 今回のサンプルが利用する通信

ローカルサンプルは `ChannelFactoryInitialize(0, interface)` で DDS Domain 0 を使う。高レベルクライアントは共通 RPC 層を通し、`rt/api/{サービス名}/request` と `rt/api/{サービス名}/response` でリクエストと応答をやり取りする。

| クライアント | サービス名 | 主な API | DDS トピック |
| --- | --- | --- | --- |
| `G1ArmActionClient` | `arm` | `ExecuteAction`: 7106、`GetActionList`: 7107 | `rt/api/arm/request`・`response` |
| `AudioClient` | `voice` | TTS: 1001、音量設定: 1006 | `rt/api/voice/request`・`response` |
| `LocoClient` | `sport` | 速度設定: 7105 | `rt/api/sport/request`・`response` |

確認箇所：

- [ローカル腕サンプル](../humanoid_hackathon_env/scripts/arm_gesture.py)、[ローカル音声サンプル](../humanoid_hackathon_env/scripts/say_hello.py)
- [SDK の共通トピック名生成](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/core/channel_name.py#L13)、[RPC クライアントの送受信チャネル](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/rpc/client_stub.py#L25)
- [腕 API の定義](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/arm/g1_arm_action_api.py)、[音声 API の定義](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/audio/g1_audio_api.py)、[移動 API の定義](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/loco/g1_loco_api.py)

## 公式 sim が受け取る通信

対象版の `dds_master.py` は `ChannelFactoryInitialize(1)` を呼び、DDS Domain 1 を使う。

| 実装 | 受信・送信 | 内容 |
| --- | --- | --- |
| `G1RobotDDS` | 受信 `rt/lowcmd` / `LowCmd_` | モーターごとの位置・速度・トルク・ゲイン等 |
| `G1RobotDDS` | 送信 `rt/lowstate` / `LowState_` | シミュレーター内の機体状態 |
| `RunCommandDDS` | 受信 `rt/run_command/cmd` / `String_` | Wholebody 用の独自コマンド文字列 |

`dds_create.py` の起動時登録処理には G1 本体、ハンド、Wholebody コマンド、リセット、sim 状態、報酬等がある。そこで登録される G1 関連通信は上記の方式であり、`rt/api/arm/request`・`rt/api/voice/request`・`rt/api/sport/request` を受けるサービスの登録は確認できなかった。

Wholebody の `action_provider_wh_dds.py` は独自コマンドをモデル入力へ変換して RL policy を実行する。腕の関節目標は G1 本体 DDS からの関節位置を使う。このコード中に腕を示す `arm` や `action` という名称があっても、既成ジェスチャーの `G1ArmActionClient.ExecuteAction` を実装しているという意味ではない。

出典（すべて同じ固定コミット）：

- [DDS Domain の初期化](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/dds/dds_master.py#L60)
- [G1 本体の送受信](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/dds/g1_robot_dds.py#L48)
- [Wholebody コマンドの受信](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/dds/commands_dds.py#L43)
- [起動時の DDS オブジェクト登録](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/dds/dds_create.py#L5)
- [Wholebody の入力処理](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/action_provider/action_provider_wh_dds.py#L313)、[腕の関節目標処理](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/action_provider/action_provider_wh_dds.py#L376)
- [キーボード側の独自コマンド送信](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/84a15e52b30953313f728b2157060d32b4f1fcbd/send_commands_keyboard.py#L263)

上記の低レベル通信は互換性を説明するための調査結果であり、借用実機で使用する提案ではない。今回の実機側実装は、配布資料で認められた高レベル API の範囲と機体利用条件に従う。

## 合図確認デモに必要な最小構成

現状の [gesture_lab/app.py](../gesture_lab/app.py) は `CALL → high wave`、`HOLD → reject`、`DONE → clap` を `preview_action` として示す。これは候補提示用の文字列であり、SDK の呼び出しや機体動作の実行ではない。`CALL/HOLD/DONE` 自体も SDK に用意されたアクション名ではなく、デモの合図ラベルである。

次の構成なら、合図の認識と人による確認の処理を共通化できる。

1. アプリ側で「候補を復唱」「確認済み」「取り消し・期限切れ」を扱う。
2. `SimFeedbackAdapter` はローカルの状態表示、文字・色、必要なら説明用アニメーションに変換する。ファイルや同一プロセス内の呼び出しで十分であり、実機 DDS を利用する必要はない。
3. `G1FeedbackAdapter` は当日確認できた音声 API と既成ジェスチャーへ変換する。実機の移動や新しい関節軌道の作成は、この最小構成には含めない。

1・2は後続作業で実装済み。模擬応答は表示用の日本語文とジェスチャー要求を記録するもので、音声再生やG1の登録動作のアニメーションではない。候補復唱失敗ではGateの確認待ちも `feedback_failed` として取り消す。Isaac Simでは同じ状態を説明用ランプの色で表示し、G1の姿勢は変えない。

既成ジェスチャーの静的な名前・ID は固定 SDK で確認できるが、借用機の対応状況や動作時間を確認したことにはならない。特に `reject` 等の保持動作について、既存サンプルは成功コードを受けた後に 2 秒待ち、`release arm` を呼ぶ。これはサンプルの手順であり、全動作の完了検出機能ではない。

実機で利用可能な機能・音量・動作範囲・機体内 PC の条件等は、配布資料と当日の案内に従って確認する。シミュレーターの説明用アニメーションを実機へ転送する構成にはしない。

## 模擬応答と実機完了の区別

| 観測したもの | 言えること | それだけでは言えないこと |
| --- | --- | --- |
| アプリの `confirmed` | 人の確認入力をアプリが受け付けた | G1 に命令を送信した、動作が完了した |
| sim の表示・模擬応答 | アプリの流れや表示を検証した | 実機の高レベル API が同じ挙動をする |
| `ExecuteAction` の戻り値 `0` | RPC 呼び出しが成功コードを返した | 腕が所定位置まで動き終わった |
| TTS の成功コード | API 呼び出しが成功コードを返した | 現場で音声が最後まで聞こえた |

固定 SDK の `ExecuteAction` は RPC の `code` を返す実装であり、クライアント内で動作完了を監視して待機していない。状態やログを設計する際は、「人による確認」「送信」「API 成功」「実際の応答確認」を区別する。模擬環境での成功を、実機の完了として記録しない。

出典：[ExecuteAction の実装](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/arm/g1_arm_action_client.py#L42)、[TtsMaker の実装](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/audio/g1_audio_client.py#L28)

SDK を変更せずに通信部分まで試すには、別途 `arm`・`voice` 等の模擬 RPC サーバーが必要となる。API ID、パラメーター、応答コード、タイムアウト等を再現する作業が加わり、さらに見た目の動作は別途用意する必要がある。今回の簡単な確認では、先にアプリ層のアダプターで検証するのが妥当と判断する。

## 調査範囲と未確認事項

今回調べたのは、ローカルのサンプル・固定 SDK と、上にリンクした公式 sim の README、起動時 DDS 登録、G1 本体・Wholebody の通信およびアクション生成である。「対応する高レベルサーバーが見つからなかった」はこの範囲に対する結果であり、全ブランチ・全履歴・非公開実装の不存在を断定するものではない。

次の事項は未確認：

- 公式 sim の対象版が、この PC の Isaac Sim 6.0.1 RC と VRAM 8 GB で動作するか。
- 借用 G1 のファームウェアと高レベルサービスが固定 SDK の全アクションに対応するか。
- 実機の動作時間、保持・解除、音声の聞こえ方、完了を外部から確認する方法。
- 説明用の模擬アニメーションと、実機の既成ジェスチャーの一致。

この調査では、ロボット接続、DDS 初期化、実機への命令送信、依存関係の追加、ドライバー更新は行っていない。

## 後続の実SDKオフライン確認

[sdk_offline_contract_check.py](sdk_offline_contract_check.py) は、インストール済みSDKの上位メソッドとRPC要求生成を実行し、送受信部分だけをメモリ内stubに置き換える。constructor/Init・DDSエンティティ生成・Pythonソケットを禁止した状態で26項目が成功した。[結果JSON](runs/sdk_contract/result.json)にソースのSHA-256と要求・結果を記録している。

腕/TTSの模擬タイムアウト3104、送信失敗3102、ジェスチャーIDと引数を確認した。一方、`Move`/`StopMove`は内部のタイムアウト結果も捨ててNone、`PlayStop`は内部エラーでも0を返す。TTS indexの0から増えない挙動も再現した。これらは実機の成功や完了を確認するものではない。登録API情報は試験側で設定しており、実機とのバージョン適合や通信・音声再生は未確認のままである。

後続の[sdk_serialization_check.py](sdk_serialization_check.py)では、実SDKのIDL `Request_` / `Response_`をメモリ内でバイナリ化・復元し、17項目を追加確認した。日本語TTS文字列、腕アクション、整数境界値、バイナリ、サーバーエラー、切断ヘッダーの拒否を含む。既存26項目と合わせて43/43成功、DDS/ソケットへの呼び出し試行は0、新規スレッドも0だった。[集約結果](runs/offline_suite/sdk/summary.json)。これはCDRコーデックの検証であり、実DDS通信や日本語の読み上げ成功を意味しない。

配布03の再確認では、内蔵TTSは英語（話者1）・中国語（話者0）のみで、日本語非対応と明記されていた。日本語には16kHzモノラルWAVの再生経路を用いる。[後続の接続部](../gesture_lab/INTEGRATION.md)でこの経路を模擬SDK検証し、[ローカル操作画面](../gesture_lab/DESK_GUIDE.md)へ組み込んだ。実機再生は未確認のままである。
