# dimOSと港湾合図支援アプリの接続

2026年11月28日更新。業務指示を「港湾合図支援」の作業計画として提案し、人の画面で承認してから既存のハンドサイン処理へつなぐ。
人格（標準・やわらか・関西弁）、声、話す速さは別々の設定として保持する。準備済みの声だけを使う。

**現在の言語入力は、この会話のCodexが受け付ける。Ubuntu内にdimOS本体を導入し、実Agentとツール接続を固定応答で検証済み。独立LLMの認証・推論と、アプリ内の音声認識は未実装。**
Web画面の指示文欄は会話へ貼るためのコピー機能で、そこからAIへ自動送信しない。手動設定のプレビューも使えるが、AIが言語を解釈した結果とは区別して表示する。

## 業務指示から実行まで

例：「関西弁で港湾の合図支援を始めて。右腕と両腕の合図を受け付けて」

1. Codexが現在の状態を読み、実装済みの機能へ対応付ける。
2. `propose_port_task`で、対象姿勢・人格・声・速さを含む固定形式の計画を提案する。
3. 人がWeb画面で計画を確認する。期限内の現在の計画だけを承認できる。
4. 承認後に設定を反映し、新しいセッションを作る。カメラとG1はこの時点では動かない。
5. 人がカメラを開始し、従来どおりハンドサインの復唱・内容確認・腕応答・復帰・結果確認を行う。

対象は右腕上げ（CALL）と両腕上げ（DONE）の姿勢デモ。クレーン操作、危険予測、荷物運搬、任意の学習済みモーションの実機再生は未対応。LLMの指示文によってこの範囲は広がらない。
[画面の操作ガイド](../../gesture_lab/DESK_GUIDE.md)。

## 公開する4機能

| ツール | 役割 |
| --- | --- |
| `get_handsign_state` | 合図・作業計画・人格・利用できる声・確認待ち状態を読む |
| `get_handsign_events` | 保持されているイベントを読む |
| `cancel_pending_handsign` | 正しいIDの未送信候補だけを取り消す |
| `propose_port_task` | 人の承認待ちとなる作業計画を提案する |

作業承認、個々の合図の確認、動作結果の目視確認は人のUI専用。AIに偽の観測入力・カメラ開始・腕動作・歩行・モード変更・セッション再開を公開しない。AIの読取は人の画面接続を維持するheartbeatにならない。
計画にはsession ID、plan ID、120秒の期限があり、古い承認・期限切れ・二重処理を拒否する。sourceの`agent`は接続部経由を表し、特定のLLMが呼んだことの認証にはならない。

対応付ける設定は次のとおり。

- persona：`standard` / `gentle` / `kansai`
- voice：`haruka` / `metan` / `zundamon`。状態の`voice_options[].available`がtrueのものだけ使用。
- speech_rate：`normal` / `slow` / `fast`
- signals：`CALL` / `DONE`の空でない部分集合
- task：`handsign_support`のみ

## Windows側の起動

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\dimos_desk.py
```

通常は実機へ送信しないmockモード。接続情報は`gesture_lab/.local/dimos_connection.json`に保存する。
`mcp_server_url`にはランダムな接続トークンを含むため、チャット・Git・ログへ貼らない。接続部はHTTPループバックだけを受け付け、ツール名も上の4個との完全一致で確認する。URLの制御文字・空白を解析前に拒否し、クライアントは環境プロキシを継承せず、リダイレクト先へも送信しない。
旧3ツールのサーバーや接続ファイルは拒否されるため、画面プロセスは最新版へ再起動する。

この会話のCodexからは`plan_client.py`を使う。会話側が指示を固定形式に整理し、クライアントが最新session IDと4ツールの契約を確認して提案する。クライアント自体は自然言語モデルを内蔵しない。省略された人格・声・速度・対象姿勢は現在の設定を保持する。

```powershell
# 状態を読むだけ
python .\integrations\dimos\plan_client.py
# 例の計画を人の承認待ちとして提案する。動作は開始しない。
python .\integrations\dimos\plan_client.py --plan-file .\integrations\dimos\examples\port_handsign_kansai.json
```

提案クライアントに、人の承認・合図入力・動作・カメラ開始の機能はない。JSONの`instruction`は元の指示を記録する文字列で、任意コードや追加動作としては扱わない。

公式固定版のクライアントで、状態を読む接続試験を実行できる。

```powershell
python .\integrations\dimos\verify_client.py `
  --connection .\gesture_lab\.local\dimos_connection.json `
  --output .\gesture_lab\runs\task_planning\reference_client.json
```

これは`vendor/mcp_adapter.py`に保存した公式原本と実際の`requests`で、初期化・ツール一覧・状態・イベント取得を行う。作業提案や取消は呼ばない。定数とロガーを代替し、HTTPの送信だけはプロキシ・リダイレクトを禁止するSessionへ接続している。原本ファイルとJSON-RPC処理は変更していない。dimOS本体・CLI・LLMを動かす試験ではない。

## 独立したdimOS環境の準備（導入済み）

固定コミットは`952431b5f0021a9e26906f5b385a9ddba1779504`。公式sourceは`.runtime/source/`に取得済み、Git LFSの大きなデータは未取得。Windowsの機能適用を完了し、WSL 3.0.5.0・kernel 6.18.58.1-1上のUbuntu 24.04（distro名`Ubuntu-24.04-G1`）が起動している。

2026年11月28日15:14時点で、ユーザー`g1dev`のホーム配下へdimOS本体・接続パッケージを導入済み。Python 3.12.3、uv 0.13.10を使用し、`pip check`、`dimos --help`、公式Agentとローカルblueprintのimportが成功した。これはAgentの会話実行ではなく、独立LLMの認証・実行はまだ行っていない。[導入結果](../../notes/wsl_setup/dimos_runtime_preparation.json)、[全209パッケージの版](../../notes/wsl_setup/dimos_installed_packages.json)。

`bootstrap_linux.sh`を用意した。開発PCのUbuntu 22.04以降、または準備後のWSL Ubuntuで使う。借用G1内蔵PCへは導入しない。

```bash
# 実行内容を見るだけ。インストールやファイル作成はしない。
bash /path/to/Humanoid_hackason/integrations/dimos/bootstrap_linux.sh --dry-run

# 新しいLinux環境で再現するとき。
bash /path/to/Humanoid_hackason/integrations/dimos/bootstrap_linux.sh
```

既定の導入先はLinuxホーム配下の`.local/share/g1-handsign-dimos/<固定commit>/source`。別の場所は`--runtime-dir`または`G1_DIMOS_RUNTIME_DIR`で指定する。既存のWindows認識環境・Unitree SDK環境へは追加しない。

準備スクリプトは、取得済みの固定sourceからGit LFS取得なしで独立checkoutを作り、原本の`uv.lock`を変更せず次を実行する。

```bash
uv sync --locked --python 3.12 --no-default-groups --extra agents --extra cpu
```

`--no-default-groups`が重要。このsourceの既定tests群は、PyTorch/CUDA・学習・シミュレータ・認識などへ依存が広がる。公式dev installerはtests/lint群を強制するため、今回のAgent用環境では直接`uv sync`を使う。`cpu` extra自体はONNX Runtimeの追加であり、PyTorchをCPU版へ切り替える意味ではない。

実Linuxで固定lockの最小構成204パッケージと接続パッケージを導入した。Open3D 0.19.0の実wheelが要求する`ipywidgets>=8.0.4`が公式lockから欠けていたため、[requirements-linux-compat.txt](requirements-linux-compat.txt)で不足分4パッケージを別途固定した。既存依存を制約にして解決し、公式source・`pyproject.toml`・`uv.lock`の無変更をSHA-256とGitで確認している。補足はcomm 0.2.3、ipywidgets 8.1.9、jupyterlab-widgets 3.0.17、widgetsnbextension 4.0.16。Jupyter server、torch、CUDA関連パッケージは追加していない。

coreにはOpen3D（Linux wheel最大約448MB）、Rerun（約139MB）などが残る。今回のruntimeとuvキャッシュの`du`合計は約3.7GB。PC側にはUbuntu本体の領域も別途必要になる。

初期Ubuntuでgitやcurlが未導入でも進められるよう、先に必要なシステムパッケージだけをaptで追加する。主にGit/curl、C++ビルド用g++/pkg-config、OpenGL・TurboJPEG・PortAudioなどの共有ライブラリ。Ubuntu標準Python 3.12を使う場合は、C++拡張に必要な`python3.12-dev`も入れる。root以外でaptまで実行する場合は、そのLinuxセッションでsudo認証が済んでいる必要がある。今回の`g1dev`にはsudo権限を付与せず、aptだけ開発PCのWSL内rootで実行した。uvがなければ公式installerから専用runtime配下へ導入し、シェルのPATH設定は変更しない。

Git LFS・リプレイ・モデルデータ・sysctl・ネットワーク設定・公式開発用tests/lint群は導入しない。最後に接続パッケージを登録し、依存関係、CLIヘルプ、Agentクラスのimportを確認する。Agent・カメラ・マイク・G1は起動しない。

初回ビルドで判明したPythonヘッダ不足とOpen3D依存不足は上記の補足で解消した。CLI・import・依存整合性に加え、下記の実Agentを使う検証も行った。LLMやG1へは送信していない。

## 導入したdimOS本体での確認

`native_smoke.py`を、導入済みLinux Pythonで実行した。[検証結果](../../notes/wsl_setup/native_smoke.json)・[終了確認](../../notes/wsl_setup/native_smoke_process.json)。

実際の`Agent`、`ZenohRPC`、4つの`StructuredTool`、LangGraphを構築し、Windows mockアプリの状態・イベント取得を往復した。モデル部分だけは公式`MockModel`の固定応答であり、LLMの推論能力や指示理解を検証したものではない。内部通信はloopback限定で、外部接続・DDS・実機・カメラ・音声は起動していない。終了後のプロセス消滅も確認した。

続けて`worker_smoke.py`で、実際の`ModuleCoordinator`から1つのworkerを起動し、`DeskObserverAgent.start()`、4ツールの登録、固定入力のRPC送信と応答stream受信、停止まで確認した。[workerの検証結果](../../notes/wsl_setup/worker_smoke.json)。こちらも公式`MockModel`のみを使い、モデルからツールを呼ぶ試験ではない。loopback専用の一時Zenoh routerを使い、探索・gossipを無効にした。終了後はworker・forkserver等を含む専用process groupの残存が0であることを確認した。

以上で、ツールの読取経路とworkerの起動・終了を別々に確認できた。実LLMの指示理解、CLI daemon、長時間の常駐運転は未確認。この会話からの計画提案は、前述の`plan_client.py`で利用できる。

## 独立Agentの起動（任意・未実行）

通常のCodex会話経路とは別。独立Agentを使う場合は、そのLinux環境でOpenAI APIの認証を別途設定する。現在の会話ログインやCodexの認証情報を取り出して転用する構成ではない。

```bash
export G1_DESK_MCP_CONFIG=/path/to/Humanoid_hackason/gesture_lab/.local/dimos_connection.json
# OPENAI_API_KEYは安全な方法で、このプロセスの環境へ設定する。
bash /path/to/Humanoid_hackason/integrations/dimos/launch_agent_linux.sh
```

このlauncherは固定commit・API認証・ループバック接続を確認してから、`g1-handsign-observer.planner`だけを起動する。ロボット用blueprintは含まない。旧名`g1-handsign-observer.observer`も互換用に残しているが、公開機能は4個へ更新した。
別ターミナルの同じdimOS環境で`dimos humancli`を使えば、文字の入出力を試せる。モデル設定を確認する場合は`dimos run g1-handsign-observer.planner --help`を使う。

このPCではmirrored networkingを設定し、WSLからWindowsの`127.0.0.1`への接続に成功した。[接続記録](../../notes/wsl_setup/loopback_check.json)。起動時にも到達性を確認する。Windows 11 22H2以降のmirrored networkingなら、Windows側の`127.0.0.1`へWSLから接続できる。NATの既定構成ではWindowsホストの別IPが必要なので、今回のループバック限定サーバーにはそのまま接続できない。[Microsoft公式ネットワーク解説](https://learn.microsoft.com/en-us/windows/wsl/networking#mirrored-mode-networking)

mirroredを使う場合は既存の`%UserProfile%/.wslconfig`を保ったうえで`[wsl2]`の`networkingMode=mirrored`を設定し、WSL再起動後に`verify_client.py`で確認する。接続先はIPv4の`127.0.0.1`を使う。`hostAddressLoopback=true`や広範なファイアウォール許可、`0.0.0.0`での公開、portproxyは不要。設定変更はこのbootstrapでは行わない。届かない場合は起動前の確認で止める。[Microsoft公式設定リファレンス](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)

## 検証範囲

接続設定・公式原本クライアント・提案クライアント・blueprintのローカル境界を確認する20テストが成功。ローカルHTTPサーバーで301・302・303・307・308の転送を追わず、環境プロキシも使わないことを確認した。blueprint境界テストでは小さな基底クラスの代替を使い、4ツール限定・秘密URLの非漏洩・遅延読み込みを確認した。dimOSネイティブ環境やLLMの動作を代替テストで確認したとは扱わない。

```powershell
python -m unittest discover -s integrations/dimos/tests -v
```

この固定版のAgent/McpAdapterはJSON-RPCをHTTP POSTし、JSON応答を読む。汎用の完全なStreamable HTTP/SSEサーバーとの互換性を保証するものではない。
`vendor/sources.json`に公式原本URLとSHA-256、`vendor/LICENSE.dimos`にライセンスを保存している。

## 参照した固定版公式実装

- [AgentとMCP通信](https://github.com/dimensionalOS/dimos/blob/952431b5f0021a9e26906f5b385a9ddba1779504/dimos/agents/agent.py)
- [McpAdapter](https://github.com/dimensionalOS/dimos/blob/952431b5f0021a9e26906f5b385a9ddba1779504/dimos/agents/mcp/mcp_adapter.py)
- [公式installer](https://github.com/dimensionalOS/dimos/blob/952431b5f0021a9e26906f5b385a9ddba1779504/scripts/install.sh)
- [追加依存の定義](https://github.com/dimensionalOS/dimos/blob/952431b5f0021a9e26906f5b385a9ddba1779504/pyproject.toml)
- [外部blueprint登録](https://github.com/dimensionalOS/dimos/blob/952431b5f0021a9e26906f5b385a9ddba1779504/docs/usage/blueprints.md#publishing-external-blueprints)
