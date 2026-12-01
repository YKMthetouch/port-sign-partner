# ローカル日本語音声入力

アプリの既定エンジンは faster-whisper small、CPU int8、4スレッドです。モデルはこのフォルダ、依存関係は専用 `.venv` に置き、既存のカメラ・Unitree SDK 環境を変更しません。

モデルの配布元は [SYSTRANの変換済みWhisper small](https://huggingface.co/Systran/faster-whisper-small)、実装は [faster-whisper](https://github.com/SYSTRAN/faster-whisper) です。モデルのrevision・SHA256・容量・実際のライブラリ版は `preparation.json`、全依存関係は `requirements.lock.txt` に記録しています。

リポジトリのルートで次を実行すると、Python 3.11を使って再準備できます。ダウンロードはこの準備時だけです。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\integrations\local_speech\setup_local_speech.ps1
```

合成音声による確認は次のコマンドです。マイクやスピーカー、G1、DDSは開きません。

```powershell
& .\gesture_lab\.pixi\envs\default\python.exe .\gesture_lab\speech_selftest.py
```

結果は `gesture_lab/runs/multimodal_prep/speech_selftest_v2/result.json` に保存します。実行時はローカルモデルのみに制限し、ネットワークAPIを遮断します。入力は16kHz・16bit・モノラルPCM、0.1〜10秒です。認識用の一時WAVは処理終了時に削除します。

推奨する言い方は「左へ移動してください」「右へ移動してください」「巻き上げてください」「巻き下げてください」「停止してください」「緊急停止してください」「作業完了です」です。7種類は合成音声で確認済みです。「停止」のような短語だけでは聞き違いが残ります。短語7件も別枠で検証し、失敗を結果から除外せず記録します。

認識結果は原文のまま厳密な指示パーサーへ渡します。誤認識をコマンドへ置き換える補正、コマンドを強制するプロンプト、低信頼度の閾値引下げは行っていません。否定・複合指示・質問・条件付き指示・無関係な発話・無音・ノイズを拒否する試験を含みます。返すconfidenceはモデルのトークン得点から計算した値で、正答確率として校正された値ではありません。

この試験はHarukaによる合成音声を用いたものです。人の声、会場の騒音、マイクの距離を含む精度は未確認です。Windows SAPIは比較用の明示選択として残していますが、モデル障害時に自動で切り替えません。停止指示もアプリの送信停止であり、機体の非常停止回路を操作する機能ではありません。
