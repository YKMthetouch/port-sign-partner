# 出典とライセンス

このリポジトリはハッカソン成果の引き継ぎ用です。独自部分には[チーム内・非商用利用条件](LICENSE.md)を適用します。第三者のソフト・モデル・素材には各配布元の条件が適用され、このリポジトリの条件で置き換えるものではありません。

| 利用物 | 出典・付属情報 |
| --- | --- |
| 開発環境の原型 | [humanoid_hackathon_env](https://github.com/GAI-313/humanoid_hackathon_env)。公開コピーには環境定義と確認用スクリプトを収録 |
| Unitree SDK2 Python | [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python)。SDK環境のpixi.lockで取得元を固定 |
| G1物理モデル | [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)。各モデルのLICENSEとsources.jsonを保存。portable版は参照パスの変更を記録 |
| MediaPipeモデル | gesture_lab/models/内のmanifestに固定revision、SHA256、Apache-2.0の出典を記載。配布元から取得 |
| dimOS参照コード | integrations/dimos/vendor/LICENSE.dimos と sources.json。最終デモでdimOS/LLM本体を起動するものではない |
| ROS 2・Livox参照資料 | integrations/g1_sensor_ssh/reference/ のLICENSEとsources.json |
| 音声認識 | [faster-whisper](https://github.com/SYSTRAN/faster-whisper)。固定したsmallモデルをセットアップ時に取得 |
| 生成音声 | **VOICEVOX:四国めたん / VOICEVOX:ずんだもん**。利用時もクレジットを保持。[VOICEVOX利用規約](https://voicevox.hiroshiba.jp/term/)と各音声ライブラリの条件に従う |
| Windows音声 | Microsoft Haruka Desktopで生成した固定文のWAV。生成処理はprepare_audio.ps1/prepare_command_audio.ps1。Microsoftの音声エンジン本体は再配布しない |

動作収録の機材はSlimeVRと申告されていますが、提供されたRobotMotion.pklを生成したツール・関節順序の独立した確認は未完了です。解析・変換時の前提と適用範囲は学習用データの記録を参照してください。主催者配布PDF・Excel・元テンプレート、接続秘密情報、撮影した個人映像は公開セットに含めていません。
