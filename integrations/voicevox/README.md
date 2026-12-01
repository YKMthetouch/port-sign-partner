# デモの声と話す速さ

人格（標準・やわらか・関西弁）と、話者・速さを別々に選べる。画面の設定変更または作業計画の承認で新しいセッションへ反映する。進行中の音声・動作には割り込まない。

| voice | 画面表示 | 音声生成 |
| --- | --- | --- |
| `haruka` | はるか（Windows） | Microsoft Haruka Desktop |
| `metan` | 四国めたん | VOICEVOX CORE、ノーマル、style 2 |
| `zundamon` | ずんだもん | VOICEVOX CORE、ノーマル、style 3 |

速さは `normal` / `slow` / `fast`。3人格 × 3話者 × 3速度 × 2姿勢 × 復唱/作業開始の **108 WAV** を生成済み。旧版互換の6本は別途残している。
音声は16kHz・モノラル・16bit PCMで、各10秒以下。実行時は生成済みWAVを使い、VOICEVOX本体を起動しない。固定文だけの音声であり、任意の発話を合成するUIではない。関西弁は文面の変更で、方言専用モデルではない。

画面の「PCで復唱を再生」を有効にするとPC側の音声を試せる。実機モードは同じWAVをG1の高レベルPCM再生APIに送る。今回の追加生成・検証では実機への送信、スピーカーからの再生は行っていない。

## 再生成

VOICEVOX用のPython 3.12環境は `.runtime/venv/` に分離した。公式CORE 0.17.1、公式モデル `0.vvm`、公式ONNX Runtime、Open JTalk辞書だけを取得した。CPU 4スレッドで処理し、GPU環境は追加していない。

```powershell
# 作業フォルダから。出力WAVとmanifestを更新する。再生や実機送信はしない。
& .\integrations\voicevox\.runtime\venv\Scripts\python.exe .\integrations\voicevox\prepare_voices.py
# Windows Harukaの36本を再生成する場合
powershell -NoProfile -ExecutionPolicy Bypass -File .\gesture_lab\prepare_audio.ps1
```

HarukaのSAPI Rateは0/1/3、VOICEVOXのspeed_scaleは0.99/1.1/1.265（slow/normal/fast）。相対的な速度選択であり、話者間の長さや抑揚の一致は保証しない。VOICEVOXの24kHz出力を16kHzへ変換している。再生成スクリプトはPython 3.12を前提とする。

[生成記録](generation.json)に72本のVOICEVOX音声の長さ・SHA-256・実行条件を保存した。全108本のメタデータは[音声manifest](../../gesture_lab/assets/audio/manifest.json)。音質や会場での聞き取りは実聴で確認する。

## クレジット

**VOICEVOX:四国めたん / VOICEVOX:ずんだもん**

UIの声の選択欄にも表示している。音声を映像・発表資料などへ転用するときも、その成果物にクレジットを付ける。
[VOICEVOX利用規約](https://voicevox.hiroshiba.jp/term/)・[音声ライブラリ利用規約](https://zunko.jp/con_ongen_kiyaku.html)。取得したモデル・辞書・ランタイムの利用規約と第三者ライセンスは `.runtime/core/` 内に保存している。
