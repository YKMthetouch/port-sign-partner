"""Bounded offline Japanese speech recognition; no microphone or network access."""
from __future__ import annotations

import base64
import binascii
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import wave
from intent_commands import COMMAND_PHRASES
from locomotion_intents import LOCOMOTION_EXAMPLES

ROOT = Path(__file__).resolve().parent
ASR_ROOT = ROOT.parent / 'integrations/local_speech'
ASR_PYTHON = ASR_ROOT / '.venv/Scripts/python.exe'
ASR_MODEL = ASR_ROOT / 'models/faster-whisper-small'
SAMPLE_RATE = 16000
MAX_SECONDS = 10
MAX_PCM_BYTES = SAMPLE_RATE * 2 * MAX_SECONDS
MAX_TRANSCRIBE_BODY = 440000
MIN_CONFIDENCE = .35
RECOMMENDED_PHRASES = {
    'MOVE_LEFT': '左へ移動してください', 'MOVE_RIGHT': '右へ移動してください',
    'HOIST_UP': '巻き上げてください', 'HOIST_DOWN': '巻き下げてください',
    'STOP': '停止してください', 'EMERGENCY_STOP': '緊急停止してください', 'WORK_COMPLETE': '作業完了です',
}
IDENTIFIER = re.compile(r'[A-Za-z0-9_.:-]{1,128}\Z')
WINDOWS_LOCOMOTION_PHRASES = tuple(dict.fromkeys((
    *LOCOMOTION_EXAMPLES,
    *(f'{target}、{direction}へ{distance}センチ移動'
      for target in ('G1', 'ジーワン', 'ロボット')
      for direction in ('前', '後ろ', '左', '右') for distance in (5, 10, 20, 30)),
    *(f'{target}、{direction}へ{angle}度旋回'
      for target in ('G1', 'ジーワン', 'ロボット')
      for direction in ('左', '右') for angle in (5, 15, 30)),
    *(f'{target}、停止' for target in ('G1', 'ジーワン', 'ロボット')),
)))


def validate_audio_request(value):
    if not isinstance(value, dict) or set(value) != {'session_id', 'utterance_id', 'sample_rate', 'pcm_base64'}:
        raise ValueError('音声データの形式が正しくありません。')
    for key in ('session_id', 'utterance_id'):
        if not isinstance(value[key], str) or not IDENTIFIER.fullmatch(value[key]):
            raise ValueError('音声の識別番号が正しくありません。')
    if type(value['sample_rate']) is not int or value['sample_rate'] != SAMPLE_RATE:
        raise ValueError('16kHzの音声だけを受け付けます。')
    encoded = value['pcm_base64']
    if not isinstance(encoded, str) or not encoded or len(encoded) > ((MAX_PCM_BYTES + 2) // 3) * 4:
        raise ValueError('音声は10秒以内にしてください。')
    try:
        pcm = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError('音声の符号化が正しくありません。') from None
    if len(pcm) % 2 or not 3200 <= len(pcm) <= MAX_PCM_BYTES:
        raise ValueError('0.1〜10秒の16bitモノラル音声が必要です。')
    return pcm


class LocalSpeechInput:
    def __init__(self, runner=subprocess.run, *, engine='auto', python_path=None, model_dir=None):
        if engine not in ('auto', 'faster_whisper_small', 'windows_speech'):
            raise ValueError('Unsupported local speech engine')
        self.runner = runner
        self.engine = 'faster_whisper_small' if engine == 'auto' else engine
        self.python_path = Path(python_path or ASR_PYTHON)
        self.model_dir = Path(model_dir or ASR_MODEL)
        self._status = None
        self._lock = threading.Lock()

    def _run(self, args, timeout):
        command = (['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                    '-File', str(ROOT / 'recognize_speech.ps1'), *args] if self.engine == 'windows_speech' else
                   [str(self.python_path), '-u', str(ROOT / 'speech_worker.py'), '--model-dir', str(self.model_dir), *args])
        try:
            result = self.runner(command,
                                 capture_output=True, text=True, encoding='utf-8-sig',
                                 timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            raise RuntimeError('音声認識が時間内に完了しませんでした。文字入力を使用してください。') from None
        if result.returncode != 0:
            raise RuntimeError('ローカルの日本語音声認識を実行できませんでした。')
        try:
            value = json.loads(result.stdout)
            if not isinstance(value, dict):
                raise ValueError()
            return value
        except (ValueError, TypeError):
            raise RuntimeError('音声認識の応答を読み取れませんでした。') from None

    def status(self):
        if self._status is None:
            try:
                if self.engine == 'windows_speech' and sys.platform != 'win32':
                    raise RuntimeError('この音声認識はWindowsの日本語エンジンを使用します。')
                if self.engine == 'faster_whisper_small' and (not self.python_path.is_file() or not all(
                        (self.model_dir / name).is_file() for name in ('model.bin', 'config.json', 'tokenizer.json'))):
                    raise RuntimeError('ローカル音声認識モデルが未準備です。文字入力を使用してください。')
                status = self._run(['-Probe'] if self.engine == 'windows_speech' else ['--probe'], 12)
                available = (status.get('available') is True and status.get('engine') == self.engine
                             and status.get('local_only') is True)
                self._status = {'available': available, 'engine': self.engine,
                                'language': 'ja-JP', 'max_seconds': MAX_SECONDS,
                                'local_only': True, 'device': 'cpu', 'model': 'small' if self.engine != 'windows_speech' else None,
                                'recommended_phrases': dict(RECOMMENDED_PHRASES),
                                'confidence_is_calibrated_probability': False,
                                'reason': '' if available else 'ローカルの日本語音声認識を利用できません。'}
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                self._status = {'available': False, 'engine': self.engine, 'language': 'ja-JP',
                                'max_seconds': MAX_SECONDS, 'local_only': True, 'reason': str(error)}
        return dict(self._status)

    def transcribe(self, pcm):
        if not isinstance(pcm, bytes) or len(pcm) % 2 or not 3200 <= len(pcm) <= MAX_PCM_BYTES:
            raise ValueError('0.1〜10秒の16bitモノラル音声が必要です。')
        if not self.status()['available']:
            raise RuntimeError(self.status()['reason'])
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('前の音声を読み取り中です。少し待ってください。')
        try:
            # A private temporary WAV is removed before the result is returned.
            # No microphone capture, retained recording, upload or robot RPC.
            with tempfile.TemporaryDirectory(prefix='g1-voice-') as directory:
                path = Path(directory) / 'utterance.wav'
                grammar_path = Path(directory) / 'phrases.json'
                if self.engine == 'windows_speech':
                    phrases = set(COMMAND_PHRASES) | set(WINDOWS_LOCOMOTION_PHRASES)
                    for phrase in tuple(phrases):
                        if phrase.isascii():
                            continue
                        for suffix in ('してください', 'をお願いします', 'しないで', 'しないでください', 'ないでください', 'ではない', 'は禁止'):
                            phrases.add(phrase + suffix)
                    # Preserve explicit questions in the closed grammar so they
                    # can be rejected by the parser, rather than forcing a move.
                    phrases.update(phrase + 'できますか' for phrase in WINDOWS_LOCOMOTION_PHRASES)
                    # Comparison-only SAPI engine, never a fallback on model error.
                    grammar_path.write_text(json.dumps(sorted(phrases), ensure_ascii=False), encoding='utf-8')
                with wave.open(str(path), 'wb') as sound:
                    sound.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
                    sound.writeframes(pcm)
                value = self._run(['-InputPath', str(path), '-GrammarPath', str(grammar_path)]
                                  if self.engine == 'windows_speech' else ['--input', str(path)], 25)
            text = value.get('text')
            confidence = value.get('confidence')
            if not isinstance(text, str) or len(text) > 500:
                raise RuntimeError('音声認識の文字数が上限を超えています。')
            if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise RuntimeError('音声認識の信頼度が正しくありません。')
            if not text.strip() or confidence < MIN_CONFIDENCE:
                raise ValueError('聞き取れませんでした。画面の例のように文章で話すか、文字入力を使ってください。')
            if value.get('local_only') is not True or value.get('engine') != self.engine:
                raise RuntimeError('音声認識エンジンの識別情報が一致しません。')
            return {'text': text.strip(), 'confidence': confidence, 'engine': self.engine,
                    'language': 'ja-JP', 'local_only': True,
                    'confidence_kind': value.get('confidence_kind', 'sapi_engine_score'),
                    'confidence_is_calibrated_probability': False}
        finally:
            self._lock.release()
