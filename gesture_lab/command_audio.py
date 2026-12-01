"""Fixed crane-direction announcements, independent from physical execution."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import wave

from command_runtime import command_echo
from intent_commands import INTENTS, STOP_INTENTS
from signal_catalog import PERSONAS, VOICES, SPEECH_RATES

WARNINGS = {
    'NOTICE_PERSON': {'standard': 'カメラに人が映っています。周囲を確認してください。',
                      'gentle': 'カメラに人が映っているよ。周りを確認してね。',
                      'kansai': 'カメラに人が映っとるで。周りを確認してな。'},
    'NOTICE_OBSTACLE': {'standard': '近くに物体を検知しました。周囲を確認してください。',
                        'gentle': '近くに物体があるよ。周りを確認してね。',
                        'kansai': '近くに物があるで。周りを確認してな。'},
}

def announcement_text(intent, persona):
    if intent in WARNINGS:
        return WARNINGS[intent][persona]
    return command_echo(intent, 'app_stop_requested' if intent in STOP_INTENTS else 'blocked_motion_unavailable', persona=persona)

def command_clip(intent, persona='standard', voice='haruka', rate='normal'):
    if intent not in INTENTS | WARNINGS.keys() or persona not in PERSONAS or voice not in VOICES or rate not in SPEECH_RATES:
        raise ValueError('Unsupported announcement')
    return f'crane_{persona}_{intent.lower()}_{voice}_{rate}'

def command_audio_catalog():
    return {command_clip(intent, persona, voice, rate):
            {'file': command_clip(intent, persona, voice, rate)+'.wav',
             'text': announcement_text(intent, persona), 'intent': intent,
             'persona': persona, 'voice': voice, 'speech_rate': rate,
             'speed_scale': SPEECH_RATES[rate]['scale'], 'credit': VOICES[voice]['credit']}
            for intent in sorted(INTENTS | WARNINGS.keys()) for persona in PERSONAS for voice in VOICES for rate in SPEECH_RATES}

COMMAND_AUDIO_CLIPS = frozenset(command_audio_catalog())

def finalize_command_audio(audio_dir):
    audio_dir = Path(audio_dir)
    path = audio_dir/'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {'clips': {}}
    for name, definition in command_audio_catalog().items():
        clip = audio_dir/definition['file']
        with wave.open(str(clip), 'rb') as sound:
            if sound.getparams()[:3] != (1,2,16000) or sound.getcomptype() != 'NONE':
                raise ValueError('Invalid PCM format: '+name)
            duration=sound.getnframes()/16000
            if not 0 < duration <= 10:
                raise ValueError('Invalid announcement duration: '+name)
        manifest['clips'][name]={**definition,'sha256':hashlib.sha256(clip.read_bytes()).hexdigest(),'duration_seconds':duration}
    manifest['command_announcements_version']=1
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return manifest

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path)
    parser.add_argument('--finalize',type=Path)
    args=parser.parse_args()
    if args.catalog:
        args.catalog.parent.mkdir(parents=True,exist_ok=True)
        args.catalog.write_text(json.dumps(command_audio_catalog(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.finalize:
        finalize_command_audio(args.finalize)
        print(json.dumps({'command_clips':len(COMMAND_AUDIO_CLIPS),'passed':True}))
