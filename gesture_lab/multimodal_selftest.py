"""Offline HTTP/ASR/sensor/SDK-mock integration. Never captures or plays audio."""
from __future__ import annotations
import base64
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time
import wave

from announcement_player import AnnouncementPlayer
from command_audio import command_audio_catalog, command_clip
from desk import DeskServer
from desk_runtime import DeskRuntime, SDK_PYTHON
from speech_input import RECOMMENDED_PHRASES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/multimodal_prep/integration'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'passed': False, 'mode': 'mock', 'robot_commands_sent': False,
              'microphone_used': False, 'audio_played': False, 'checks': []}
    runtime = server = player = None
    thread = heartbeat = None
    quit_heartbeat = threading.Event()
    started = time.monotonic()
    try:
        runtime = DeskRuntime(mode='mock', confirmation_mode='handsign', run_dir=OUT/'desk')
        server = DeskServer(runtime, 0)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05})
        thread.start()

        def request(path, payload=None, *, authenticated=True, decode=True):
            conn = HTTPConnection('127.0.0.1', server.server_port, timeout=30)
            try:
                headers = {'Content-Type': 'application/json'}
                if authenticated:
                    headers['X-Desk-Token'] = server.token
                body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
                conn.request('GET' if payload is None else 'POST', path, body, headers)
                response = conn.getresponse()
                raw = response.read()
                return response.status, json.loads(raw) if decode and raw else raw
            finally:
                conn.close()

        def keep_viewer():
            while not quit_heartbeat.wait(.3):
                request('/api/state')

        heartbeat = threading.Thread(target=keep_viewer)
        heartbeat.start()
        code, state = request('/api/state')
        assert code == 200 and state['desk']['mode'] == 'mock'
        session = state['session_id']

        def action(name, **value):
            code, result = request('/api/action', {'action': name, 'session_id': session, **value})
            assert code == 200, result
            return result

        assert request('/api/transcribe', {}, authenticated=False)[0] == 403
        assert request('/api/transcribe', {'bad': True})[0] == 409
        report['checks'].append('transcription HTTP authentication and malformed input rejection')

        with wave.open(str(ROOT/'runs/multimodal_prep/speech_selftest_v2/move_left.wav'), 'rb') as sound:
            assert sound.getparams()[:3] == (1, 2, 16000)
            pcm = sound.readframes(sound.getnframes())
        code, transcript = request('/api/transcribe', {'session_id': session,
            'utterance_id': 'http-asr-left', 'sample_rate': 16000,
            'pcm_base64': base64.b64encode(pcm).decode('ascii')})
        assert code == 200, transcript
        state = action('command_submit', source='voice', text=transcript['text'], utterance_id='http-asr-left')
        assert state['desk']['command']['intent'] == 'MOVE_LEFT'
        assert not state['desk']['command']['motion_dispatched']
        report['voice'] = {**transcript, 'session_id': 'redacted-local-session'}
        report['checks'].append('synthetic WAV -> local Whisper -> authenticated HTTP -> canonical command -> echo')

        state = action('sensor_start', mode='mock')
        until = time.monotonic() + 15
        while time.monotonic() < until:
            _, state = request('/api/state')
            sensors = state['desk']['sensors']
            if not sensors['camera']['stale'] and not sensors['lidar']['stale']:
                break
            time.sleep(.1)
        assert not sensors['camera']['stale'] and not sensors['lidar']['stale'], sensors
        assert sensors['warning']['level'] == 'clear'  # Fixture radius 2 m + z .3 m exceeds the 2 m limit.
        assert not sensors['warning'].get('audio')
        assert sensors['lidar']['points'] and sensors['camera']['people_count'] == 0
        assert sensors['camera']['person_distance_m'] is None
        code, frame = request('/api/sensors/frame.jpg', decode=False)
        assert code == 200 and frame.startswith(b'\xff\xd8')
        first_at = sensors['camera']['captured_at']
        time.sleep(.5)
        _, next_sensors = request('/api/sensors/state')
        assert next_sensors['camera']['captured_at'] > first_at
        report['sensors'] = {'mode': sensors['mode'], 'camera_updated': True,
            'jpeg_bytes': len(frame), 'points': len(sensors['lidar']['points']),
            'warning': sensors['warning'], 'person_distance_m': None}
        action('sensor_stop')
        assert request('/api/sensors/frame.jpg', decode=False)[0] == 204
        assert not runtime._sensors.snapshot()['thread_alive']
        assert not runtime._sensors.source.snapshot()['worker_alive']
        report['checks'].append('mock sensor child -> actual CPU detector -> JPEG + pointcloud updates -> clean stop')

        report['commands'] = []
        # Stop is last because it closes the application's SDK worker.
        for intent in ['MOVE_LEFT', 'MOVE_RIGHT', 'HOIST_UP', 'HOIST_DOWN', 'WORK_COMPLETE', 'STOP', 'EMERGENCY_STOP']:
            state = action('command_submit', source='text', text=RECOMMENDED_PHRASES[intent], utterance_id='text-'+intent)
            record = state['desk']['command']
            assert record['intent'] == intent and not record['motion_dispatched']
            assert not record['physical_motion_completed'] and not record['robot_emergency_stop_executed']
            assert not record['queued_for_later_execution']
            code, wav = request(record['audio']['url'], decode=False)
            assert code == 200 and wav.startswith(b'RIFF')
            report['commands'].append({'intent': intent, 'state': record['state'], 'echo_text': record['echo_text'], 'audio_bytes': len(wav)})
        assert state['phase'] == 'stopped'
        report['checks'].append('all seven text intents -> crane meaning echo -> no motion; STOP closes dispatch')

        manifest = json.loads((ROOT/'assets/audio/manifest.json').read_text(encoding='utf-8'))['clips']
        for clip, definition in command_audio_catalog().items():
            assert manifest[clip]['text'] == definition['text']
            assert hashlib.sha256((ROOT/'assets/audio'/definition['file']).read_bytes()).hexdigest() == manifest[clip]['sha256']
        report['verified_audio_clips'] = len(command_audio_catalog())
        player = AnnouncementPlayer(SDK_PYTHON, mode='mock', run_dir=OUT/'announcement')
        player.submit(command_clip('HOIST_UP'), 'mock-audio-transport')
        until = time.monotonic() + 6
        while time.monotonic() < until and player.snapshot()['state'] not in ('acknowledged', 'error'):
            time.sleep(.03)
        result = player.snapshot()
        assert result['state'] == 'acknowledged', result
        assert result['last_response']['source'] == 'mock_sdk' and not result['last_response']['api_called']
        report['checks'].append('243 fixed audio hashes; actual SDK mock audio RPC accepted without playback')
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        quit_heartbeat.set()
        if heartbeat: heartbeat.join(3)
        if server:
            server.shutdown(); server.server_close()
        if thread: thread.join(3)
        if player: player.stop()
        if runtime: runtime.close()
        report['elapsed_seconds'] = round(time.monotonic()-started, 2)
        (OUT/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'passed': report['passed'], 'checks': len(report['checks']), 'elapsed_seconds': report['elapsed_seconds']}))


if __name__ == '__main__':
    main()
