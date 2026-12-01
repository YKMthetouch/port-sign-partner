"""Open the retained live dashboard and start read-only G1 sensors on cue.

Default is a LOCAL readiness check only. --start is the explicit demo cue.
Applies the default voice to an idle session on cue, retaining its stop state.
Does not start the PC camera or submit motion.
Credentials remain in the existing authenticated dashboard process.
"""
from __future__ import annotations
import argparse
import json
import re
import socket
import time
import webbrowser
from urllib.request import Request, urlopen
from signal_catalog import DEFAULT_VOICE

BASE = 'http://127.0.0.1:54185'
G1_HOST = '192.168.123.164'


def request(path, payload=None, token=None):
    headers = {'Origin': BASE}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers.update({'Content-Type': 'application/json', 'X-Desk-Token': token})
    timeout = 22 if payload and payload.get('action') == 'restart' else 8
    with urlopen(Request(BASE + path, data=data, headers=headers), timeout=timeout) as response:
        body = response.read()
    return body.decode('utf-8') if path == '/' else json.loads(body)


def run(start=False):
    state = request('/api/state')
    if state.get('desk', {}).get('mode') != 'live':
        raise RuntimeError('実機用アプリではありません。G1センサー接続版を起動してください。')
    sensors = request('/api/sensors/state')
    if not start:
        return {'ready': True, 'dashboard_url': BASE, 'mode': 'live',
                'browser_opened': False, 'sensor_start_requested': False,
                'g1_connection_checked': False, 'sensors_running': sensors.get('running', False),
                'default_voice': DEFAULT_VOICE, 'voice_update_pending': state.get('voice') != DEFAULT_VOICE}

    # Network/authentication is only attempted after the explicit start cue.
    try:
        with socket.create_connection((G1_HOST, 22), timeout=2):
            pass
    except OSError as exc:
        raise RuntimeError('G1へ接続できません。有線LANと機体の電源を確認してください。') from exc
    page = request('/')
    match = re.search(r'<meta\s+name="desk-token"\s+content="([^"]+)"', page)
    if match is None:
        raise RuntimeError('実機用画面の操作情報を読み込めませんでした。')
    if not webbrowser.open(BASE + '/#sensor-panel'):
        raise RuntimeError('ブラウザを開けませんでした。実機用URLを手動で開いてください。')
    state = request('/api/state')
    voice_updated = False
    if state.get('voice') != DEFAULT_VOICE:
        if state.get('inflight') or state.get('desk', {}).get('input_source', 'idle') != 'idle':
            raise RuntimeError('入力または動作が進行中のため、声を変更できません。終了後に再試行してください。')
        was_stopped = bool(state.get('stopped'))
        state = request('/api/action', {'action': 'restart', 'session_id': state['session_id'],
                        'voice': DEFAULT_VOICE, 'persona': state.get('persona', 'standard'),
                        'speech_rate': state.get('speech_rate', 'normal')}, match.group(1))
        if was_stopped:
            state = request('/api/action', {'action': 'stop', 'session_id': state['session_id']}, match.group(1))
        if state.get('voice') != DEFAULT_VOICE:
            raise RuntimeError('四国めたんへの設定変更を確認できませんでした。')
        voice_updated = True
        sensors = request('/api/sensors/state')
    if sensors.get('running') and sensors.get('mode') != 'live':
        raise RuntimeError('模擬センサーが動作中です。表示を停止してから再試行してください。')
    started = not sensors.get('running')
    if started:
        request('/api/action', {'action': 'sensor_start', 'session_id': state['session_id'],
                                'mode': 'live'}, match.group(1))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        request('/api/state')  # Maintain view heartbeat during browser startup.
        sensors = request('/api/sensors/state')
        camera = sensors.get('camera', {})
        if camera.get('state') == 'live' and camera.get('freshness_verified') and not camera.get('stale'):
            return {'ready': True, 'dashboard_url': BASE, 'browser_opened': True,
                    'sensor_start_requested': started, 'camera_live': True,
                    'lidar_state': sensors.get('lidar', {}).get('state'),
                    'voice': state.get('voice'), 'voice_updated': voice_updated,
                    'motion_session_restarted': voice_updated, 'motion_commands_sent': False}
        if sensors.get('state') == 'error':
            break
        time.sleep(.25)
    return {'ready': False, 'dashboard_url': BASE, 'browser_opened': True,
            'sensor_start_requested': started, 'camera_live': False,
            'message': '画面を開きました。G1映像はまだ未受信です。画面の接続状態を確認してください。',
            'voice_updated': voice_updated, 'motion_session_restarted': voice_updated, 'motion_commands_sent': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    args = parser.parse_args()
    try:
        result = run(args.start)
    except Exception as error:
        # Do not print raw HTTP responses, authentication tokens or tracebacks.
        message = str(error) if isinstance(error, RuntimeError) else '実機用アプリを確認できません。START_G1_SENSOR_CONNECTION.cmd から再接続してください。'
        print(json.dumps({'ready': False, 'message': message}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
