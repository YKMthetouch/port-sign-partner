"""Exercise the real HTTP/runtime/subprocess pipeline in SDK mock mode only.

No live-mode option is provided. This is not a physical locomotion test.
"""
from pathlib import Path
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desk import DeskServer
from desk_runtime import DeskRuntime


def main():
    directory = ROOT / 'runs/locomotion_validation/http_mock'
    runtime = DeskRuntime(mode='mock', motion_backend='builtin',
        enable_locomotion_output=True, run_dir=directory)
    server = DeskServer(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval':.05}, daemon=True)
    thread.start()
    base = server.origin
    report = {'mode':'mock', 'physical_motion_completed':False, 'live_api_calls':0,
              'microphone_tested':False, 'results':[]}
    try:
        page = urllib.request.urlopen(base+'/', timeout=3).read().decode()
        token = re.search(r'<meta name="desk-token" content="([^"]+)"', page).group(1)
        def state():
            with urllib.request.urlopen(base+'/api/state', timeout=3) as response:
                return json.load(response)
        session = state()['session_id']
        def action(name, **values):
            request = urllib.request.Request(base+'/api/action',
                data=json.dumps({'action':name,'session_id':session,**values}).encode(),
                headers={'Content-Type':'application/json','Origin':base,'X-Desk-Token':token},method='POST')
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.load(response)
        def submit(text, identity=None):
            return action('command_submit', text=text, source='text', utterance_id=identity or str(uuid.uuid4()))
        def terminal(expected):
            deadline = time.monotonic()+6
            while time.monotonic()<deadline:
                current = state()
                motion = current['desk']['locomotion']
                if not motion['busy']:
                    assert motion['phase']==expected, motion
                    assert motion['transport']['status']['physical_motion_completed'] is False
                    return motion
                time.sleep(.03)
            raise TimeoutError('Mock locomotion did not finish')

        for direction, text in [('forward','G1、前へ5センチ'),('backward','G1、後ろへ5センチ'),
                                ('left','G1、左へ5センチ'),('right','G1、右へ5センチ'),
                                ('turn_left','G1、左へ5度旋回'),('turn_right','G1、右へ5度旋回')]:
            identity = str(uuid.uuid4())
            accepted = submit(text, identity)['desk']['command']
            assert accepted['state']=='locomotion_started', accepted
            duplicate = submit(text, identity)['desk']['command']
            # The retained command remains the original; the dispatch identity
            # and non-queued transport guarantee the duplicate does not run.
            assert duplicate['command_id']==accepted['command_id']
            done = terminal('finished_unverified')
            assert done['transport']['status']['context']['direction']==direction
            assert done['transport']['status']['last_stop_code']==0
            report['results'].append({'direction':direction,'phase':done['phase'],
                'stop_code':done['transport']['status']['last_stop_code']})

        for text in ['G1、前へ1メートル','G1、右へ90度旋回','G1、前に進まないで']:
            rejected = submit(text)['desk']['command']
            assert rejected['state']=='rejected', rejected
        accepted = submit('G1、前へ30センチ')['desk']['command']
        assert accepted['state']=='locomotion_started'
        time.sleep(.12)
        blocked = submit('右へ移動')['desk']['command']
        assert blocked['state']=='blocked_motion_unavailable' and blocked['reason']=='locomotion_active'
        stopped = submit('停止')['desk']['command']
        assert stopped['intent']=='LOCOMOTION_STOP' and stopped['state']=='locomotion_stopping'
        terminal('stopped_unverified')
        report['plain_stop_routed_to_locomotion'] = True
        report['arm_move_during_locomotion_blocked'] = True

        # Legacy crane language still enters the successful existing workflow.
        crane = submit('右へ移動')['desk']['command']
        assert crane['intent']=='MOVE_RIGHT' and crane['custom_workflow_started'], crane
        deadline = time.monotonic()+12
        while time.monotonic()<deadline:
            flow = state()['desk']['custom_motion']['workflow']
            if flow['phase']=='finished_unverified':break
            assert flow['phase'] not in {'failed','unavailable'}, flow
            time.sleep(.05)
        else:raise TimeoutError('Existing builtin mock workflow did not finish')
        report['existing_crane_workflow_finished'] = True

        submit('G1、前へ30センチ')
        # Deliberately cease viewer heartbeats; backend owns automatic stop.
        time.sleep(2.3)
        disconnected = runtime.snapshot()['desk']['locomotion']
        assert disconnected['phase']=='stopped_unverified', disconnected
        report['viewer_disconnect_stopped'] = True
        report['passed'] = True
    except Exception as error:
        report['passed'] = False
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        runtime.close()
        output = directory.parent/'http_mock.json'
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'passed':report.get('passed',False),'report':str(output)},ensure_ascii=False))


if __name__=='__main__':
    main()
