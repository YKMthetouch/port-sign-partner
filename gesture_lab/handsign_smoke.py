"""Exercise button-free hand-sign flows with SDK mock and synthetic input only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from desk_runtime import DeskRuntime

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/handsign_validation/result.json')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'passed': False, 'robot_commands_sent': False, 'camera_opened': False,
              'source': 'synthetic observations and SDK mock; no physical motion verification',
              'flows': []}
    runtime = None
    try:
        runtime = DeskRuntime(mode='mock', confirmation_mode='handsign', run_dir=args.output.parent / 'desk')

        def action(name, **fields):
            return runtime.action({'action': name, 'session_id': runtime.snapshot()['session_id'], **fields})

        def until(predicate, timeout=30):
            deadline = time.monotonic() + timeout
            phases = []
            while time.monotonic() < deadline:
                # This is a mock-only test's simulated open dashboard.
                runtime.view_heartbeat()
                state = runtime.snapshot()
                if not phases or phases[-1] != state['phase']:
                    phases.append(state['phase'])
                if state['restart_required']:
                    raise AssertionError('Workflow stopped: ' + state['phase'])
                if predicate(state):
                    return state, phases
                time.sleep(.03)
            raise AssertionError('Workflow timeout: ' + runtime.snapshot()['phase'])

        for label in ('CALL', 'DONE'):
            action('demo', label='UNKNOWN')
            until(lambda state: not state['needs_neutral_after_review'], 3)
            action('demo', label=label)
            state, phases = until(lambda state: state['phase'] == 'completed' and state['proposal']['signal'] == label)
            assert not state['requires_result_review'] and not state['can_confirm']
            assert not state['proposal']['human_confirmed'] and not state['physical_motion_completed']
            assert state['desk']['result_review']['status'] == 'unverified'
            assert state['needs_neutral_after_review']
            proposal_id = state['proposal_id']
            runtime.view_heartbeat()
            time.sleep(.7)
            assert runtime.snapshot()['proposal_id'] == proposal_id
            assert runtime.snapshot()['phase'] == 'completed'
            report['flows'].append({'signal': label, 'phases': phases,
                                   'human_confirmation_used': False, 'repeat_while_held': False,
                                   'physical_motion_completed': False, 'passed': True})
        events = [json.loads(line) for line in runtime.log_file.read_text(encoding='utf-8').splitlines()]
        operations = [event['request']['operation'] for event in events if event['kind'] == 'request_sent']
        assert operations == ['play_audio', 'play_audio', 'gesture', 'release'] * 2
        assert not any(event['kind'] in ('human_confirmation', 'human_result_review') for event in events)
        assert not any(event.get('response', {}).get('api_called') for event in events)
        assert not any(event.get('response', {}).get('blocked_network_or_dds_attempts') for event in events)
        report.update(passed=True, operations=operations, events_file=str(runtime.log_file))
    except Exception as error:
        report['error'] = str(error)
    finally:
        if runtime is not None:
            runtime.close()
            report['worker_closed'] = not runtime._bridge.snapshot().get('alive', True)
            report['passed'] = report['passed'] and report['worker_closed']
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
