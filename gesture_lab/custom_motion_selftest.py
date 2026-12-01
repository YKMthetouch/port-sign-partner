"""Fixture-only DeskRuntime -> real SDK mock worker integration; no robot use."""
import hashlib
import json
from pathlib import Path
import tempfile
import time

from custom_motion_registry import CustomMotionRegistry, FLAGS, unset_binding
from desk_runtime import DeskRuntime
from intent_commands import INTENTS

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'runs/custom_motion_selftest'
    output.mkdir(parents=True, exist_ok=True)
    production = ROOT / 'config/custom_motions.json'
    original = production.read_bytes()
    report = {'fixture_only': True, 'synthetic_training_and_registration': True,
              'actual_training_artifacts_authorized': False, 'physical_motion_completed': False,
              'robot_commands_sent': False, 'responses': [], 'passed': False}
    runtime = None
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='custom-motion-fixture-') as temporary:
            base = Path(temporary)
            motion, runs = base/'motion', base/'runs'
            motion.mkdir(); (runs/'fixture_run').mkdir(parents=True)
            source = motion/'fixture_capture.zip'
            checkpoint = runs/'fixture_run/policy.fixture'
            learned = runs/'fixture_run/learned.fixture'
            for path in (source, checkpoint, learned):
                path.write_bytes(b'SYNTHETIC TEST FIXTURE ONLY: '+path.name.encode())
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            binding = unset_binding()
            binding.update({key: True for key in FLAGS})
            binding.update(capsule_id='fixture_capture', archive_sha256=sha(source),
                robot_action_name='fixture_hoist_up', duration_seconds=2.0,
                confirmed_by='SYNTHETIC SELFTEST ONLY, NOT A ROBOT APPROVAL',
                training_run_id='fixture_run', checkpoint_path='fixture_run/policy.fixture',
                checkpoint_sha256=sha(checkpoint), trained_motion_path='fixture_run/learned.fixture',
                trained_motion_sha256=sha(learned))
            bindings = {intent: unset_binding() for intent in INTENTS}
            bindings['HOIST_UP'] = binding
            registry_path = base/'registry.json'
            registry_path.write_text(json.dumps({'version': 1, 'bindings': bindings}), encoding='utf-8')
            registry = CustomMotionRegistry(registry_path, motion, runs)
            runtime = DeskRuntime(mode='mock', run_dir=output/'runtime', view_timeout=30)
            with runtime._lock:
                runtime._custom_registry = registry
                runtime._custom_motion.registry = registry
                real_poll = runtime._bridge.poll
                def capture():
                    values = real_poll()
                    report['responses'].extend(values)
                    return values
                runtime._bridge.poll = capture
            runtime.view_heartbeat()
            runtime.action({'action': 'command_submit', 'session_id': runtime._session.session_id,
                            'text': '巻き上げ', 'source': 'text', 'utterance_id': 'fixture-hoist-up'})
            deadline = started + 24
            while time.monotonic() < deadline:
                runtime.view_heartbeat()
                state = runtime.snapshot()['desk']['custom_motion']['workflow']
                if state['phase'] == 'finished_unverified':
                    break
                if state['phase'] in ('failed', 'unavailable'):
                    raise AssertionError(state)
                time.sleep(.03)
            else:
                raise TimeoutError('fixture runtime did not finish within bounded test')
            report['after_duration'] = state
            with runtime._lock:
                runtime._custom_motion.stop('fixture_test_complete')
            while time.monotonic() < deadline:
                runtime.view_heartbeat()
                state = runtime.snapshot()['desk']['custom_motion']['workflow']
                if state['phase'] == 'stopped_unverified':
                    break
                time.sleep(.03)
            report['final_state'] = state
            operations = [row['operation'] for row in report['responses']]
            assert operations == ['custom_list', 'play_audio', 'custom_execute', 'custom_stop'], operations
            assert all(row['status'] == 'ok' and row['source'] == 'mock_sdk'
                       and row['api_called'] is False and row['physical_motion_completed'] is False
                       and row['blocked_network_or_dds_attempts'] == [] for row in report['responses'])
            assert state['phase'] == 'stopped_unverified', state
            assert report['responses'][2]['request_details']['parameter'] == {'action_name': 'fixture_hoist_up'}
            assert production.read_bytes() == original
            report['production_config_unchanged'] = True
            report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        if runtime is not None:
            runtime.close()
        report['elapsed_seconds'] = time.monotonic() - started
        (output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'fixture_only': True,
                      'elapsed_seconds': report['elapsed_seconds'], 'error': report.get('error'),
                      'report': str(output/'result.json')}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
