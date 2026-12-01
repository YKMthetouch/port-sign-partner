"""Start/stop a real one-worker Agent-only dimOS blueprint without an LLM.

An isolated supervisor bounds the complete child process group to 60 seconds.
The official MockModel emits one fixed text marker; it calls no tools. All four
desk tools must be discovered in the real worker. No robot module is composed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from native_smoke import EXPECTED_TOOLS, REFERENCE_COMMIT, ROOT, SmokeFailure, isolate_environment, verify_source

MARKER = "WORKER_SMOKE_FIXED_MODEL_NO_LLM"


def group_members(group):
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            tail = (path/'stat').read_text().rsplit(')', 1)[1].split()
            if int(tail[2]) == group:
                result.append({'pid': int(path.name), 'state': tail[0]})
        except (OSError, ValueError, IndexError):
            pass
    return result


def cleanup_group(group):
    """Only the new session owned by this smoke is eligible for termination."""
    for number, delay in ((signal.SIGTERM, .3), (signal.SIGKILL, .2)):
        if not group_members(group):
            return []
        try:
            os.killpg(group, number)
        except ProcessLookupError:
            pass
        time.sleep(delay)
    return group_members(group)


def child(args):
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'passed': False,
              'reference_commit': REFERENCE_COMMIT,
              'phase': 'starting', 'process_id': os.getpid(), 'llm_called': False,
              'api_credentials_read': False, 'robot_commands_sent': False,
              'robot_blueprint_started': False, 'camera_started': False,
              'microphone_started': False, 'speech_started': False, 'dds_constructed': False,
              'scope': 'Real ModuleCoordinator and one worker, real DeskObserverAgent lifecycle, four tools registered, fixed MockModel text over native RPC/stream',
              'model_backend': 'official dimos MockModel fixed playback',
              'dimos_cli_run_executed': False, 'llm_behavior_verified': False,
              'tool_calls_from_model': [], 'system_configuration_changes_allowed': False,
              'system_configurators_skipped_via_official_test_flag': True,
              'not_verified': ['Live LLM reasoning', 'Robot/camera/microphone/speech', 'Task or motion execution', 'Long-duration unattended service', 'CLI daemon command']}
    started = time.monotonic()
    def save():
        report['elapsed_seconds'] = round(time.monotonic()-started, 3)
        args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    save()
    coordinator = router_pool = default_pool = unsubscribe = None
    worker_pids = []
    try:
        report['reviewed_source_hashes'] = verify_source(args.source_checkout)
        sys.path.insert(0, str(ROOT/'src'))
        from dimos.core.global_config import global_config
        from g1_dimos_observer.connection import load_connection
        connection = load_connection(args.connection)
        if connection.get('mode') != 'mock':
            raise SmokeFailure('only_mock_bridge_allowed')
        # Same loopback-only topology as the pinned official router test.
        with socket.socket() as reservation:
            reservation.bind(('127.0.0.1', 0))
            port = reservation.getsockname()[1]
        endpoint = f'tcp/127.0.0.1:{port}'
        settings = dict(robot_ip=None, robot_ips=None, simulation='', replay=False,
                        record='', viewer='none', n_workers=1, transport='zenoh',
                        zenoh_mode='client', zenoh_connect=endpoint, zenoh_scouting=False,
                        zenoh_multicast=False, zenoh_gossip=False, zenoh_interface='lo',
                        zenoh_domain=f'g1-worker-smoke-{os.getpid()}', zenoh_connect_timeout=2,
                        serve_coordinator_rpc=False, build_native=False, local_relay=False,
                        topic_metadata=False, relay_url=None, listen_host='127.0.0.1')
        global_config.update(**settings)
        from dimos.protocol.service.zenohservice import ZenohService, ZenohSessionPool, default_session_pool
        from dimos.core.coordination.module_coordinator import ModuleCoordinator
        from dimos.core.coordination.worker_messages import GetAttrRequest
        from g1_dimos_observer.blueprint import DeskObserverAgent
        from langchain_core.messages import AIMessage, HumanMessage
        default_pool = default_session_pool
        router_pool = ZenohSessionPool()
        router = ZenohService(session_pool=router_pool, mode='router', listen=[endpoint],
                              connect=[], multicast=False, gossip=False, scouting=False,
                              scouting_interface='lo', connect_timeout=0)
        router.start()
        report.update(phase='loopback_router_started', zenoh_router_port=port,
                      zenoh_discovery_enabled=False, zenoh_gossip_enabled=False,
                      zenoh_router_listen_host='127.0.0.1', zenoh_workers_accept_connections=False)
        save()
        fixture_path = args.output.with_name(args.output.stem+'.fixture.json')
        fixture_path.write_text(json.dumps({'responses':[{'content':MARKER,'tool_calls':[]}]}), encoding='utf-8')
        blueprint = DeskObserverAgent.blueprint(connection_file=args.connection,
            model_fixture=str(fixture_path), model='fixed-fixture-no-provider', trace_dir=None,
            instance_name='g1_worker_smoke', default_rpc_timeout=5.0).global_config(**settings)
        if [atom.module for atom in blueprint.blueprints] != [DeskObserverAgent]:
            raise SmokeFailure('unexpected_blueprint_modules')
        if blueprint.requirement_checks or blueprint.configurator_checks:
            raise SmokeFailure('unexpected_blueprint_requirements')
        report['blueprint_modules'] = ['g1_dimos_observer.blueprint.DeskObserverAgent']
        report['phase'] = 'building_real_blueprint'
        save()
        coordinator = ModuleCoordinator.build(blueprint)
        workers = coordinator._managers['python'].workers
        worker_pids = [worker.pid for worker in workers]
        if len(worker_pids) != 1 or not worker_pids[0] or not coordinator.health_check():
            raise SmokeFailure('worker_health_failed')
        proxy = coordinator.get_instance(DeskObserverAgent)
        actor = proxy.actor_instance
        registry = actor._send_request_to_worker(GetAttrRequest(actor._module_id, '_tool_registry'))
        if set(registry) != EXPECTED_TOOLS or len(registry) != 4:
            raise SmokeFailure('worker_tools_mismatch')
        report.update(phase='worker_ready', coordinator_started=True, agent_start_lifecycle_called=True,
                      agent_worker_started=True, worker_pids=worker_pids, worker_health_ok=True,
                      registered_tool_names=sorted(registry))
        save()
        received = threading.Event()
        def on_message(message):
            if isinstance(message, AIMessage) and message.content == MARKER:
                received.set()
        unsubscribe = proxy.agent.subscribe(on_message)
        time.sleep(.2)
        proxy.add_message(HumanMessage(content='Run the fixed worker lifecycle smoke marker.'))
        if not received.wait(10):
            raise SmokeFailure('worker_marker_not_received')
        if not coordinator.health_check():
            raise SmokeFailure('worker_died_after_message')
        report.update(phase='checks_complete', passed=True, fixed_model_marker_received=True,
                      native_rpc_and_output_stream_verified=True)
    except Exception as error:
        report.update(passed=False, failed_at=report['phase'], phase='failed', error_type=type(error).__name__,
                      error_frames=[{'file': frame.filename,'line':frame.lineno,'function':frame.name}
                                    for frame in traceback.extract_tb(error.__traceback__)])
        if isinstance(error, SmokeFailure):
            report['failure_code'] = str(error)
    finally:
        for name, action in [('unsubscribe', unsubscribe),
                             ('coordinator_stop', coordinator.stop if coordinator else None),
                             ('default_pool_close', default_pool.close_all if default_pool else None),
                             ('router_pool_close', router_pool.close_all if router_pool else None)]:
            if action:
                try:
                    action()
                    report[name+'_complete'] = True
                except Exception as error:
                    report.update(passed=False)
                    report[name+'_error_type'] = type(error).__name__
        report['worker_pids_remaining_after_stop'] = [pid for pid in worker_pids if Path(f'/proc/{pid}').exists()]
        if report['worker_pids_remaining_after_stop']:
            report['passed'] = False
        save()
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connection', type=Path, required=True)
    parser.add_argument('--source-checkout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.connection=args.connection.resolve(); args.source_checkout=args.source_checkout.resolve(); args.output=args.output.resolve()
    if args.output == args.connection or args.output.with_name(args.output.stem+'.fixture.json') == args.connection:
        parser.error('Output must not overwrite the private connection file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    isolate_environment()
    # This is the official test-only branch that avoids modifying host limits
    # and reading .env. It does not stub the coordinator or worker runtime.
    os.environ['PYTEST_VERSION']='g1-worker-lifecycle-smoke'
    if args.child:
        return child(args)
    if sys.platform != 'linux':
        parser.error('Run this bounded worker test in the prepared Linux runtime')
    command=[sys.executable,str(Path(__file__).resolve()),'--child','--connection',str(args.connection),
             '--source-checkout',str(args.source_checkout),'--output',str(args.output)]
    with tempfile.TemporaryDirectory(prefix='g1-worker-smoke-') as isolated:
        process=subprocess.Popen(command,cwd=isolated,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                 text=True,start_new_session=True)
        timed_out=False
        def interrupted(_number, _frame):
            raise KeyboardInterrupt('Bounded worker smoke interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            try:
                stdout,stderr=process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                timed_out=True
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    stdout,stderr=process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    stdout,stderr=process.communicate(timeout=5)
        finally:
            # Also runs on Ctrl-C, timeout's SIGTERM, or unexpected exceptions.
            # forkserver/resource-tracker belong to this new process group only.
            remaining=cleanup_group(process.pid)
            if process.poll() is None:
                process.wait(timeout=5)
            remaining=group_members(process.pid)
    leak=bool(re.search(r'/mcp/[A-Za-z0-9_-]{32,128}',stdout+stderr))
    for suffix,text in [('stdout.log',stdout),('stderr.log',stderr)]:
        clean=re.sub(r'/mcp/[A-Za-z0-9_-]{32,128}','/mcp/[REDACTED]',text)
        args.output.with_name(args.output.stem+'.'+suffix).write_text(clean,encoding='utf-8')
    report=json.loads(args.output.read_text()) if args.output.exists() else {'passed':False,'phase':'no_child_report'}
    report.update(supervisor_child_exit_code=process.returncode, supervisor_timeout=timed_out,
                  supervised_process_group=process.pid, remaining_group_processes=remaining,
                  capability_url_detected_and_redacted=leak, full_process_group_cleanup_verified=not remaining)
    report['passed']=bool(report['passed'] and process.returncode==0 and not timed_out and not remaining and not leak)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'report':str(args.output),'llm_called':False}))
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
