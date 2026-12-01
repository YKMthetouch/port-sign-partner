r"""Check the installed Unitree high-level SDK with an in-memory RPC stub.

Run from the workspace root in PowerShell with:
    & .\humanoid_hackathon_env\.pixi\envs\default\python.exe .\isaac_check\sdk_offline_contract_check.py

No SDK client constructor or Init method is called. The real high-level methods,
Client._Call and ClientBase._CallBase execute, but SendRequest terminates in a
plain Python object. DDS entity construction and Python socket activity are
blocked. This is a serialization/return-value test, not robot or DDS validation.
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "sdk_contract"
PINNED_COMMIT = "814556d15970dd2ecf1c9984e845ca02ab07e206"
blocked_calls = []


def forbidden(label):
    def fail(*args, **kwargs):
        blocked_calls.append(label)
        raise RuntimeError("Offline contract test forbids " + label)
    return fail


def network_guard(event, args):
    # DDS uses native sockets, so it has separate constructor/entry guards.
    if event in {"socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}:
        forbidden(event)()


def main():
    sys.addaudithook(network_guard)
    baseline_threads = {t.ident for t in threading.enumerate()}
    checks = []
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "scope": "real installed SDK methods, local in-memory RPC stub; no DDS transport",
        "robot_connected": False,
        "robot_commands_sent": False,
        "physical_motion_completed": False,
        "pinned_sdk_commit": PINNED_COMMIT,
        "checks": checks,
    }

    with ExitStack() as guards:
        # Importing these definitions does not create DDS entities. Guard them
        # before importing Unitree's clients, which import these same classes.
        import cyclonedds.domain
        import cyclonedds.pub
        import cyclonedds.sub
        import cyclonedds.topic

        for cls in (
            cyclonedds.domain.Domain, cyclonedds.domain.DomainParticipant,
            cyclonedds.pub.Publisher, cyclonedds.pub.DataWriter,
            cyclonedds.sub.Subscriber, cyclonedds.sub.DataReader,
            cyclonedds.topic.Topic,
        ):
            guards.enter_context(patch.object(cls, "__init__", forbidden(cls.__name__ + ".__init__")))

        from unitree_sdk2py.core import channel
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
        from unitree_sdk2py.g1.arm import g1_arm_action_api as arm_api
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        from unitree_sdk2py.g1.audio import g1_audio_api as audio_api
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.g1.loco import g1_loco_api as loco_api
        from unitree_sdk2py.rpc.client import Client
        from unitree_sdk2py.rpc.client_base import ClientBase
        from unitree_sdk2py.rpc.client_stub import ClientStub
        from unitree_sdk2py.rpc.internal import (
            RPC_ERR_CLIENT_API_TIMEOUT, RPC_ERR_CLIENT_API_NOT_MATCH,
            RPC_ERR_CLIENT_API_NOT_REG, RPC_ERR_CLIENT_SEND, RPC_ERR_UNKNOWN,
            RPC_ERR_SERVER_API_PARAMETER,
        )
        from unitree_sdk2py.utils.future import FutureResult

        guards.enter_context(patch.object(channel, "ChannelFactoryInitialize", forbidden("ChannelFactoryInitialize")))
        for cls, methods in (
            (channel.ChannelFactory, ["Init", "CreateChannel", "CreateSendChannel", "CreateRecvChannel"]),
            (channel.ChannelPublisher, ["__init__", "Init", "Write"]),
            (channel.ChannelSubscriber, ["__init__", "Init", "Read"]),
            (ClientBase, ["__init__"]),
            (ClientStub, ["__init__", "Init", "Send", "SendRequest"]),
            (G1ArmActionClient, ["__init__", "Init"]),
            (AudioClient, ["__init__", "Init"]),
            (LocoClient, ["__init__", "Init"]),
        ):
            for method in methods:
                guards.enter_context(patch.object(cls, method, forbidden(cls.__name__ + "." + method)))

        class Stub:
            def __init__(self, service, mode="success", code=0, data="{}"):
                self.service, self.mode, self.code, self.data = service, mode, code, data
                self.requests = []
                self.removed = []

            def SendRequest(self, request, timeout):
                self.requests.append({"service": self.service, "api_id": request.header.identity.api_id,
                                      "parameter": json.loads(request.parameter), "timeout_seconds": timeout})
                if self.mode == "send_failure":
                    return None
                if self.mode == "exception":
                    raise TimeoutError("injected in-memory transport exception")
                if self.mode in {"timeout", "failed_future"}:
                    result = FutureResult(
                        FutureResult.FUTUTE_ERR_TIMEOUT if self.mode == "timeout" else FutureResult.FUTURE_ERR_FAILED,
                        "injected in-memory failure",
                    )
                else:
                    api_id = request.header.identity.api_id + (1 if self.mode == "wrong_api" else 0)
                    response = SimpleNamespace(
                        header=SimpleNamespace(identity=SimpleNamespace(api_id=api_id), status=SimpleNamespace(code=self.code)),
                        data=self.data,
                    )
                    result = FutureResult(FutureResult.FUTURE_SUCC, "in-memory response", response)
                return SimpleNamespace(GetResult=lambda wait: result)

            def RemoveFuture(self, request_id):
                self.removed.append(request_id)

        def client(cls, service, api_ids, **stub_options):
            # object.__new__ bypasses all SDK constructors and their DDS setup.
            obj = object.__new__(cls)
            obj._Client__apiMapping = {api_id: 0 for api_id in api_ids}
            obj._Client__enableLease = False
            obj._Client__leaseClient = None
            obj._Client__apiVersion = "offline-test"
            obj._ClientBase__timeout = 1.0
            obj._ClientBase__stub = Stub(service, **stub_options)
            obj.tts_index = 0
            return obj

        def check(name, obj, method, args, expected, expected_api, expected_parameter, expected_exception=None):
            stub = obj._ClientBase__stub
            start = len(stub.requests)
            error = None
            value = None
            try:
                value = getattr(obj, method)(*args)
            except Exception as exc:
                error = type(exc).__name__
            requests = stub.requests[start:]
            passed = value == expected and error == expected_exception
            passed = passed and len(requests) == 1 and requests[0]["api_id"] == expected_api
            passed = passed and requests[0]["parameter"] == expected_parameter
            row = {"name": name, "method": obj.__class__.__name__ + "." + method,
                   "returned": value, "exception": error, "requests": requests,
                   "future_removed": bool(stub.removed), "passed": passed}
            checks.append(row)
            return value

        # Real mapping and real parameter serialization for the three planned
        # gestures, plus the release action used by the supplied samples.
        services = {"arm": arm_api.ARM_ACTION_SERVICE_NAME,
                    "audio": audio_api.AUDIO_SERVICE_NAME,
                    "loco": loco_api.LOCO_SERVICE_NAME}
        checks.append({"name": "service_names", "actual": services,
                       "passed": services == {"arm": "arm", "audio": "voice", "loco": "sport"}})
        report["declared_api_versions"] = {"arm": arm_api.ARM_ACTION_API_VERSION,
                                           "voice": audio_api.AUDIO_API_VERSION,
                                           "sport": loco_api.LOCO_API_VERSION}
        expected_actions = {"high wave": 26, "reject": 22, "clap": 17, "release arm": 99}
        checks.append({"name": "planned_gesture_ids", "actual": {n: action_map.get(n) for n in expected_actions},
                       "passed": all(action_map.get(n) == v for n, v in expected_actions.items())})
        for name, action_id in expected_actions.items():
            obj = client(G1ArmActionClient, "arm", [7106, 7107])
            check("arm_" + name, obj, "ExecuteAction", (action_id,), 0, 7106, {"data": action_id})
        for mode, code, expected in (
            ("success", RPC_ERR_SERVER_API_PARAMETER, RPC_ERR_SERVER_API_PARAMETER),
            ("timeout", 0, RPC_ERR_CLIENT_API_TIMEOUT),
            ("send_failure", 0, RPC_ERR_CLIENT_SEND),
            ("failed_future", 0, RPC_ERR_UNKNOWN),
            ("wrong_api", 0, RPC_ERR_CLIENT_API_NOT_MATCH),
        ):
            obj = client(G1ArmActionClient, "arm", [7106], mode=mode, code=code)
            check("arm_" + mode + "_" + str(code), obj, "ExecuteAction", (26,), expected, 7106, {"data": 26})
        obj = client(G1ArmActionClient, "arm", [7106], mode="exception")
        check("arm_transport_exception_propagates", obj, "ExecuteAction", (26,), None, 7106,
              {"data": 26}, expected_exception="TimeoutError")

        obj = client(AudioClient, "voice", [1001, 1004, 1006, 1010])
        for label in ("CALL", "HOLD"):
            message = "Read " + label + ". Please confirm."
            check("tts_" + label, obj, "TtsMaker", (message, 0), 0, 1001,
                  {"index": 0, "text": message, "speaker_id": 0})
        checks.append({"name": "tts_index_stays_zero_from_default", "observed_index": obj.tts_index,
                       "passed": obj.tts_index == 0,
                       "note": "This documents the pinned SDK's doubling expression; it is not an endorsement."})
        check("volume_parameter", obj, "SetVolume", (40,), 0, 1006, {"volume": 40})
        check("led_parameter", obj, "LedControl", (0, 64, 128), 0, 1010, {"R": 0, "G": 64, "B": 128})
        obj = client(AudioClient, "voice", [1001], mode="timeout")
        check("tts_timeout", obj, "TtsMaker", ("Timeout check", 0), RPC_ERR_CLIENT_API_TIMEOUT, 1001,
              {"index": 0, "text": "Timeout check", "speaker_id": 0})
        obj = client(AudioClient, "voice", [1004], code=RPC_ERR_SERVER_API_PARAMETER)
        check("play_stop_discards_error_code", obj, "PlayStop", ("offline-demo",), 0, 1004,
              {"app_name": "offline-demo"})

        obj = client(LocoClient, "sport", [7105])
        check("set_velocity_returns_result", obj, "SetVelocity", (0.2, 0.0, 0.0), 0, 7105,
              {"velocity": [0.2, 0.0, 0.0], "duration": 1.0})
        check("move_default_is_one_second_and_returns_none", obj, "Move", (0.2, 0.0, 0.0), None, 7105,
              {"velocity": [0.2, 0.0, 0.0], "duration": 1})
        check("stop_move_sends_zero_velocity_and_returns_none", obj, "StopMove", (), None, 7105,
              {"velocity": [0.0, 0.0, 0.0], "duration": 1.0})
        obj = client(LocoClient, "sport", [7105], mode="timeout")
        check("set_velocity_exposes_timeout", obj, "SetVelocity", (0.2, 0.0, 0.0), RPC_ERR_CLIENT_API_TIMEOUT, 7105,
              {"velocity": [0.2, 0.0, 0.0], "duration": 1.0})
        check("move_hides_timeout_result", obj, "Move", (0.2, 0.0, 0.0), None, 7105,
              {"velocity": [0.2, 0.0, 0.0], "duration": 1})
        check("stop_move_hides_timeout_result", obj, "StopMove", (), None, 7105,
              {"velocity": [0.0, 0.0, 0.0], "duration": 1.0})

        obj = client(G1ArmActionClient, "arm", [])
        value = obj.ExecuteAction(26)
        checks.append({"name": "unregistered_api_is_not_sent", "returned": value,
                       "passed": value == RPC_ERR_CLIENT_API_NOT_REG and not obj._ClientBase__stub.requests})

        sdk_files = {Path(inspect.getfile(obj)).resolve() for obj in
                     (G1ArmActionClient, AudioClient, LocoClient, Client, ClientBase, arm_api, audio_api, loco_api)}
        report["sdk_version"] = importlib.metadata.version("unitree_sdk2py")
        report["sdk_source_files"] = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(sdk_files)]

    lock = ROOT.parent / "humanoid_hackathon_env" / "pixi.lock"
    report["pinned_commit_found_in_lock"] = PINNED_COMMIT in lock.read_text(encoding="utf-8")
    report["blocked_network_or_dds_attempts"] = blocked_calls
    report["new_live_threads"] = [t.name for t in threading.enumerate() if t.ident not in baseline_threads]
    report["checks_passed"] = sum(bool(c["passed"]) for c in checks)
    report["checks_total"] = len(checks)
    report["passed"] = (all(c["passed"] for c in checks) and not blocked_calls
                        and not report["new_live_threads"] and report["pinned_commit_found_in_lock"])
    report["limitations"] = [
        "No DDS serialization, discovery, transport, actual service or robot was exercised.",
        "API registration/version fields were supplied manually; constructors and Init were forbidden.",
        "Zero return is an injected RPC success code, not speech/motion completion.",
        "TTS language and audio playback were not tested.",
        "Move and StopMove hide even timeout codes in this pinned SDK.",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": f"{report['checks_passed']}/{len(checks)}",
                      "report": str(OUT / "result.json"), "robot_connected": False}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
