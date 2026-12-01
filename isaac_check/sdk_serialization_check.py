"""Exercise installed Unitree IDL binary codecs entirely in local memory.

No DDS entity, SDK client, or channel is constructed or initialized. CDR byte
encoding is distinct from DDS discovery/transport and from a G1 executing an API.
Run with humanoid_hackathon_env/.pixi/envs/default/python.exe.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import struct
import sys
import threading
import traceback
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "offline_suite" / "sdk" / "serialization"
PINNED_COMMIT = "814556d15970dd2ecf1c9984e845ca02ab07e206"
blocked_calls = []


def forbidden(label):
    def fail(*args, **kwargs):
        blocked_calls.append(label)
        raise RuntimeError("Offline serialization check forbids " + label)
    return fail


def network_guard(event, args):
    if event in {"socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}:
        forbidden(event)()


def main():
    sys.addaudithook(network_guard)
    baseline_threads = {t.ident for t in threading.enumerate()}
    checks = []
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Installed Unitree IDL Request_/Response_ CDR byte serialization in memory only",
        "python": sys.version,
        "python_executable": sys.executable,
        "robot_connected": False,
        "robot_commands_sent": False,
        "dds_transport_exercised": False,
        "pinned_sdk_commit": PINNED_COMMIT,
        "checks": checks,
        "limitations": [
            "No DDS discovery, transport, service registration, or robot was exercised.",
            "Successful roundtrip does not establish compatibility with the actual robot firmware.",
            "Japanese text preservation does not establish supported TTS language or audio output.",
            "Timeout 3104 is a local client result, not a Request_ field or simulated server reply.",
            "Fixture requests use known high-level API IDs; no robot client constructor or Init is called.",
        ],
    }

    def check(name, callback):
        try:
            details = callback() or {}
            checks.append({"name": name, "passed": True, **details})
        except Exception as exc:
            checks.append({"name": name, "passed": False,
                           "error_type": type(exc).__name__, "error": str(exc)})

    try:
        with ExitStack() as guards:
            import cyclonedds.domain
            import cyclonedds.pub
            import cyclonedds.sub
            import cyclonedds.topic
            import cyclonedds.idl
            import cyclonedds.idl._main
            from cyclonedds.idl import Endianness

            for cls in (
                cyclonedds.domain.Domain, cyclonedds.domain.DomainParticipant,
                cyclonedds.pub.Publisher, cyclonedds.pub.DataWriter,
                cyclonedds.sub.Subscriber, cyclonedds.sub.DataReader,
                cyclonedds.topic.Topic,
            ):
                guards.enter_context(patch.object(cls, "__init__", forbidden(cls.__name__ + ".__init__")))

            from unitree_sdk2py.core import channel
            guards.enter_context(patch.object(channel, "ChannelFactoryInitialize", forbidden("ChannelFactoryInitialize")))
            for cls, methods in (
                (channel.Channel, ["__init__"]),
                (channel.ChannelFactory, ["Init", "CreateChannel", "CreateSendChannel", "CreateRecvChannel"]),
                (channel.ChannelPublisher, ["__init__", "Init", "Write"]),
                (channel.ChannelSubscriber, ["__init__", "Init", "Read"]),
            ):
                for method in methods:
                    guards.enter_context(patch.object(cls, method, forbidden(cls.__name__ + "." + method)))

            from unitree_sdk2py.rpc.client_base import ClientBase
            from unitree_sdk2py.rpc.client_stub import ClientStub
            from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
            from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            for cls, methods in (
                (ClientBase, ["__init__"]),
                (ClientStub, ["__init__", "Init", "Send", "SendRequest"]),
                (G1ArmActionClient, ["__init__", "Init"]),
                (AudioClient, ["__init__", "Init"]),
                (LocoClient, ["__init__", "Init"]),
            ):
                for method in methods:
                    guards.enter_context(patch.object(cls, method, forbidden(cls.__name__ + "." + method)))

            from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
                Request_, RequestHeader_, RequestIdentity_, RequestLease_, RequestPolicy_,
                Response_, ResponseHeader_, ResponseStatus_,
            )
            from unitree_sdk2py.g1.arm import g1_arm_action_api as arm_api
            from unitree_sdk2py.g1.audio import g1_audio_api as audio_api
            from unitree_sdk2py.rpc import internal

            def request(api_id, parameter, *, binary=None, noreply=False, priority=0,
                        request_id=0x123456789ABCDEF, lease_id=0):
                return Request_(
                    RequestHeader_(RequestIdentity_(request_id, api_id),
                                   RequestLease_(lease_id), RequestPolicy_(priority, noreply)),
                    json.dumps(parameter, ensure_ascii=False), binary or [],
                )

            def roundtrip(value, endianness, *, json_field=None, expected_json=None):
                encoded = value.serialize(endianness=endianness, use_version_2=False)
                restored = type(value).deserialize(encoded)
                assert isinstance(encoded, bytes) and len(encoded) > 4
                assert asdict(restored) == asdict(value), "IDL fields changed across CDR encode/decode"
                assert encoded[:4] == (b"\x00\x01\x00\x00" if endianness == Endianness.Little else b"\x00\x00\x00\x00")
                assert restored.serialize(endianness=endianness, use_version_2=False) == encoded
                if json_field:
                    assert json.loads(getattr(restored, json_field)) == expected_json
                return {"bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest(),
                        "cdr_version": 1, "endianness": endianness.name,
                        "api_id": restored.header.identity.api_id}

            tts = {"index": 0, "text": "北九州市の安全確認です。通路に障害物があります。", "speaker_id": 0}
            tts_request = request(audio_api.ROBOT_API_ID_AUDIO_TTS, tts)
            for endian in (Endianness.Little, Endianness.Big):
                check("japanese_tts_" + endian.name,
                      lambda endian=endian: roundtrip(tts_request, endian, json_field="parameter", expected_json=tts))

            for action in ("high wave", "reject", "clap", "release arm"):
                parameter = {"data": action_map[action]}
                value = request(arm_api.ROBOT_API_ID_ARM_ACTION_EXECUTE_ACTION, parameter)
                check("arm_" + action.replace(" ", "_"),
                      lambda value=value, parameter=parameter: roundtrip(
                          value, Endianness.Little, json_field="parameter", expected_json=parameter))

            binary_request = request(1003, {}, binary=[0, 1, 127, 128, 254, 255],
                                     noreply=True, priority=-2147483648,
                                     request_id=9223372036854775807, lease_id=-9223372036854775808)
            for endian in (Endianness.Little, Endianness.Big):
                check("request_binary_and_header_bounds_" + endian.name,
                      lambda endian=endian: roundtrip(binary_request, endian))

            success_data = {"message": "確認済み", "volume": 40}
            error_data = {"message": "入力パラメータが不正です"}
            responses = [
                ("success", internal.RPC_OK, success_data, []),
                ("server_parameter_error", internal.RPC_ERR_SERVER_API_PARAMETER, error_data, []),
                ("binary_response", internal.RPC_OK, {}, [0, 127, 128, 255]),
            ]
            response_values = []
            for label, code, payload, binary in responses:
                value = Response_(ResponseHeader_(RequestIdentity_(0x123456789ABCDEF, 1001), ResponseStatus_(code)),
                                  json.dumps(payload, ensure_ascii=False), binary)
                response_values.append(value)
                for endian in (Endianness.Little, Endianness.Big):
                    check(label + "_" + endian.name,
                          lambda value=value, endian=endian, payload=payload: roundtrip(
                              value, endian, json_field="data", expected_json=payload))

            def truncated_rejected(value):
                data = value.serialize()[:8]  # CDR header plus incomplete int64 identity.
                try:
                    type(value).deserialize(data)
                except struct.error as exc:
                    return {"bytes": len(data), "expected_error": type(exc).__name__}
                raise AssertionError("Truncated required identity was accepted")

            check("truncated_request_rejected", lambda: truncated_rejected(tts_request))
            check("truncated_response_rejected", lambda: truncated_rejected(response_values[0]))

            def timeout_schema():
                field_names = {cls.__name__: [f.name for f in fields(cls)] for cls in
                               (Request_, RequestHeader_, RequestPolicy_, ResponseHeader_, ResponseStatus_)}
                assert all("timeout" not in names for names in field_names.values())
                assert internal.RPC_ERR_CLIENT_API_TIMEOUT == 3104
                source = inspect.getsource(ClientBase._CallBase)
                assert "RPC_ERR_CLIENT_API_TIMEOUT" in source and "FutureResult.FUTUTE_ERR_TIMEOUT" in source
                return {"client_timeout_code": 3104, "schema_fields": field_names,
                        "note": "Timeout is generated by the client; behavior tested in the companion 26-check suite."}

            check("timeout_is_local_client_result_not_wire_field", timeout_schema)
            report["sdk_version"] = importlib.metadata.version("unitree_sdk2py")
            report["cyclonedds_version"] = importlib.metadata.version("cyclonedds")
            source_files = {Path(inspect.getfile(obj)).resolve() for obj in (
                Request_, RequestHeader_, RequestIdentity_, RequestLease_, RequestPolicy_,
                Response_, ResponseHeader_, ResponseStatus_, ClientBase, arm_api, audio_api,
                internal, cyclonedds.idl, cyclonedds.idl._main,
            )}
            report["source_files"] = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                      for p in sorted(source_files)]
    except Exception as exc:
        report["fatal_error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}

    lock = ROOT.parent / "humanoid_hackathon_env" / "pixi.lock"
    report["pinned_commit_found_in_lock"] = PINNED_COMMIT in lock.read_text(encoding="utf-8")
    report["blocked_network_or_dds_attempts"] = blocked_calls
    report["new_live_threads"] = [t.name for t in threading.enumerate() if t.ident not in baseline_threads]
    report["checks_passed"] = sum(bool(c["passed"]) for c in checks)
    report["checks_total"] = len(checks)
    report["passed"] = bool(checks) and all(c["passed"] for c in checks) and not (
        blocked_calls or report["new_live_threads"] or report.get("fatal_error")
    ) and report["pinned_commit_found_in_lock"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": f"{report['checks_passed']}/{len(checks)}",
                      "report": str(OUT / "result.json"), "robot_commands_sent": False}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
