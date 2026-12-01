"""Allowlisted G1 high-level commands over UTF-8 JSONL; mock SDK by default.

Mock mode executes installed SDK request construction with a memory stub and
blocks DDS/socket entry points. Live mode must be explicitly selected and is
not exercised by offline checks. An API acknowledgement is never a physical
motion or audio-completion acknowledgement. No locomotion/low-level API exists
in this bridge.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch
import wave
import xml.etree.ElementTree as ET

from signal_catalog import AUDIO_CLIPS
from command_audio import COMMAND_AUDIO_CLIPS
from custom_arm_action import CustomArmActionClient, parse_action_inventory

VERSION = 1
MAX_LINE = 65536
ACTIONS = {"high wave": 26, "reject": 22, "clap": 17,
           "right hand up": 23, "hands up": 15, "x-ray":24, "high five":18}
BUILTIN_CRANE_PRESETS = {15:'both_hands_up',17:'clamp',18:'high_five',22:'refuse',
                       23:'right_hand_up',24:'ultraman_ray',26:'wave_above_head',99:'release_arm'}


def verify_builtin_inventory(payload):
    inventory = parse_action_inventory(payload)
    actual = {row['id']: row['name'] for row in inventory.presets}
    if any(actual.get(identity) != name for identity,name in BUILTIN_CRANE_PRESETS.items()):
        raise ValueError('Connected G1 does not advertise the reviewed built-in crane substitutes and release')
    return [{'id':identity,'name':name} for identity,name in BUILTIN_CRANE_PRESETS.items()]
CLIPS = frozenset(f"{signal}_{phase}" for signal in ("call", "hold", "done") for phase in ("echo", "confirmed")) | AUDIO_CLIPS | COMMAND_AUDIO_CLIPS
OPERATIONS = frozenset({"speak", "gesture", "release", "play_audio", "custom_list", "custom_execute", "custom_stop"})
MOCK_CUSTOM_ACTIONS = tuple({"name": "fixture_" + name, "time": 2.0} for name in
    ("move_left", "move_right", "hoist_up", "hoist_down", "stop", "emergency_stop", "work_complete"))
PINNED_COMMIT = "814556d15970dd2ecf1c9984e845ca02ab07e206"
ROOT = Path(__file__).resolve().parent
LIVE_DISCOVERY_SECONDS = 6.0
AUDIO_CHUNK_BYTES = 96000
AUDIO_CHUNK_INTERVAL_SECONDS = 1.0
BUILTIN_ARM_RPC_TIMEOUT_SECONDS = 10.0


def normalize_interface_address(value):
    """Validate an explicit local unicast IPv4, without looking up any NIC."""
    if value is None:
        return None
    if not isinstance(value, (str, ipaddress.IPv4Address)):
        raise ValueError("interface_address must be a local IPv4 address")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as error:
        raise ValueError("interface_address must be a local IPv4 address") from error
    if address.is_unspecified or address.is_multicast or address.is_loopback or int(address) == 0xFFFFFFFF:
        raise ValueError("interface_address must select a wired unicast interface")
    return str(address)


def live_channel_config(template, *, interface=None, interface_address=None, trace_path):
    """Build per-process SDK XML without editing installed packages or OS settings.

    Explicit local address selection avoids the installed CycloneDDS Python
    binding's ASCII-only config encoding when Windows uses a Japanese NIC name.
    The SDK's default /tmp trace path is replaced by a task-local file.
    """
    address = normalize_interface_address(interface_address)
    if interface is not None and not isinstance(interface, str):
        raise ValueError("interface must be a name")
    if not address and not (interface and interface.strip()):
        raise ValueError("live mode requires an explicit interface or interface_address")
    config = ET.fromstring(template)
    node = config.find(".//NetworkInterface")
    if node is None:
        raise ValueError("Installed SDK network configuration is unsupported")
    for attribute in ("name", "address", "autodetermine"):
        node.attrib.pop(attribute, None)
    node.set("address" if address else "name", address or interface.strip())
    trace = config.find(".//OutputFile")
    if trace is None:
        raise ValueError("Installed SDK trace configuration is unsupported")
    trace.text = str(Path(trace_path).resolve())
    # Non-ASCII filenames/names become XML character references. No raw
    # Unicode reaches Domain(config.encode('ascii')).
    return ET.tostring(config, encoding="us-ascii", xml_declaration=False).decode("ascii")


def validate_request(value):
    if not isinstance(value, dict):
        raise ValueError("request must be an object")
    required = {"version", "session_id", "proposal_id", "request_id", "operation", "payload", "expires_at"}
    if set(value) != required or type(value["version"]) is not int or value["version"] != VERSION:
        raise ValueError("unsupported request fields or version")
    for key in ("session_id", "proposal_id", "request_id"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value[key]):
            raise ValueError(f"invalid {key}")
    expiry = value["expires_at"]
    if type(expiry) not in (int, float) or not math.isfinite(expiry):
        raise ValueError("expires_at must be a finite monotonic timestamp")
    operation, payload = value["operation"], value["payload"]
    if not isinstance(operation, str) or operation not in OPERATIONS or not isinstance(payload, dict):
        raise ValueError("unsupported operation or payload")
    if operation == "speak":
        if set(payload) != {"text"} or not isinstance(payload["text"], str) or not 1 <= len(payload["text"]) <= 500:
            raise ValueError("speak requires 1..500 characters of text")
        if not payload["text"].strip() or any(ord(c) < 32 and c not in "\n\t" for c in payload["text"]):
            raise ValueError("invalid speech text")
    elif operation == "gesture":
        if set(payload) != {"name"} or not isinstance(payload["name"], str) or payload["name"] not in ACTIONS:
            raise ValueError("gesture is not allowlisted")
    elif operation == "play_audio":
        if set(payload) != {"clip"} or not isinstance(payload["clip"], str) or payload["clip"] not in CLIPS:
            raise ValueError("audio clip is not allowlisted")
    elif operation == "custom_execute":
        if (set(payload) != {"name"} or not isinstance(payload["name"], str)
                or not payload["name"].strip() or len(payload["name"].encode("utf-8")) > 512
                or any(ord(c) < 32 or ord(c) == 127 for c in payload["name"])):
            raise ValueError("custom_execute requires a registered action name")
    elif payload:
        raise ValueError("release/custom_list/custom_stop require an empty payload")
    return value


class RobotBridge:
    def __init__(self, *, mode="mock", interface=None, interface_address=None,
                 dds_trace_path=None, mock_fault="none", speaker_id=1,
                 audio_dir=None, rpc_timeout=2.0, audio_only=False, require_builtin_actions=False):
        if mode not in ("mock", "live"):
            raise ValueError("unsupported mode")
        if interface is not None and not isinstance(interface, str):
            raise ValueError("interface must be a name")
        interface_address = normalize_interface_address(interface_address)
        if mode == "live" and not ((interface and interface.strip()) or interface_address):
            raise ValueError("live mode requires an explicit interface or interface_address")
        if mode == "live" and mock_fault != "none":
            raise ValueError("mock faults cannot be enabled in live mode")
        self.mode, self.interface, self.mock_fault = mode, interface, mock_fault
        self.interface_address = interface_address
        self.dds_trace_path = Path(dds_trace_path).resolve() if dds_trace_path is not None else None
        self.source = "mock_sdk" if mode == "mock" else "live_sdk"
        self.speaker_id = speaker_id
        self.audio_dir = Path(audio_dir or ROOT / "assets/audio").resolve()
        self.rpc_timeout = rpc_timeout
        self.audio_only = bool(audio_only)
        self.require_builtin_actions = bool(require_builtin_actions)
        self.builtin_inventory = None
        self.session_id = None
        self.cache = {}
        self._tts_sequence = 0
        self._last_audio_stream_ms = 0
        # Main speech and warning workers must not stop each other's audio.
        self._audio_app_name = 'gesture_lab_' + uuid.uuid4().hex[:12]
        self.blocked_calls = []
        self.guards = ExitStack()
        self.stubs = {}
        self._initialize()
        self.custom_arm = CustomArmActionClient.from_sdk(self.arm)
        self.custom_actions = {}
        if self.require_builtin_actions:
            code, payload = self.arm.GetActionList()
            if code != 0:
                raise RuntimeError('Could not verify G1 built-in action inventory; no movement sent')
            self.builtin_inventory = verify_builtin_inventory(payload)

    def _initialize_live(self, channel, arm_class, audio_class):
        trace_path = self.dds_trace_path or ROOT / "runs/sdk_live" / f"dds-{time.time_ns()}.log"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        config = live_channel_config(channel.ChannelConfigHasInterface,
                                     interface=self.interface, interface_address=self.interface_address,
                                     trace_path=trace_path)
        # Only the selected worker's in-memory template changes, and only while
        # creating its DDS domain. No installed SDK file is rewritten.
        with patch.object(channel, "ChannelConfigHasInterface", config):
            channel.ChannelFactoryInitialize(0, "explicit-network-selection")
        self.arm, self.audio = arm_class(), audio_class()
        for client in (self.arm, self.audio):
            client.SetTimeout(self.rpc_timeout)
            client.Init()
        # Endpoint discovery needed more than the sample's one-second delay on
        # this robot. Waiting does not verify any service or send robot commands.
        time.sleep(LIVE_DISCOVERY_SECONDS)

    def _forbidden(self, label):
        def fail(*args, **kwargs):
            self.blocked_calls.append(label)
            raise RuntimeError("mock bridge forbids " + label)
        return fail

    def _initialize(self):
        if self.mode == "mock":
            def audit(event, args):
                if event in {"socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}:
                    self._forbidden(event)()
            sys.addaudithook(audit)
            import cyclonedds.domain
            import cyclonedds.pub
            import cyclonedds.sub
            import cyclonedds.topic
            for cls in (cyclonedds.domain.Domain, cyclonedds.domain.DomainParticipant,
                        cyclonedds.pub.Publisher, cyclonedds.pub.DataWriter,
                        cyclonedds.sub.Subscriber, cyclonedds.sub.DataReader, cyclonedds.topic.Topic):
                self.guards.enter_context(patch.object(cls, "__init__", self._forbidden(cls.__name__)))

        from unitree_sdk2py.core import channel
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        from unitree_sdk2py.g1.arm import g1_arm_action_api as arm_api
        from unitree_sdk2py.g1.audio import g1_audio_api as audio_api
        from unitree_sdk2py.rpc.client_base import ClientBase
        from unitree_sdk2py.rpc.client_stub import ClientStub
        from unitree_sdk2py.utils.future import FutureResult

        if any(action_map.get(name) != code for name, code in {**ACTIONS, "release arm": 99}.items()):
            raise RuntimeError("installed SDK action mapping differs from the reviewed mapping")
        self.api_versions = {"arm": arm_api.ARM_ACTION_API_VERSION, "voice": audio_api.AUDIO_API_VERSION}
        if self.mode == "live":
            # These constructors start DDS; they are never reached in mock mode.
            self._initialize_live(channel, G1ArmActionClient, AudioClient)
            return

        self.guards.enter_context(patch.object(channel, "ChannelFactoryInitialize", self._forbidden("ChannelFactoryInitialize")))
        for cls, methods in (
            (channel.ChannelFactory, ("Init", "CreateChannel", "CreateSendChannel", "CreateRecvChannel")),
            (channel.ChannelPublisher, ("__init__", "Init", "Write")),
            (channel.ChannelSubscriber, ("__init__", "Init", "Read")),
            (ClientBase, ("__init__",)), (ClientStub, ("__init__", "Init", "Send", "SendRequest")),
            (G1ArmActionClient, ("__init__", "Init")), (AudioClient, ("__init__", "Init")),
        ):
            for name in methods:
                self.guards.enter_context(patch.object(cls, name, self._forbidden(cls.__name__ + "." + name)))
        owner = self

        class MemoryStub:
            def __init__(self, service):
                self.service, self.requests = service, []

            def SendRequest(self, request, timeout):
                binary = bytes(request.binary)
                self.requests.append({"service": self.service, "api_id": request.header.identity.api_id,
                    "parameter": json.loads(request.parameter) if request.parameter else {},
                    "parameter_raw": request.parameter, "timeout_seconds": timeout,
                    "binary_bytes": len(binary), "binary_sha256": hashlib.sha256(binary).hexdigest() if binary else None})
                fault = owner.mock_fault
                if fault == "send_error":
                    return None
                if fault == "timeout":
                    result = FutureResult(FutureResult.FUTUTE_ERR_TIMEOUT, "injected timeout")
                else:
                    error = fault == "arm_error" and self.service == "arm" or fault == "speech_error" and self.service == "voice"
                    presets = ([{'id':identity,'name':name} for identity,name in BUILTIN_CRANE_PRESETS.items()]
                               if owner.require_builtin_actions else [{"id":99,"name":"release_arm"}])
                    data = json.dumps([presets, list(MOCK_CUSTOM_ACTIONS)]) if self.service == "arm" and request.header.identity.api_id == 7107 else "{}"
                    response = SimpleNamespace(header=SimpleNamespace(
                        identity=SimpleNamespace(api_id=request.header.identity.api_id),
                        status=SimpleNamespace(code=3204 if error else 0)), data=data)
                    result = FutureResult(FutureResult.FUTURE_SUCC, "in-memory response", response)
                return SimpleNamespace(GetResult=lambda wait: result)

            def RemoveFuture(self, identity):
                pass

        def make(cls, service, ids):
            client = object.__new__(cls)
            client._Client__apiMapping = {api_id: 0 for api_id in ids}
            client._Client__enableLease = False
            client._Client__leaseClient = None
            client._Client__apiVersion = self.api_versions[service]
            client._ClientBase__timeout = self.rpc_timeout
            stub = MemoryStub(service)
            self.stubs[service] = stub
            client._ClientBase__stub = stub
            client.tts_index = 0
            return client

        self.arm = make(G1ArmActionClient, "arm", [7106])
        self.audio = make(AudioClient, "voice", [1001, 1003, 1004])

    def ready(self):
        return {"type": "ready", "version": VERSION, "mode": self.mode, "source": self.source,
                "robot_connected": None if self.mode == "live" else False,
                "connection_status": "transport_initialized_unverified" if self.mode == "live" else "not_connected",
                "transport_initialized": self.mode == "live",
                "service_verified": False, "physical_motion_completed": False,
                "audio_only":self.audio_only,"arm_operations_enabled":not self.audio_only,
                "builtin_action_inventory":self.builtin_inventory,
                "builtin_inventory_source":('live_GetActionList' if self.mode=='live' else 'explicit_fixture') if self.builtin_inventory else None,
                "discovery_wait_seconds": LIVE_DISCOVERY_SECONDS if self.mode == "live" else 0.0,
                "speaker_id": self.speaker_id, "api_versions": self.api_versions,
                "audio_clips_available": sorted(name for name in CLIPS if (self.audio_dir / (name + ".wav")).is_file()),
                "blocked_network_or_dds_attempts": list(self.blocked_calls)}

    def response(self, request, status, message, **extra):
        request = request if isinstance(request, dict) else {}
        return {"type": "response", "version": VERSION,
                **{key: request.get(key) for key in ("session_id", "proposal_id", "request_id", "operation")},
                "status": status, "code": None, "source": self.source, "api_called": False,
                "sdk_method_called": False, "physical_motion_completed": False,
                "audio_playback_completed": False, "message": message,
                "blocked_network_or_dds_attempts": list(self.blocked_calls), **extra}

    def _load_audio(self, clip):
        path = self.audio_dir / (clip + ".wav")
        manifest = json.loads((self.audio_dir / "manifest.json").read_text(encoding="utf-8-sig"))
        entry = manifest.get("clips", {}).get(clip, {})
        if entry.get("file") != path.name or entry.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("audio clip does not match the generated manifest")
        with wave.open(str(path), "rb") as stream:
            if stream.getparams()[:3] != (1, 2, 16000) or stream.getcomptype() != "NONE":
                raise ValueError("audio clip must be uncompressed 16 kHz mono signed 16-bit PCM WAV")
            duration = stream.getnframes() / 16000
            if not 0 < duration <= 10:
                raise ValueError("audio clip duration must be within 0..10 seconds")
            pcm = stream.readframes(stream.getnframes())
            if len(pcm) != stream.getnframes() * 2:
                raise ValueError("audio clip is truncated")
        return pcm, duration

    def _play_audio(self, request, pcm, details):
        """Send one logical clip with the robot's numeric, paced stream format.

        UUID request IDs still provide protocol correlation and deduplication.
        Only PlayStream's separate ID is numeric. Reset only this worker's
        previous stream before starting a clip. Callers already wait its audio
        duration; no duration sleep or premature stop is added here. The
        original deadline covers reset and chunks; no partial-stream retries.
        """
        self._last_audio_stream_ms = max(int(time.time() * 1000), self._last_audio_stream_ms + 1)
        stream_id = str(self._last_audio_stream_ms)
        details.update(audio_pcm_bytes=len(pcm), audio_pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                       audio_chunk_count=(len(pcm) + AUDIO_CHUNK_BYTES - 1) // AUDIO_CHUNK_BYTES,
                       audio_chunks=[], audio_stream_id=stream_id,
                       audio_app_name=self._audio_app_name,
                       audio_session_reset={'api_id':1004,'app_name':self._audio_app_name,'code':None})
        invoked = False

        def finish(status, message, code=None, **extra):
            return self.response(request, status, message, code=code,
                                 api_called=self.mode == "live" and invoked,
                                 sdk_method_called=invoked, **details, **extra)

        try:
            remaining=request['expires_at']-time.monotonic()
            if remaining<=0:return finish('expired','audio command expired before session reset')
            self.audio.SetTimeout(min(self.rpc_timeout,remaining))
            invoked=True
            # The installed AudioClient.PlayStop masks failures by returning
            # zero. Use its exact fixed RPC/parameter and inspect the real code.
            try:
                reset_code,_=self.audio._Call(1004,json.dumps({'app_name':self._audio_app_name}))
            finally:
                if self.mode=='mock' and self.stubs['voice'].requests:
                    details['audio_session_reset']['request_details']=self.stubs['voice'].requests[-1]
            if type(reset_code) is not int:
                raise RuntimeError('SDK returned an unexpected audio-reset acknowledgement type')
            details['audio_session_reset']['code']=reset_code
            if reset_code!=0:
                return finish('error',f'Audio session reset API error {reset_code}; PCM was not sent',reset_code,
                              ack_scope='api_response')
            if time.monotonic()>=request['expires_at']:
                return finish('expired','audio session reset arrived after the command deadline')
            for index, offset in enumerate(range(0, len(pcm), AUDIO_CHUNK_BYTES)):
                if index and self.mode == "live":
                    # Do not sleep beyond the request's remaining authority.
                    if request["expires_at"] - time.monotonic() <= AUDIO_CHUNK_INTERVAL_SECONDS:
                        return finish("expired", "audio deadline cannot accommodate the next chunk interval")
                    time.sleep(AUDIO_CHUNK_INTERVAL_SECONDS)
                remaining = request["expires_at"] - time.monotonic()
                if remaining <= 0:
                    return finish("expired", "audio command expired before the next chunk")
                chunk = pcm[offset:offset + AUDIO_CHUNK_BYTES]
                record = {"index": index, "offset_bytes": offset, "pcm_bytes": len(chunk),
                          "pcm_sha256": hashlib.sha256(chunk).hexdigest(), "code": None,
                          "api_id": 1003, "stream_id": stream_id}
                remaining = request["expires_at"] - time.monotonic()
                if remaining <= 0:
                    return finish("expired", "audio command expired during chunk preparation")
                self.audio.SetTimeout(min(self.rpc_timeout, remaining))
                details["audio_chunks"].append(record)
                invoked = True
                try:
                    code, _ = self.audio.PlayStream(self._audio_app_name, stream_id, chunk)
                finally:
                    if self.mode == "mock" and self.stubs["voice"].requests:
                        record["request_details"] = self.stubs["voice"].requests[-1]
                if type(code) is not int:
                    raise RuntimeError("SDK returned an unexpected acknowledgement type")
                record["code"] = code
                if code != 0:
                    return finish("error", f"SDK API error {code}; later audio chunks were not sent", code,
                                  ack_scope="api_response")
                if time.monotonic() >= request["expires_at"]:
                    return finish("expired", "audio acknowledgement arrived after the command deadline")
            return finish("ok", "API acknowledged all audio chunks; playback completion is unverified", 0,
                          ack_scope="api_response")
        except Exception as error:
            return finish("error", f"{type(error).__name__}: {error}",
                          execution_uncertain=self.mode == "live" and invoked)
        finally:
            self.audio.SetTimeout(self.rpc_timeout)

    def _builtin_arm_action(self,request,details):
        """Wait for an existing high-level action ACK within the original lease."""
        remaining=request['expires_at']-time.monotonic()
        if remaining<=0:return self.response(request,'expired','Arm action expired before SDK invocation')
        budget=min(BUILTIN_ARM_RPC_TIMEOUT_SECONDS if self.require_builtin_actions else self.rpc_timeout,remaining)
        details['arm_rpc_timeout_seconds']=budget
        self.arm.SetTimeout(budget)
        began=time.monotonic();fault=None;code=None
        try:
            code=self.arm.ExecuteAction(99 if request['operation']=='release' else ACTIONS[request['payload']['name']])
        except Exception as error:fault=f'{type(error).__name__}: {error}'
        finally:
            details['arm_rpc_elapsed_ms']=(time.monotonic()-began)*1000
            self.arm.SetTimeout(self.rpc_timeout)
        common={'api_called':self.mode=='live','sdk_method_called':True,**details}
        if fault is not None:
            return self.response(request,'error',fault,execution_uncertain=self.mode=='live',**common)
        if type(code) is not int:
            return self.response(request,'error','SDK returned an unexpected acknowledgement type',
                                 execution_uncertain=self.mode=='live',**common)
        if time.monotonic()>=request['expires_at']:
            return self.response(request,'expired','Arm acknowledgement arrived after the command deadline',
                                 code=code,execution_uncertain=self.mode=='live',ack_scope='api_response',**common)
        return self.response(request,'ok' if code==0 else 'error',
            'API acknowledged; physical completion is unverified' if code==0 else f'SDK API error {code}',
            code=code,ack_scope='api_response',**common)

    def handle(self, raw):
        try:
            request = validate_request(raw)
        except (ValueError, TypeError) as error:
            return self.response(raw, "error", str(error))
        if self.audio_only and request['operation'] not in ('speak','play_audio'):
            return self.response(request,'error','This worker is audio-only; all arm operations are disabled')
        if self.session_id is None:
            self.session_id = request["session_id"]
        if request["session_id"] != self.session_id:
            return self.response(request, "error", "session mismatch; restart bridge for a new session")
        fingerprint = json.dumps(request, sort_keys=True, ensure_ascii=True, allow_nan=False)
        request_id = request["request_id"]
        if request_id in self.cache:
            previous, response = self.cache[request_id]
            if previous != fingerprint:
                return self.response(request, "error", "request_id reused with a different request")
            return {**response, "duplicate": True, "reexecuted": False}
        if len(self.cache) >= 4096:
            return self.response(request, "error", "session command limit reached; restart with a new session")
        if time.monotonic() >= request["expires_at"]:
            result = self.response(request, "expired", "command deadline expired before execution")
            self.cache[request_id] = fingerprint, result
            return result
        operation, payload = request["operation"], request["payload"]
        service = "arm" if operation in ("gesture", "release", "custom_list", "custom_execute", "custom_stop") else "voice"
        details = {}
        invoked = False
        try:
            if operation == "custom_execute" and payload["name"] not in self.custom_actions:
                raise ValueError("custom action is not in this session's successful GetActionList; list first")
            if operation == "play_audio":
                pcm, duration = self._load_audio(payload["clip"])
                details["audio_duration_seconds"] = duration
                details["audio_clip"] = payload["clip"]
            # Loading/validation may have consumed the remaining validity window.
            if time.monotonic() >= request["expires_at"]:
                result = self.response(request, "expired", "command expired during preparation")
            elif operation == "play_audio":
                result = self._play_audio(request, pcm, details)
                invoked = result["sdk_method_called"]
            elif operation in ('gesture','release'):
                result=self._builtin_arm_action(request,details)
                invoked=result['sdk_method_called']
            else:
                invoked = True
                if operation == "speak":
                    # Pinned SDK doubles rather than increments tts_index. Seed it
                    # with an increasing integer so transmitted IDs are 2,4,6...
                    self._tts_sequence += 1
                    self.audio.tts_index = self._tts_sequence
                    code = self.audio.TtsMaker(payload["text"], self.speaker_id)
                    details["tts_index"] = self.audio.tts_index
                elif operation == "custom_list":
                    self.custom_actions = {}
                    self.custom_arm.allowed_names = frozenset()
                    code, inventory = self.custom_arm.GetActionList()
                    if code == 0:
                        self.custom_actions = inventory.custom_by_name
                        self.custom_arm.allowed_names = frozenset(self.custom_actions)
                    details["custom_actions"] = [{"name": item.name, "duration_seconds": item.duration_seconds}
                                                 for item in self.custom_actions.values()]
                    details["inventory_source"] = "explicit_fixture" if self.mode == "mock" else "live_GetActionList"
                    details["motion_content_verified"] = False
                elif operation == "custom_execute":
                    details["custom_action_name"] = payload["name"]
                    details["reported_duration_seconds"] = self.custom_actions[payload["name"]].duration_seconds
                    details["motion_content_verified"] = False
                    code = self.custom_arm.ExecuteCustomAction(payload["name"])
                elif operation == "custom_stop":
                    code = self.custom_arm.StopCustomAction()
                    details["emergency_stop_verified"] = False
                if type(code) is not int:
                    raise RuntimeError("SDK returned an unexpected acknowledgement type")
                result = self.response(request, "ok" if code == 0 else "error",
                    "API acknowledged; physical completion is unverified" if code == 0 else f"SDK API error {code}",
                    code=code, api_called=self.mode == "live", sdk_method_called=True,
                    ack_scope="api_response", **details)
        except Exception as error:
            result = self.response(request, "error", f"{type(error).__name__}: {error}",
                api_called=self.mode == "live" and invoked, sdk_method_called=invoked,
                execution_uncertain=self.mode == "live" and invoked, **details)
        if self.mode == "mock" and invoked and self.stubs[service].requests:
            result["request_details"] = self.stubs[service].requests[-1]
        result["blocked_network_or_dds_attempts"] = list(self.blocked_calls)
        self.cache[request_id] = fingerprint, result
        return result

    def close(self):
        self.guards.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--interface", help="Explicit wired NIC name, or use --interface-address")
    parser.add_argument("--interface-address", help="Explicit local wired IPv4; supports Windows Japanese NIC names")
    parser.add_argument("--dds-trace-path", type=Path, help="Worker-local DDS trace file; never a robot path")
    parser.add_argument("--mock-fault", choices=("none", "timeout", "send_error", "arm_error", "speech_error"), default="none")
    parser.add_argument("--speaker-id", type=int, choices=(0, 1), default=1)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "assets/audio")
    parser.add_argument('--audio-only',action='store_true')
    parser.add_argument('--require-builtin-actions',action='store_true')
    args = parser.parse_args()
    if args.mode == "live" and not (args.interface or args.interface_address):
        parser.error("--mode live requires --interface or --interface-address")
    if args.mode == "live" and args.mock_fault != "none":
        parser.error("--mock-fault is not available in live mode")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    output = sys.stdout

    def send(value):
        output.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()

    engine = None
    try:
        # SDK diagnostics may print to stdout. Keep the protocol channel clean.
        with redirect_stdout(sys.stderr):
            engine = RobotBridge(mode=args.mode, interface=args.interface, interface_address=args.interface_address,
                                 dds_trace_path=args.dds_trace_path, mock_fault=args.mock_fault,
                                 speaker_id=args.speaker_id, audio_dir=args.audio_dir,audio_only=args.audio_only,
                                 require_builtin_actions=args.require_builtin_actions)
        send(engine.ready())
        while True:
            line = sys.stdin.buffer.readline(MAX_LINE + 1)
            if not line:
                break
            if len(line) > MAX_LINE:
                send(engine.response({}, "error", "request exceeds the 64 KiB protocol limit"))
                return 2
            try:
                request = json.loads(line.decode("utf-8"), parse_constant=lambda s: (_ for _ in ()).throw(ValueError("non-finite JSON")))
                with redirect_stdout(sys.stderr):
                    result = engine.handle(request)
            except (UnicodeError, ValueError) as error:
                result = engine.response({}, "error", "invalid UTF-8 JSON: " + str(error))
            send(result)
        return 0
    except Exception as error:
        send({"type": "fatal", "version": VERSION, "message": f"{type(error).__name__}: {error}",
              "source": "mock_sdk" if args.mode == "mock" else "live_sdk",
              "physical_motion_completed": False})
        return 1
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
