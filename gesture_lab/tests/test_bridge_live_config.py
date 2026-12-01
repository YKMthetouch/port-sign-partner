"""Live-path configuration is inspected with fakes; no DDS or robot connection."""
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from bridge_client import BridgeClient
from robot_bridge import (ACTIONS, CLIPS, LIVE_DISCOVERY_SECONDS, RobotBridge,
                          live_channel_config, normalize_interface_address, validate_request)
from signal_catalog import AUDIO_CLIPS


TEMPLATE = """<CycloneDDS><Domain Id="any"><General><Interfaces>
<NetworkInterface name="$__IF_NAME__$" priority="default" multicast="default"/>
</Interfaces></General><Tracing><Verbosity>config</Verbosity>
<OutputFile>/tmp/cdds.LOG</OutputFile></Tracing></Domain></CycloneDDS>"""


class LiveConfigTests(unittest.TestCase):
    def test_explicit_local_ipv4_replaces_unicode_name_and_trace_location(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "DDS記録.log"
            config = live_channel_config(TEMPLATE, interface="イーサネット",
                                         interface_address="192.168.123.99", trace_path=trace)
            config.encode("ascii")  # Installed Domain uses exactly this encoding.
            self.assertNotIn("<?xml", config)
            root = ET.fromstring(config)
            node = root.find(".//NetworkInterface")
            self.assertEqual(node.get("address"), "192.168.123.99")
            self.assertNotIn("name", node.attrib)
            self.assertNotIn("autodetermine", node.attrib)
            self.assertEqual(node.get("multicast"), "default")
            self.assertEqual(root.find(".//OutputFile").text, str(trace.resolve()))
            self.assertNotIn("/tmp/cdds.LOG", config)

    def test_legacy_ascii_interface_name_remains_explicit_and_xml_is_escaped(self):
        config = live_channel_config(TEMPLATE, interface='Ethernet & "wired"', trace_path="trace.log")
        node = ET.fromstring(config).find(".//NetworkInterface")
        self.assertEqual(node.get("name"), 'Ethernet & "wired"')
        self.assertNotIn("address", node.attrib)
        self.assertNotIn("autodetermine", node.attrib)
        config.encode("ascii")

    def test_invalid_or_unsafe_ipv4_never_reaches_initialization(self):
        for address in ("192.168.123.99/24", "bad", "::1", "0.0.0.0", "127.0.0.1",
                        "239.255.0.1", "255.255.255.255", 123, True):
            with self.subTest(address=address), self.assertRaises(ValueError):
                normalize_interface_address(address)
            with self.subTest(client_address=address), self.assertRaises(ValueError):
                BridgeClient("unused-python", mode="live", interface_address=address)
        with self.assertRaises(ValueError):
            live_channel_config(TEMPLATE, trace_path="trace.log")
        with self.assertRaises(ValueError):
            BridgeClient("unused-python", mode="live")

    def test_live_initialization_only_creates_endpoints_and_waits_for_discovery(self):
        calls = []
        class Client:
            def __init__(self):
                calls.append("construct")
            def SetTimeout(self, seconds):
                calls.append(("timeout", seconds))
            def Init(self):
                calls.append("init")
            # Deliberately no Move, ExecuteAction, TTS, setter or mode method.

        channel = SimpleNamespace(ChannelConfigHasInterface=TEMPLATE)
        def initialize(domain, interface):
            calls.append(("domain", domain, interface))
            config = ET.fromstring(channel.ChannelConfigHasInterface)
            self.assertEqual(config.find(".//NetworkInterface").get("address"), "192.168.123.99")
        channel.ChannelFactoryInitialize = initialize
        bridge = object.__new__(RobotBridge)
        bridge.interface, bridge.interface_address = "イーサネット", "192.168.123.99"
        bridge.rpc_timeout = 2.0
        with tempfile.TemporaryDirectory() as directory, patch("robot_bridge.time.sleep") as sleep:
            bridge.dds_trace_path = Path(directory) / "trace.log"
            bridge._initialize_live(channel, Client, Client)
        sleep.assert_called_once_with(LIVE_DISCOVERY_SECONDS)
        self.assertEqual(channel.ChannelConfigHasInterface, TEMPLATE)
        self.assertEqual(calls, [("domain", 0, "explicit-network-selection"), "construct", "construct",
                                 ("timeout", 2.0), "init", ("timeout", 2.0), "init"])

    def test_live_config_is_restored_even_if_domain_initialization_fails(self):
        channel = SimpleNamespace(ChannelConfigHasInterface=TEMPLATE,
                                  ChannelFactoryInitialize=lambda *_: (_ for _ in ()).throw(RuntimeError("domain unavailable")))
        bridge = object.__new__(RobotBridge)
        bridge.interface, bridge.interface_address, bridge.rpc_timeout = None, "192.168.123.99", 2.0
        with tempfile.TemporaryDirectory() as directory:
            bridge.dds_trace_path = Path(directory) / "trace.log"
            with self.assertRaisesRegex(RuntimeError, "domain unavailable"):
                bridge._initialize_live(channel, lambda: self.fail("client created after domain failure"), object)
        self.assertEqual(channel.ChannelConfigHasInterface, TEMPLATE)

    def test_new_pose_actions_and_fixed_persona_clip_names_are_allowlisted(self):
        self.assertEqual(ACTIONS["right hand up"], 23)
        self.assertEqual(ACTIONS["hands up"], 15)
        self.assertTrue(AUDIO_CLIPS.issubset(CLIPS))
        self.assertIn("call_echo", CLIPS)
        for name in ("right hand up", "hands up"):
            validate_request({"version": 1, "session_id": "s", "proposal_id": "p", "request_id": "r",
                              "operation": "gesture", "payload": {"name": name}, "expires_at": time.monotonic() + 1})
        for clip in ("../voice", "pose_custom_call_echo", "/tmp/voice.wav"):
            with self.subTest(clip=clip), self.assertRaises(ValueError):
                validate_request({"version": 1, "session_id": "s", "proposal_id": "p", "request_id": "r",
                                  "operation": "play_audio", "payload": {"clip": clip}, "expires_at": time.monotonic() + 1})


class ClientStartupTests(unittest.TestCase):
    def start_fake(self, mode, timeout=None):
        client = BridgeClient("unused-python", mode=mode,
                              interface_address="192.168.123.99" if mode == "live" else None,
                              dds_trace_path="trace.log")
        waits = []
        class ReadyEvent:
            def wait(self, timeout):
                waits.append(timeout)
                client._ready = {"type": "ready", "version": 1, "mode": mode,
                                 "service_verified": False}
        class NoThread:
            def __init__(self, *args, **kwargs): pass
            def start(self): pass
            def join(self, timeout=None): pass
        process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(), stderr=io.BytesIO(),
                                  poll=lambda: 0)
        client._ready_event = ReadyEvent()
        try:
            with patch("bridge_client.subprocess.Popen", return_value=process) as spawn, patch("bridge_client.threading.Thread", NoThread):
                ready = client.start(timeout=timeout)
            self.assertFalse(ready["service_verified"])
            return spawn.call_args.args[0], waits
        finally:
            client.close()

    def test_live_default_startup_timeout_accounts_for_six_second_discovery(self):
        command, waits = self.start_fake("live")
        self.assertEqual(waits, [15.0])
        self.assertEqual(command[command.index("--interface-address") + 1], "192.168.123.99")
        self.assertEqual(command[command.index("--dds-trace-path") + 1], "trace.log")

    def test_mock_default_is_short_and_explicit_timeout_is_respected(self):
        command, waits = self.start_fake("mock")
        self.assertEqual(waits, [5.0])
        self.assertNotIn("--interface-address", command)
        _, waits = self.start_fake("live", timeout=.25)
        self.assertEqual(waits, [.25])

    def test_bad_timeout_does_not_create_a_process(self):
        for timeout in (0, -1, float("nan"), float("inf"), True, "15"):
            with self.subTest(timeout=timeout), patch("bridge_client.subprocess.Popen") as spawn:
                client = BridgeClient("unused-python")
                with self.assertRaises(ValueError):
                    client.start(timeout=timeout)
                spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
