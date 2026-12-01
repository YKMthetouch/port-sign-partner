"""Read G1 service information over an explicitly selected wired interface.

Run using humanoid_hackathon_env's SDK Python, in a bounded child process.
Only API version, volume, action-list and locomotion FSM GET requests are sent.
No speech, motion, mode switches, setters or low-level topics are used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import ipaddress
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--interface-address", type=ipaddress.IPv4Address,
                        help="Explicit local wired IP for SDK versions with ASCII-only XML")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if any(char in args.interface for char in '<>&"\r\n'):
        parser.error("Invalid interface name")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "interface": args.interface, "mode": "live_read_only",
        "interface_address": str(args.interface_address) if args.interface_address else None,
        "motion_commands_sent": False, "speech_commands_sent": False,
        "low_level_api_used": False, "settings_changed": False,
        "services": [], "requests": [], "passed": False,
    }

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        import unitree_sdk2py.core.channel as channel
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        # The installed SDK uses /tmp/cdds.LOG. Change only this process's
        # trace destination to the report folder; do not edit installed SDK.
        config = ET.fromstring(channel.ChannelConfigHasInterface)
        if args.interface_address:
            interface_node = config.find(".//NetworkInterface")
            interface_node.attrib.pop("name", None)
            interface_node.set("address", str(args.interface_address))
        config.find(".//OutputFile").text = str(output.parent / "dds.log")
        channel.ChannelConfigHasInterface = ET.tostring(config, encoding="unicode")
        channel.ChannelFactoryInitialize(0, args.interface)
        report["dds_initialized"] = True
        save()
        clients = []
        for service, cls, method, getter_id in (
            ("voice", AudioClient, "GetVolume", 1005),
            ("arm", G1ArmActionClient, "GetActionList", 7107),
            ("sport", LocoClient, "GetFsmId", 7001),
        ):
            client = cls()
            client.SetTimeout(2.0)
            client.Init()
            clients.append((service, client, method, getter_id))
        # Create all endpoints before waiting for discovery. The robot's first
        # reply can arrive later than the sample's one-second startup delay.
        time.sleep(6.0)
        for service, client, method, getter_id in clients:
            original = client._CallBase

            def read_only_call(api_id, parameter, priority, lease_id,
                               original=original, service=service, getter_id=getter_id):
                if api_id not in (1, getter_id) or json.loads(parameter) != {} or lease_id != 0:
                    raise RuntimeError("Request is outside the read-only allowlist")
                entry = {"service": service, "api_id": api_id, "parameter": {}}
                report["requests"].append(entry)
                save()
                started = time.monotonic()
                result = original(api_id, parameter, priority, lease_id)
                entry.update(code=result[0], elapsed_seconds=round(time.monotonic() - started, 3))
                save()
                return result

            client._CallBase = read_only_call
            item = {"service": service, "expected_version": client.GetApiVersion()}
            report["services"].append(item)
            try:
                item["server_version"] = client.GetServerApiVersion()
                item[method] = getattr(client, method)()
                item["passed"] = item["server_version"][0] == 0 and item[method][0] == 0
            except Exception as error:
                item.update(passed=False, error=f"{type(error).__name__}: {error}")
            save()
            print(json.dumps({"service": service, "passed": item["passed"]}), flush=True)
        report["passed"] = all(item["passed"] for item in report["services"])
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps({"passed": report["passed"], "report": str(output), "error": report.get("error")}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
