"""One explicit G1 right-hand-up trial, followed by one release-arm request.

Use only after staff attendance and this robot's emergency stop are confirmed.
Run with the installed SDK Python in a bounded child process. No walking,
mode switches, low-level APIs, automatic action retries or volume changes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import ipaddress
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET


def action_ids(value):
    if isinstance(value, dict):
        return ({value["id"]} if isinstance(value.get("id"), int) else set()) | set().union(
            *(action_ids(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(action_ids(item) for item in value))
    return set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-address", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--expected-fsm", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "interface_address": str(args.interface_address),
        "trial": "right_hand_up_once_then_release",
        "staff_and_emergency_stop_confirmed_by_user": True,
        "low_level_api_used": False, "walking_requested": False,
        "settings_changed": False, "automatic_action_retry": False,
        "calls": [], "action_code": None, "release_code": None,
        "physical_completion_observed": False,
    }

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        import unitree_sdk2py.core.channel as channel
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        config = ET.fromstring(channel.ChannelConfigHasInterface)
        interface = config.find(".//NetworkInterface")
        interface.attrib.pop("name", None)
        interface.set("address", str(args.interface_address))
        config.find(".//OutputFile").text = str(output.parent / "dds.log")
        channel.ChannelConfigHasInterface = ET.tostring(config, encoding="unicode")
        channel.ChannelFactoryInitialize(0, "explicit-local-address")
        arm = G1ArmActionClient()
        arm.SetTimeout(3.0)
        arm.Init()
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        time.sleep(6.0)
        original = arm._CallBase

        def allowlisted_call(api_id, parameter, priority, lease_id):
            body = json.loads(parameter)
            if not ((api_id == 7107 and body == {}) or
                    (api_id == 7106 and body in ({"data": 23}, {"data": 99}))):
                raise RuntimeError("Unapproved arm request")
            entry = {"api_id": api_id, "parameter": body,
                     "attempted_at_utc": datetime.now(timezone.utc).isoformat()}
            report["calls"].append(entry)
            save()
            result = original(api_id, parameter, priority, lease_id)
            entry["code"] = result[0]
            save()
            return result

        arm._CallBase = allowlisted_call
        list_code, actions = arm.GetActionList()
        report["action_list_code"] = list_code
        if list_code != 0 or not {23, 99}.issubset(action_ids(actions)):
            raise RuntimeError("Robot did not advertise both right_hand_up and release_arm")
        report["fsm_before"] = loco.GetFsmId()
        save()
        if report["fsm_before"] != (0, args.expected_fsm):
            raise RuntimeError("Robot mode changed or could not be read; no motion sent")
        print("Sending one right_hand_up request (23).", flush=True)
        try:
            report["action_code"] = arm.ExecuteAction(23)
            save()
            print("right_hand_up API result:", report["action_code"], flush=True)
            if report["action_code"] == 0:
                time.sleep(2.0)
        finally:
            # One release request, including when the action ACK is uncertain.
            # It is not a physical emergency stop or a motion completion check.
            report["release_code"] = arm.ExecuteAction(99)
            save()
            print("release_arm API result:", report["release_code"], flush=True)
        report["fsm_after"] = loco.GetFsmId()
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        report["api_requests_succeeded"] = report["action_code"] == 0 and report["release_code"] == 0
        report["operator_check_needed"] = not report["api_requests_succeeded"]
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["api_requests_succeeded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
