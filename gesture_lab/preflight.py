"""Check local Day2 assets and SDK mock readiness without opening hardware.

No camera, speaker, DDS discovery, robot connection or package download occurs.
The optional interface report only reads the local Windows IP configuration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

from bridge_client import BridgeClient
from signal_catalog import AUDIO_CLIPS, audio_catalog
from command_audio import COMMAND_AUDIO_CLIPS,command_audio_catalog
from learned_arm_registry import LearnedArmRegistry
from builtin_crane import BuiltinCraneRegistry
from speech_input import LocalSpeechInput

ROOT = Path(__file__).resolve().parent
SDK_PYTHON = ROOT.parent / "humanoid_hackathon_env/.pixi/envs/default/python.exe"


def inspect_assets():
    results = []
    models = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8-sig"))
    for model in models:
        path = ROOT / "models" / model["file"]
        data = path.read_bytes()
        valid = hashlib.sha256(data).hexdigest() == model["sha256"] and len(data) == model["bytes"]
        results.append({"kind": "pose_model", "file": path.name, "bytes": len(data), "passed": valid})
    manifest = json.loads((ROOT / "assets/audio/manifest.json").read_text(encoding="utf-8-sig"))
    definitions={**audio_catalog(),**command_audio_catalog()}
    for name in sorted(AUDIO_CLIPS | COMMAND_AUDIO_CLIPS):
        metadata = manifest["clips"][name]
        path = ROOT / "assets/audio" / (name + ".wav")
        digest_ok = (hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
                     and metadata.get("text") == definitions[name]["text"])
        with wave.open(str(path), "rb") as sound:
            params = (sound.getnchannels(), sound.getsampwidth(), sound.getframerate(), sound.getcomptype())
            duration = sound.getnframes() / sound.getframerate()
        results.append({"kind": "speech", "file": path.name, "passed": digest_ok and params == (1, 2, 16000, "NONE") and 0 < duration <= 10,
                        "duration_seconds": round(duration, 3)})
    return results


def local_interfaces():
    if sys.platform != "win32":
        return {"checked": False, "reason": "Local Windows adapter report is unavailable on this OS"}
    command = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop | Select-Object IPAddress,PrefixLength,InterfaceAlias) | ConvertTo-Json -Compress"
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], capture_output=True,
                            encoding="utf-8-sig", timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        return {"checked": False, "reason": "Local adapter query failed"}
    entries = json.loads(result.stdout)
    if isinstance(entries, dict):
        entries = [entries]
    matches = [entry for entry in entries if entry.get("IPAddress") == "192.168.123.99"]
    return {"checked": True, "expected_pc_address": "192.168.123.99/24", "matching_local_adapters": matches,
            "configured": any(entry.get("PrefixLength") == 24 for entry in matches),
            "robot_reachable": None, "note": "This reads the PC configuration only; it does not send a ping or contact G1."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/day2_validation/preflight.json")
    parser.add_argument("--check-local-ip", action="store_true")
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--profile',choices=('g1_29_arms14','g1_23_arms10'),default='g1_29_arms14')
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--motion-backend',choices=('learned_arm','builtin'),default='learned_arm')
    parser.add_argument('--require-trained',action='store_true')
    parser.add_argument('--onsite-trial',action='store_true',help='Check local trial-selection and label gates, without contacting G1')
    parser.add_argument("--require-local-ip", action="store_true",
                        help="Require local 192.168.123.99/24 before live startup; only reads PC configuration")
    args = parser.parse_args()
    if args.motion_backend=='builtin' and (args.require_trained or args.onsite_trial):
        parser.error('Training/learned trial checks do not apply to built-in substitution')
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
              "robot_commands_sent": False, "camera_opened": False, "audio_played": False,
              "local_ip_required": args.require_local_ip,
              "app_python": sys.executable, "disk_free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2)}
    bridge = None
    try:
        report["assets"] = inspect_assets()
        registry=(BuiltinCraneRegistry() if args.motion_backend=='builtin' else
                  LearnedArmRegistry(args.manifest,profile=args.profile,labels_path=args.labels))
        report['motion_backend']=args.motion_backend
        report['builtin_motions' if args.motion_backend=='builtin' else 'learned_motions']=registry.snapshot()
        report['voice_input']=LocalSpeechInput().status()
        report['ssh_sensor_environment']={'python_present':(ROOT.parent/'integrations/g1_sensor_ssh/.venv/Scripts/python.exe').is_file(),
            'known_hosts_present':(ROOT.parent/'.local/g1_known_hosts').is_file(),
            'live_stream_verified':False,'authentication_not_tested':True}
        bridge = BridgeClient(SDK_PYTHON, mode="mock")
        ready = bridge.start()
        report["sdk_mock"] = ready
        report["passed"] = (all(item["passed"] for item in report["assets"])
            and ready.get("mode") == "mock" and ready.get("transport_initialized") is False
            and not ready.get("blocked_network_or_dds_attempts"))
        if args.require_trained:
            report['passed'] &= registry.snapshot()['available_count']==7
        if args.onsite_trial:
            checks=[]
            for item in registry.snapshot()['bindings']:
                try:
                    registry.resolve(item['intent'],require_label_confirmation=True)
                    checks.append({'intent':item['intent'],'passed':True})
                except Exception as error:checks.append({'intent':item['intent'],'passed':False,'reason':str(error)})
            report['onsite_trial_file_checks']=checks
            report['passed'] &= len(checks)==7 and all(item['passed'] for item in checks)
        if args.check_local_ip or args.require_local_ip:
            report["local_ip"] = local_interfaces()
            if args.require_local_ip and not (report["local_ip"].get("checked") is True
                                             and report["local_ip"].get("configured") is True):
                report["passed"] = False
                report["error"] = "Required local PC address 192.168.123.99/24 is not configured or could not be verified; live startup is blocked."
        report["remaining_onsite"] = ["Verify physical arm profile and read-only stationary rest capture",
            "Validate simulated rest-to-learned-motion alignment and inspect label mapping",
            "Check existing arm controller ownership/release behavior with staff present",
            "Live gesture accuracy, microphone, audible crane announcements and G1 sensor streams",
            "Observed custom motion and return; no per-gesture confirmation button required"]
        if args.motion_backend=='builtin':
            report['remaining_onsite']=[
                'Confirm connected G1 advertises built-in actions 15,17,18,22,23,24,26 and release 99',
                'Observe substituted built-in movement and return after crane announcement',
                'Check live camera, microphone and sensor streams as needed']
    except Exception as error:
        report["error"] = str(error)
    finally:
        if bridge is not None:
            bridge.close()
            report["worker_closed"] = not bridge.snapshot()["alive"]
            report["passed"] &= report["worker_closed"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "result": str(args.output), "error": report.get("error")}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
