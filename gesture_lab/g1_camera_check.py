"""Try one read-only videohub image request on a connected G1.

The installed official SDK exposes this client under go2, not g1. A successful
decoded image establishes compatibility on this robot; failure does not prove
the G1 camera is absent. Run with the SDK Python in a bounded child process.
No motion, camera configuration, service start, SSH or software install occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

MAX_IMAGE_BYTES = 20 * 1024 * 1024


def decode_payload(code, payload):
    """Require a successful RPC and a nonempty, decodable bounded image."""
    if code != 0:
        raise ValueError(f"GetImageSample failed with API code {code}")
    if not isinstance(payload, (bytes, bytearray, list, tuple)):
        raise ValueError("Unexpected image payload type")
    if not 0 < len(payload) <= MAX_IMAGE_BYTES:
        raise ValueError("Image payload is empty or exceeds 20 MiB")
    try:
        data = bytes(payload)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid byte values in image payload") from error
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 2:
        raise ValueError("Payload did not decode to an image")
    return data, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-address", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--save-image", action="store_true", help="Save one local frame.png on success")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "interface_address": str(args.interface_address),
        "method": "unitree_sdk2py.go2.video.VideoClient.GetImageSample",
        "service": "videohub", "api_id": 1001,
        "scope": "Read-only compatibility probe; G1 support is not assumed",
        "motion_commands_sent": False, "settings_changed": False,
        "low_level_api_used": False, "robot_software_changed": False,
        "image_saved": False, "video_recorded": False,
        "image_viewed": False, "requests": [], "passed": False,
    }

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        import unitree_sdk2py.core.channel as channel
        from unitree_sdk2py.go2.video.video_client import VideoClient
        config = ET.fromstring(channel.ChannelConfigHasInterface)
        interface = config.find(".//NetworkInterface")
        interface.attrib.pop("name", None)
        interface.set("address", str(args.interface_address))
        config.find(".//OutputFile").text = str(output.parent / "dds.log")
        channel.ChannelConfigHasInterface = ET.tostring(config, encoding="unicode")
        channel.ChannelFactoryInitialize(0, "explicit-local-address")
        client = VideoClient()
        client.SetTimeout(3.0)
        client.Init()
        report["expected_api_version"] = client.GetApiVersion()
        original = client._CallBinaryBase

        def get_only(api_id, parameter, priority, lease_id):
            if api_id != 1001 or parameter != [] or lease_id != 0:
                raise RuntimeError("Only the image GET request is allowed")
            entry = {"api_id": api_id, "request_bytes": 0}
            report["requests"].append(entry)
            save()
            started = time.monotonic()
            result = original(api_id, parameter, priority, lease_id)
            entry.update(code=result[0], elapsed_seconds=round(time.monotonic() - started, 3))
            save()
            return result

        client._CallBinaryBase = get_only
        time.sleep(6.0)
        code, payload = client.GetImageSample()
        report["api_code"] = code
        data, image = decode_payload(code, payload)
        report.update(width=int(image.shape[1]), height=int(image.shape[0]),
                      channels=int(image.shape[2]), payload_bytes=len(data),
                      payload_sha256=hashlib.sha256(data).hexdigest(), passed=True)
        if args.save_image:
            import cv2
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError("Could not encode the received image for local review")
            image_file = output.parent / "frame.png"
            image_file.write_bytes(encoded.tobytes())
            report.update(image_saved=True, image_path=str(image_file))
    except Exception as error:
        report.update(passed=False, error=f"{type(error).__name__}: {error}")
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
