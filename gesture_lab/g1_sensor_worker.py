"""Read-only G1 image GET / PointCloud2 subscriber; explicit live mode only.

This legacy image GET path returned 3102 on the borrowed G1; use the explicit
SSH transport for its previously observed /dev/video4 camera. Unitree's
official unitree_ros2 README documents /utlidar/cloud; this G1's publication is
unverified until a valid sample arrives. No LiDAR switch or driver is started.
https://github.com/unitreerobotics/unitree_ros2#rviz
"""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
from copy import deepcopy
import ipaddress
import json
import math
from pathlib import Path
import re
import struct
import sys
import threading
import time
import xml.etree.ElementTree as ET


VERSION = 1
MAX_JPEG_BYTES = 1024 * 1024
MAX_CLOUD_BYTES = 8 * 1024 * 1024
MAX_CLOUD_POINTS = 500000
MAX_DISPLAY_POINTS = 512
MAX_LINE_BYTES = 2 * 1024 * 1024
STALE_SECONDS = 2.0
DEFAULT_LIDAR_TOPIC = "rt/utlidar/cloud"


def validate_sensor_config(mode="mock", interface_address=None, fps=3, lidar_topic=DEFAULT_LIDAR_TOPIC):
    if mode not in ("mock", "live"):
        raise ValueError("mode must be mock or live")
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 2 <= fps <= 5:
        raise ValueError("fps must be within 2..5")
    if mode == "live":
        try:
            address = ipaddress.IPv4Address(interface_address)
        except (ipaddress.AddressValueError, TypeError) as error:
            raise ValueError("live sensor access requires an explicit local IPv4") from error
        if address.is_unspecified or address.is_multicast or address.is_loopback or int(address) == 0xFFFFFFFF:
            raise ValueError("live sensor access requires a wired unicast IPv4")
        interface_address = str(address)
    elif interface_address is not None:
        raise ValueError("mock mode does not use a network interface")
    if lidar_topic is not None and (not isinstance(lidar_topic, str) or
            not re.fullmatch(r"rt/utlidar/cloud(?:_[a-z0-9_]{1,64})?", lidar_topic)):
        raise ValueError("Only explicit utlidar cloud subscriptions are supported")
    return {"mode": mode, "interface_address": interface_address, "fps": float(fps), "lidar_topic": lidar_topic}


def decode_pointcloud(message, max_points=MAX_DISPLAY_POINTS):
    """Bounded PointCloud2 XYZ decoder with row padding and byte order support."""
    if type(max_points) is not int or not 1 <= max_points <= MAX_DISPLAY_POINTS:
        raise ValueError("Invalid point display limit")
    dimensions = [getattr(message, key, None) for key in ("width", "height", "point_step", "row_step")]
    if any(type(value) is not int or value < 0 for value in dimensions):
        raise ValueError("Malformed point-cloud dimensions")
    width, height, point_step, row_step = dimensions
    total = width * height
    if not 0 < total <= MAX_CLOUD_POINTS or not 12 <= point_step <= 256 or row_step < width * point_step:
        raise ValueError("Unsupported or excessive point-cloud dimensions")
    raw = getattr(message, "data", None)
    if not isinstance(raw, (bytes, bytearray, list, tuple)) or not 0 < len(raw) <= MAX_CLOUD_BYTES:
        raise ValueError("Point-cloud payload is missing or excessive")
    if height * row_step > len(raw):
        raise ValueError("Truncated point cloud")
    data = bytes(raw)
    fields = {}
    for field in getattr(message, "fields", ()):
        name = getattr(field, "name", None)
        if name in ("x", "y", "z"):
            if name in fields:
                raise ValueError("Duplicate XYZ field")
            datatype, offset, count = field.datatype, field.offset, field.count
            size = {7: 4, 8: 8}.get(datatype)
            if size is None or type(offset) is not int or offset < 0 or offset + size > point_step or count != 1:
                raise ValueError("Unsupported XYZ layout")
            fields[name] = (offset, "f" if datatype == 7 else "d")
    if set(fields) != {"x", "y", "z"}:
        raise ValueError("Point cloud does not contain scalar floating-point XYZ")
    endian = ">" if message.is_bigendian else "<"
    stride = max(1, math.ceil(total / max_points))
    points = []
    for index in range(0, total, stride):
        base = (index // width) * row_step + (index % width) * point_step
        point = [struct.unpack_from(endian + fields[name][1], data, base + fields[name][0])[0]
                 for name in ("x", "y", "z")]
        if all(math.isfinite(value) and abs(value) <= 1000 for value in point):
            points.append([round(value, 4) for value in point])
    frame_id = str(getattr(getattr(message, "header", None), "frame_id", ""))
    if len(frame_id) > 128 or any(ord(char) < 32 for char in frame_id):
        raise ValueError("Invalid point-cloud frame identifier")
    return {"points": points, "total_points": total, "sampled_points": len(points),
            "frame_id": frame_id, "units": "m", "frame_transform_applied": False,
            "downsample_stride": stride}


def _jpeg(image):
    import cv2
    height, width = image.shape[:2]
    if not 1 <= height <= 8192 or not 1 <= width <= 8192 or height * width > 16_000_000:
        raise ValueError("Camera image dimensions exceed limits")
    scale = min(1.0, 640 / width, 480 / height)
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok or not 0 < len(encoded) <= MAX_JPEG_BYTES:
        raise ValueError("Encoded camera frame exceeds limits")
    return {"jpeg_b64": base64.b64encode(bytes(encoded)).decode("ascii"),
            "width": int(image.shape[1]), "height": int(image.shape[0])}


def mock_packet(sequence):
    """Local display fixture, never a mock DDS publisher or camera capture."""
    import cv2
    import numpy as np
    image = np.full((240, 400, 3), (32, 37, 43), dtype=np.uint8)
    cv2.putText(image, "MOCK SENSOR FIXTURE", (24, 100), cv2.FONT_HERSHEY_SIMPLEX, .7, (220, 220, 220), 2)
    cv2.putText(image, "NO ROBOT CONNECTION", (24, 145), cv2.FONT_HERSHEY_SIMPLEX, .6, (70, 195, 245), 2)
    now = time.monotonic()
    points = [[round(2 * math.cos(i * math.pi / 32), 3), round(2 * math.sin(i * math.pi / 32), 3), .3]
              for i in range(64)]
    return {"type": "sensor_frame", "version": VERSION, "source": "mock_fixture", "sequence": sequence,
            "at_monotonic": now, "read_only": True, "motion_commands_sent": False,
            "camera": {"state": "mock", "captured_at": now, "error": None, **_jpeg(image)},
            "lidar": {"state": "mock", "received_at": now, "points": points, "total_points": 64,
                      "sampled_points": 64, "frame_id": "mock_sensor", "units": "m",
                      "frame_transform_applied": False, "topic": None, "topic_verified": False, "error": None}}


class LiveSensors:
    def __init__(self, config, trace_path, quit_event):
        # No other client classes or command topics are imported in this worker.
        import unitree_sdk2py.core.channel as channel
        from unitree_sdk2py.go2.video.video_client import VideoClient
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        xml = ET.fromstring(channel.ChannelConfigHasInterface)
        interface = xml.find(".//NetworkInterface")
        for key in ("name", "address", "autodetermine"):
            interface.attrib.pop(key, None)
        interface.set("address", config["interface_address"])
        xml.find(".//OutputFile").text = str(trace_path.resolve())
        channel.ChannelConfigHasInterface = ET.tostring(xml, encoding="us-ascii", xml_declaration=False).decode("ascii")
        channel.ChannelFactoryInitialize(0, "explicit-sensor-local-address")
        self.video = VideoClient()
        self.video.SetTimeout(1.0)
        self.video.Init()
        original = self.video._CallBinaryBase
        def image_get_only(api_id, parameter, priority, lease_id):
            if api_id != 1001 or parameter != [] or lease_id != 0:
                raise RuntimeError("Sensor worker only allows the image GET API")
            return original(api_id, parameter, priority, lease_id)
        self.video._CallBinaryBase = image_get_only
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self.camera = {"state": "starting", "captured_at": None, "jpeg_b64": None, "width": 0, "height": 0, "error": None}
        self.lidar = {"state": "waiting" if config["lidar_topic"] else "unavailable", "received_at": None,
                      "points": [], "total_points": 0, "sampled_points": 0, "frame_id": "", "units": "m",
                      "frame_transform_applied": False, "topic": config["lidar_topic"], "topic_verified": False,
                      "error": None if config["lidar_topic"] else "lidar_subscription_disabled"}
        self.subscriber = None
        if config["lidar_topic"]:
            try:
                self.subscriber = channel.ChannelSubscriber(config["lidar_topic"], PointCloud2_)
                self.subscriber.Init(self._on_cloud, 1)
            except Exception as error:
                self.lidar.update(state="unavailable", error="subscription_failed:" + type(error).__name__)
        quit_event.wait(6.0)  # Discovery wait; not a service-availability claim.

    def _on_cloud(self, message):
        try:
            decoded = decode_pointcloud(message)
            now = time.monotonic()
            with self._lock:
                self.lidar.update(decoded, state="live", received_at=now, topic_verified=True, error=None)
        except Exception as error:
            with self._lock:
                self.lidar.update(state="unavailable", points=[], received_at=None,
                                  error="invalid_cloud:" + type(error).__name__)

    def packet(self, sequence):
        from g1_camera_check import decode_payload
        try:
            code, payload = self.video.GetImageSample()
            _, image = decode_payload(code, payload)
            self.camera = {"state": "live", "captured_at": time.monotonic(), "error": None, **_jpeg(image)}
        except Exception as error:
            self.camera.update(state="unavailable", jpeg_b64=None, error=str(error)[:240])
        now = time.monotonic()
        with self._lock:
            lidar = deepcopy(self.lidar)
        if lidar["received_at"] is not None and now - lidar["received_at"] > STALE_SECONDS:
            lidar.update(state="stale", error="point_cloud_sample_is_stale")
        elif lidar["state"] == "waiting" and now - self._started_at > 8:
            lidar.update(state="unavailable", error="no_sample_received; topic_or_service_not_verified")
        return {"type": "sensor_frame", "version": VERSION, "source": "live_sdk", "sequence": sequence,
                "at_monotonic": now, "read_only": True, "motion_commands_sent": False,
                "camera": deepcopy(self.camera), "lidar": lidar}

    def close(self):
        if self.subscriber is not None:
            self.subscriber.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--interface-address")
    parser.add_argument("--fps", type=float, default=3)
    parser.add_argument("--lidar-topic", default=DEFAULT_LIDAR_TOPIC)
    parser.add_argument("--disable-lidar", action="store_true")
    parser.add_argument("--trace-path", type=Path, default=Path(__file__).resolve().parent / "runs/sensors/dds.log")
    args = parser.parse_args()
    try:
        config = validate_sensor_config(args.mode, args.interface_address, args.fps, None if args.disable_lidar else args.lidar_topic)
    except ValueError as error:
        parser.error(str(error))
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    output, quit_event = sys.stdout, threading.Event()
    def send(packet):
        line = json.dumps(packet, ensure_ascii=False, allow_nan=False)
        if len(line.encode("utf-8")) > MAX_LINE_BYTES:
            raise ValueError("Sensor packet exceeds IPC limit")
        output.write(line + "\n")
        output.flush()
    def control():
        while not quit_event.is_set():
            line = sys.stdin.buffer.readline(4097)
            if not line:
                quit_event.set()
                return
            try:
                if len(line) > 4096 or json.loads(line) != {"action": "stop"}:
                    raise ValueError("Only local stop control is supported")
            except Exception:
                quit_event.set()
                return
            quit_event.set()
    threading.Thread(target=control, name="sensor-stop-input", daemon=True).start()
    sensors = None
    try:
        if config["mode"] == "mock":
            def no_network(event, args):
                if event in {"socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"}:
                    raise RuntimeError("Mock sensor worker forbids network use")
            sys.addaudithook(no_network)
        elif not quit_event.is_set():
            args.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with redirect_stdout(sys.stderr):
                sensors = LiveSensors(config, args.trace_path, quit_event)
        send({"type": "ready", "version": VERSION, "source": "mock_fixture" if config["mode"] == "mock" else "live_sdk",
              "read_only": True, "motion_commands_sent": False, "sensor_streams_verified": False})
        sequence = 0
        while not quit_event.is_set():
            start = time.monotonic()
            sequence += 1
            with redirect_stdout(sys.stderr):
                packet = mock_packet(sequence) if sensors is None else sensors.packet(sequence)
            if sensors is None and config["lidar_topic"] is None:
                packet["lidar"].update(state="unavailable", received_at=None, points=[], total_points=0,
                                       sampled_points=0, error="lidar_subscription_disabled")
            send(packet)
            quit_event.wait(max(0, 1 / config["fps"] - (time.monotonic() - start)))
        return 0
    except Exception as error:
        send({"type": "fatal", "version": VERSION, "message": str(error)[:300], "read_only": True, "motion_commands_sent": False})
        return 1
    finally:
        if sensors is not None:
            with redirect_stdout(sys.stderr):
                sensors.close()


if __name__ == "__main__":
    raise SystemExit(main())
