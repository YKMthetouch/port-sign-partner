"""Bounded subprocess adapter for read-only G1 sensors; no SDK in the app.

The local fixture is unmistakably marked mock. Starting live capture requires
an explicit mode and local IPv4. Snapshots never refresh sensor timestamps.
"""
from __future__ import annotations

import base64
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import threading
import time

from g1_sensor_worker import (DEFAULT_LIDAR_TOPIC, MAX_DISPLAY_POINTS, MAX_JPEG_BYTES,
                              MAX_LINE_BYTES, STALE_SECONDS, validate_sensor_config)


ROOT = Path(__file__).resolve().parent
SDK_PYTHON = ROOT.parent / "humanoid_hackathon_env/.pixi/envs/default/python.exe"
SSH_PYTHON = ROOT.parent / "integrations/g1_sensor_ssh/.venv/Scripts/python.exe"


class G1SensorSource:
    def __init__(self, *, mode="mock", interface_address=None, sdk_python=None, fps=3,
                 lidar_topic=DEFAULT_LIDAR_TOPIC, trace_path=None, clock=time.monotonic,
                 transport="sdk", ssh_config_path=None, ssh_python=None):
        if transport not in ("sdk", "ssh"):
            raise ValueError("Sensor transport must be sdk or ssh")
        if transport == "ssh" and (mode != "live" or ssh_config_path is None):
            raise ValueError("SSH sensors require explicit live mode and config")
        self.config = validate_sensor_config(mode, interface_address, fps, lidar_topic)
        self.transport = transport
        self.ssh_config_path = Path(ssh_config_path).resolve() if ssh_config_path else None
        self.ssh_python = Path(ssh_python or SSH_PYTHON)
        if transport == "ssh":
            from g1_sensor_ssh_worker import load_config
            self.ssh_config = load_config(self.ssh_config_path)
            lidar_topic = self.ssh_config["lidar_topic"]
        self.sdk_python = Path(sdk_python or SDK_PYTHON)
        self.trace_path = Path(trace_path or ROOT / "runs/sensors/dds.log")
        self.clock = clock
        self._lock = threading.RLock()
        self._process = None
        self._threads = []
        self._stderr = deque(maxlen=20)
        self._frame = None
        self._state = {"running": False, "state": "stopped", "source": "mock_fixture" if mode == "mock" else "live_ssh" if transport == "ssh" else "live_sdk",
                       "transport": transport, "live_validation": "not_yet_verified_in_this_session",
                       "sequence": 0, "read_only": True, "motion_commands_sent": False,
                       "transport_ready": False, "error": None,
                       "camera": {"state": "stopped", "captured_at": None, "width": 0, "height": 0, "error": None},
                       "lidar": {"state": "stopped", "received_at": None, "points": [], "frame_id": "",
                                 "topic": lidar_topic, "topic_verified": False, "units": "m",
                                 "frame_transform_applied": False, "total_points": 0, "sampled_points": 0, "error": None}}

    def start(self):
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise RuntimeError("Sensor source is already running")
            if self.transport == "ssh":
                if not self.ssh_python.is_file():
                    raise ValueError("Isolated sensor SSH Python is unavailable")
                args = [str(self.ssh_python), "-u", str(ROOT / "g1_sensor_ssh_worker.py"),
                        "--mode", "live", "--config", str(self.ssh_config_path)]
            else:
                if not self.sdk_python.is_file():
                    raise ValueError("Sensor SDK Python is unavailable")
                args = [str(self.sdk_python), "-u", str(ROOT / "g1_sensor_worker.py"),
                        "--mode", self.config["mode"], "--fps", str(self.config["fps"])]
                if self.config["mode"] == "live":
                    args.extend(["--interface-address", self.config["interface_address"], "--trace-path", str(self.trace_path)])
                if self.config["lidar_topic"] is None:
                    args.append("--disable-lidar")
                else:
                    args.extend(["--lidar-topic", self.config["lidar_topic"]])
            self._frame = None
            self._state.update(running=True, state="starting", transport_ready=False, error=None, sequence=0)
            self._state["live_validation"] = "not_yet_verified_in_this_session"
            self._state["camera"].update(state="starting", captured_at=None, error=None)
            self._state["lidar"].update(state="waiting", received_at=None, points=[], topic_verified=False, error=None)
            self._process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), bufsize=0)
            self._threads = [threading.Thread(target=self._read_output, name="G1SensorOutput", daemon=True),
                             threading.Thread(target=self._read_errors, name="G1SensorErrors", daemon=True)]
            for thread in self._threads:
                thread.start()
        return self.snapshot()

    def _stamp(self, value):
        if value is None:
            return None
        if type(value) not in (int, float) or not math.isfinite(value) or value > self.clock() + .2:
            raise ValueError("Invalid sensor timestamp")
        return value

    def _accept_packet(self, packet):
        if not isinstance(packet, dict) or packet.get("version") != 1:
            raise ValueError("Unsupported sensor packet")
        if packet.get("read_only") is not True or packet.get("motion_commands_sent") is not False:
            raise ValueError("Sensor worker violated read-only contract")
        if packet.get("type") == "fatal":
            raise RuntimeError(str(packet.get("message", "Sensor worker failed"))[:300])
        if packet.get("source") != self._state["source"]:
            raise ValueError("Sensor source provenance mismatch")
        if packet.get("type") == "ready":
            with self._lock:
                self._state["transport_ready"] = True
                if self.transport == "ssh":
                    self._state["remote_uid"] = packet.get("remote_uid")
                    self._state["available_ros_setups"] = deepcopy(packet.get("available_ros_setups", []))
            return
        if packet.get("type") != "sensor_frame" or type(packet.get("sequence")) is not int or packet["sequence"] <= self._state["sequence"]:
            raise ValueError("Invalid or repeated sensor sequence")
        camera, lidar = packet.get("camera"), packet.get("lidar")
        if not isinstance(camera, dict) or not isinstance(lidar, dict):
            raise ValueError("Sensor streams must be separate objects")
        allowed = {"starting", "waiting", "live", "mock", "unavailable", "stale"}
        if camera.get("state") not in allowed or lidar.get("state") not in allowed:
            raise ValueError("Invalid sensor state")
        if self.config["mode"] == "mock" and (camera["state"] == "live" or lidar["state"] == "live"):
            raise ValueError("A fixture cannot claim to be a live sensor")
        if self.config["mode"] == "live" and (camera["state"] == "mock" or lidar["state"] == "mock"):
            raise ValueError("A live worker cannot substitute fixture data")
        camera = deepcopy(camera)
        camera["captured_at"] = self._stamp(camera.get("captured_at"))
        encoded = camera.pop("jpeg_b64", None)
        frame = None
        if encoded is not None:
            if not isinstance(encoded, str) or len(encoded) > (MAX_JPEG_BYTES + 2) // 3 * 4:
                raise ValueError("Encoded image exceeds limit")
            frame = base64.b64decode(encoded, validate=True)
            if not 4 < len(frame) <= MAX_JPEG_BYTES or not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
                raise ValueError("Invalid bounded JPEG frame")
            if (type(camera.get("width")) is not int or type(camera.get("height")) is not int
                    or not 1 <= camera["width"] <= 640 or not 1 <= camera["height"] <= 480
                    or camera["captured_at"] is None or camera["state"] not in ("live", "mock")):
                raise ValueError("Invalid camera metadata")
        elif camera["state"] in ("live", "mock"):
            raise ValueError("Live/mock image state requires an image payload")
        lidar = deepcopy(lidar)
        lidar["received_at"] = self._stamp(lidar.get("received_at"))
        points = lidar.get("points")
        if not isinstance(points, list) or len(points) > MAX_DISPLAY_POINTS:
            raise ValueError("Point display limit exceeded")
        for point in points:
            if not isinstance(point, list) or len(point) != 3 or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1000 for value in point):
                raise ValueError("Malformed XYZ display point")
        if lidar.get("units") != "m" or lidar.get("frame_transform_applied") is not False:
            raise ValueError("Point cloud must retain its documented raw sensor frame")
        if self.config["mode"] == "mock" and lidar.get("topic_verified") is not False:
            raise ValueError("A fixture does not verify a robot topic")
        with self._lock:
            self._frame = frame
            self._state.update(sequence=packet["sequence"], camera=camera, lidar=lidar,
                               state="streaming" if camera["state"] in ("live", "mock") or lidar["state"] in ("live", "mock") else "unavailable")
            if self.config["mode"] == "live" and (camera["state"] == "live" or lidar["state"] == "live"):
                self._state["live_validation"] = "received_live_samples_this_session_not_sensor_calibration"

    def _read_output(self):
        process = self._process
        try:
            while True:
                line = process.stdout.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
                if len(line) > MAX_LINE_BYTES:
                    raise ValueError("Sensor IPC record exceeds limit")
                self._accept_packet(json.loads(line.decode("utf-8")))
        except Exception as error:
            with self._lock:
                self._state.update(state="error", error=str(error)[:300])
                self._frame = None
            if process.poll() is None:
                process.terminate()
        finally:
            with self._lock:
                self._state["running"] = False
                if self._state["state"] not in ("error", "stopped"):
                    self._state["state"] = "disconnected"

    def _read_errors(self):
        process = self._process
        while True:
            line = process.stderr.readline(4097)
            if not line:
                break
            with self._lock:
                self._stderr.append(line.decode("utf-8", errors="replace").strip()[:300])

    def snapshot(self):
        with self._lock:
            state = deepcopy(self._state)
        now = self.clock()
        for name, stamp in (("camera", "captured_at"), ("lidar", "received_at")):
            stream = state[name]
            at = stream.get(stamp)
            age = None if at is None else max(0, now - at)
            stream["age_seconds"] = age
            stream["stale"] = (age is None or age > STALE_SECONDS or not state["running"]
                               or stream["state"] not in ("live", "mock"))
            if stream["stale"] and stream["state"] in ("live", "mock"):
                stream["state"] = "stale"
        state["worker_alive"] = bool(self._process and self._process.poll() is None)
        state["thread_alive"] = any(thread.is_alive() for thread in self._threads)
        return state

    def poll(self):
        return self.snapshot()

    def frame(self):
        state = self.snapshot()
        if state["camera"]["stale"] or state["camera"]["state"] not in ("live", "mock"):
            return None
        with self._lock:
            return self._frame

    def stop(self, timeout=2.0):
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Stop timeout must be positive and finite")
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.stdin.write(b'{"action":"stop"}\n')
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1)
        for thread in self._threads:
            thread.join(timeout=1)
        if process is not None:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        with self._lock:
            self._frame = None
            self._state.update(running=False, state="stopped", transport_ready=False)
        return self.snapshot()

    close = stop
