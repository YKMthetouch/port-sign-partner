"""Nonblocking one-request-at-a-time client for the local JSONL SDK worker."""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from robot_bridge import MAX_LINE, VERSION, normalize_interface_address, validate_request


class BridgeClient:
    def __init__(self, python_executable, *, mode="mock", interface=None, interface_address=None,
                 dds_trace_path=None, mock_fault="none", script_path=None, speaker_id=1, audio_dir=None,
                 audio_only=False, require_builtin_actions=False):
        if mode not in ("mock", "live"):
            raise ValueError("unsupported mode")
        if interface is not None and not isinstance(interface, str):
            raise ValueError("interface must be a name")
        interface_address = normalize_interface_address(interface_address)
        if mode == "live" and not ((interface and interface.strip()) or interface_address):
            raise ValueError("live mode requires an explicit interface or interface_address")
        self.python_executable = str(python_executable)
        self.mode, self.interface, self.mock_fault = mode, interface, mock_fault
        self.interface_address, self.dds_trace_path = interface_address, dds_trace_path
        self.script_path = Path(script_path or Path(__file__).with_name("robot_bridge.py"))
        self.speaker_id, self.audio_dir = speaker_id, audio_dir
        self.audio_only=bool(audio_only)
        self.require_builtin_actions=bool(require_builtin_actions)
        self._lock = threading.RLock()
        self._ready_event = threading.Event()
        self._process = None
        self._threads = []
        self._outgoing = queue.Queue(maxsize=1)
        self._incoming = queue.Queue(maxsize=128)
        self._ready = None
        self._pending = None
        self._last_error = None
        self._stderr = deque(maxlen=20)
        self._closing = False

    def start(self, timeout=None):
        # Live construction includes two SDK endpoints plus a six-second DDS
        # discovery window. A caller may still supply a shorter explicit limit.
        timeout = (15.0 if self.mode == "live" else 5.0) if timeout is None else timeout
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("startup timeout must be positive and finite")
        with self._lock:
            if self._process is not None:
                raise RuntimeError("BridgeClient can be started once; construct a new client for reconnect")
            command = [self.python_executable, "-u", str(self.script_path), "--mode", self.mode,
                       "--mock-fault", self.mock_fault, "--speaker-id", str(self.speaker_id)]
            if self.interface:
                command += ["--interface", self.interface]
            if self.interface_address:
                command += ["--interface-address", self.interface_address]
            if self.dds_trace_path is not None:
                command += ["--dds-trace-path", str(self.dds_trace_path)]
            if self.audio_dir is not None:
                command += ["--audio-dir", str(self.audio_dir)]
            if self.audio_only:command.append('--audio-only')
            if self.require_builtin_actions:command.append('--require-builtin-actions')
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=env, bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._threads = [threading.Thread(target=target, name=f"G1Bridge-{name}", daemon=True)
                             for name, target in (("stdout", self._read_stdout), ("stderr", self._read_stderr), ("writer", self._write))]
            for thread in self._threads:
                thread.start()
        self._ready_event.wait(timeout)
        with self._lock:
            ready = self._ready
            error = self._last_error
        if ready is None:
            self.close()
            raise RuntimeError(error or "SDK bridge startup timed out")
        return dict(ready)

    def _emit(self, value):
        try:
            self._incoming.put_nowait(value)
        except queue.Full:
            with self._lock:
                self._last_error = "bridge response queue overflow"

    def _fail(self, message):
        with self._lock:
            self._last_error = message
            pending, self._pending = self._pending, None
            self._ready = None
            self._ready_event.set()
            if pending is not None:
                self._emit({"type": "response", "version": VERSION,
                    **{k: pending[k] for k in ("session_id", "proposal_id", "request_id", "operation")},
                    "status": "error", "code": None, "source": "mock_sdk" if self.mode == "mock" else "live_sdk",
                    "api_called": self.mode == "live", "physical_motion_completed": False,
                    "execution_uncertain": self.mode == "live", "message": message})

    def _read_stdout(self):
        try:
            while True:
                line = self._process.stdout.readline(MAX_LINE + 1)
                if not line:
                    break
                if len(line) > MAX_LINE:
                    raise ValueError("SDK bridge response exceeds 64 KiB")
                value = json.loads(line.decode("utf-8"))
                if not isinstance(value, dict) or value.get("version") != VERSION:
                    raise ValueError("invalid SDK bridge response")
                if value.get("type") == "ready":
                    with self._lock:
                        if self._ready is not None or value.get("mode") != self.mode:
                            raise ValueError("unexpected SDK bridge ready packet")
                        self._ready = value
                        self._ready_event.set()
                elif value.get("type") == "fatal":
                    self._fail(value.get("message", "SDK bridge fatal error"))
                elif value.get("type") == "response":
                    with self._lock:
                        pending = self._pending
                        if pending is not None and all(value.get(k) == pending.get(k) for k in ("session_id", "proposal_id", "request_id", "operation")):
                            self._pending = None
                    self._emit(value)
                else:
                    raise ValueError("unknown SDK bridge packet type")
        except (OSError, ValueError) as error:
            self._fail(str(error))
        finally:
            if not self._closing:
                self._fail("SDK bridge closed unexpectedly")

    def _read_stderr(self):
        try:
            for line in iter(self._process.stderr.readline, b""):
                self._stderr.append(line.decode("utf-8", errors="replace").strip()[-1000:])
        except (OSError, ValueError):
            pass

    def _write(self):
        while not self._closing:
            try:
                data = self._outgoing.get(timeout=.1)
            except queue.Empty:
                continue
            if data is None or self._closing:
                return
            try:
                self._process.stdin.write(data)
                self._process.stdin.flush()
            except (OSError, ValueError) as error:
                self._fail("SDK bridge write failed: " + str(error))
                return

    def submit(self, request):
        validate_request(request)
        data = (json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if len(data) > MAX_LINE:
            raise ValueError("request exceeds 64 KiB")
        with self._lock:
            if self._closing or self._ready is None or self._process.poll() is not None:
                raise RuntimeError("SDK bridge is not ready")
            if self._pending is not None:
                raise RuntimeError("SDK bridge already has an in-flight request")
            self._pending = json.loads(data)
            try:
                self._outgoing.put_nowait(data)
            except queue.Full:
                self._pending = None
                raise RuntimeError("SDK bridge writer is busy")

    def poll(self):
        values = []
        while True:
            try:
                values.append(self._incoming.get_nowait())
            except queue.Empty:
                return values

    def snapshot(self):
        with self._lock:
            alive = self._process is not None and self._process.poll() is None
            return {"ready": self._ready is not None and alive and not self._closing,
                    "mode": self.mode, "source": "mock_sdk" if self.mode == "mock" else "live_sdk",
                    "alive": alive, "busy": self._pending is not None,
                    "pending_request_id": self._pending["request_id"] if self._pending else None,
                    "ready_details": dict(self._ready) if self._ready else None,
                    "last_error": self._last_error, "stderr_tail": list(self._stderr)}

    def close(self, timeout=2.0):
        deadline = time.monotonic() + max(.1, timeout)
        with self._lock:
            self._closing = True
            self._ready = None
            self._pending = None
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=max(.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
        for thread in self._threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        if process is not None:
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.close()
