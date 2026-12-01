"""Local gesture dashboard; the default SDK worker never connects to a robot.

Run with gesture_lab's Python. Camera capture starts only on an explicit UI
action. Live transport requires --mode live and an explicit local interface;
offline tests never select it. The HTTP server only binds to loopback.
"""
from __future__ import annotations

import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import threading
from urllib.parse import urlsplit
import webbrowser

from signal_catalog import AUDIO_CLIPS, PERSONAS, VOICES, SPEECH_RATES, DEFAULT_VOICE
from speech_input import MAX_TRANSCRIBE_BODY
from command_audio import COMMAND_AUDIO_CLIPS
from motion_training_status import read_training_status

ROOT = Path(__file__).resolve().parent
MAX_BODY = 16 * 1024
CLIPS = set(AUDIO_CLIPS) | {f"{name}_{phase}" for name in ("call", "hold", "done") for phase in ("echo", "confirmed")}
CAMERA_GUIDANCE_CLIPS = {"camera_wait_neutral", "camera_ready", "camera_next_neutral", "camera_tracking_lost"}


class DeskServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, runtime, port=8765):
        from motion_library import MotionLibrary
        self.motion_library = MotionLibrary()
        self.runtime = runtime
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), DeskHandler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.allowed_hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}


class DeskHandler(BaseHTTPRequestHandler):
    server_version = "G1Desk/1"

    def log_message(self, format, *args):
        # Camera/state polling would otherwise flood the terminal. Session
        # events are recorded separately without frames or private HTTP tokens.
        if args and str(args[1] if len(args) > 1 else "").startswith("5"):
            super().log_message(format, *args)

    def _reply(self, code, body=b"", content_type="application/json; charset=utf-8"):
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # A timed-out/closed browser may disconnect during headers or body.
            # End this connection here; do_GET/do_POST must not retry with 503.
            self.close_connection = True

    def _json(self, code, value):
        self._reply(code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def _local_request(self):
        if self.headers.get("Host") not in self.server.allowed_hosts:
            self._json(403, {"error": "このアプリはPC内のアドレスから利用してください。"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + host for host in self.server.allowed_hosts}:
            self._json(403, {"error": "別のページからの操作は受け付けません。"})
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._json(403, {"error": "別サイトからのアクセスは受け付けません。"})
            return False
        return True

    def do_GET(self):
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        try:
            if path == "/api/state":
                if hasattr(self.server.runtime, "view_heartbeat"):
                    self.server.runtime.view_heartbeat()
                self._json(200, self.server.runtime.snapshot())
            elif path == "/api/motions":
                self._json(200, self.server.motion_library.catalog())
            elif path == "/api/motion-training":
                profile=getattr(self.server.runtime,'arm_profile',None)
                self._json(200, read_training_status(profile=profile) if type(profile) is str else read_training_status())
            elif path.startswith("/api/motions/"):
                try:
                    suffix = path[len("/api/motions/"):]
                    value = (self.server.motion_library.kinematics(suffix[:-len("/kinematics")])
                             if suffix.endswith("/kinematics") else self.server.motion_library.load(suffix))
                    self._json(200, value)
                except KeyError:
                    self._json(404, {"error": "該当するモーションはありません。"})
                except (ValueError, EOFError) as error:
                    self._json(409, {"error": str(error)})
            elif path == "/api/frame.jpg":
                frame = self.server.runtime.frame()
                self._reply(200 if frame else 204, frame or b"", "image/jpeg")
            elif path == "/api/sensors/state":
                self._json(200, self.server.runtime.sensor_snapshot())
            elif path == "/api/sensors/frame.jpg":
                frame = self.server.runtime.sensor_frame()
                self._reply(200 if frame else 204, frame or b"", "image/jpeg")
            elif path in ("/", "/index.html", "/app.js", "/style.css"):
                name = "index.html" if path in ("/", "/index.html") else path[1:]
                data = (ROOT / "web" / name).read_bytes()
                if name == "index.html":
                    data = data.replace(b"__DESK_TOKEN__", self.server.token.encode("ascii"))
                content_type = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}[name]
                self._reply(200, data, content_type)
            elif path.startswith("/audio/") and path.endswith(".wav") and path[7:-4] in CLIPS:
                self._reply(200, (ROOT / "assets/audio" / (path[7:-4] + ".wav")).read_bytes(), "audio/wav")
            elif path.startswith("/command-audio/") and path.endswith(".wav") and path[15:-4] in COMMAND_AUDIO_CLIPS:
                self._reply(200, (ROOT / "assets/audio" / (path[15:-4] + ".wav")).read_bytes(), "audio/wav")
            elif path.startswith("/camera-guidance/") and path.endswith(".wav") and path[17:-4] in CAMERA_GUIDANCE_CLIPS:
                self._reply(200, (ROOT / "assets/camera_guidance" / (path[17:-4] + ".wav")).read_bytes(), "audio/wav")
            elif path == "/favicon.ico":
                self._reply(204)
            else:
                self._json(404, {"error": "見つかりません。"})
        except (ValueError, OSError, RuntimeError) as exc:
            self._json(503, {"error": str(exc)})

    def do_POST(self):
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        if path not in ("/api/action", "/api/transcribe"):
            self._json(404, {"error": "見つかりません。"})
            return
        token = self.headers.get("X-Desk-Token", "")
        if not secrets.compare_digest(token, self.server.token):
            self._json(403, {"error": "画面を開き直してください。操作トークンが一致しません。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= (MAX_TRANSCRIBE_BODY if path == "/api/transcribe" else MAX_BODY):
                self._json(413, {"error": "操作データが大きすぎるか、空です。"})
                return
            if self.headers.get_content_type() != "application/json":
                self._json(415, {"error": "JSONの操作だけを受け付けます。"})
                return
            self.connection.settimeout(3)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete request body")
            def invalid_constant(value):
                raise ValueError("Non-finite JSON value: " + value)
            payload = json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
            if not isinstance(payload, dict):
                raise ValueError("操作はJSONオブジェクトで指定してください。")
            if hasattr(self.server.runtime, "view_heartbeat"):
                self.server.runtime.view_heartbeat()
            self._json(200, self.server.runtime.transcribe(payload) if path == "/api/transcribe" else self.server.runtime.action(payload))
        except (ValueError, UnicodeError) as exc:
            self._json(409, {"error": str(exc)})
        except (OSError, RuntimeError) as exc:
            self._json(503, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--interface", help="Required only for explicit live mode; never guessed")
    parser.add_argument("--interface-address", help="Local PC IPv4; recommended on Windows (e.g. 192.168.123.99)")
    parser.add_argument("--sdk-python", type=Path)
    parser.add_argument("--persona", choices=tuple(PERSONAS), default="standard")
    parser.add_argument("--voice", choices=tuple(VOICES), default=DEFAULT_VOICE)
    parser.add_argument("--speech-rate", choices=tuple(SPEECH_RATES), default="normal")
    parser.add_argument("--confirmation-mode", choices=("manual", "handsign"), default="manual",
                        help="handsign: repeat the sign aloud, then respond without per-motion buttons")
    parser.add_argument("--mock-fault", choices=("none", "timeout", "send_error", "arm_error", "speech_error"), default="none")
    parser.add_argument("--open", action="store_true", help="Open the local dashboard in the default browser")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be 0..65535")
    if args.mode == "live" and not (args.interface or args.interface_address):
        parser.error("--mode live requires --interface-address or --interface")
    if args.mode == "mock" and (args.interface or args.interface_address):
        parser.error("Interface options are only used in live mode")
    # Reopening the desktop shortcut should show the existing mock app instead
    # of creating a second SDK worker and failing because the port is occupied.
    if args.open and args.mode == "mock" and args.port:
        connection = HTTPConnection("127.0.0.1", args.port, timeout=.7)
        try:
            connection.request("GET", "/api/state")
            response = connection.getresponse()
            if response.status == 200 and response.getheader("Server", "").startswith("G1Desk/1"):
                state = json.loads(response.read(262144))
                if (state.get("desk", {}).get("mode") == "mock"
                        and state.get("confirmation_mode", "manual") == args.confirmation_mode):
                    webbrowser.open(f"http://127.0.0.1:{args.port}" + ("/#input-title" if args.confirmation_mode == "handsign" else ""))
                    return
        except (OSError, ValueError):
            pass
        finally:
            connection.close()
    from desk_runtime import DeskRuntime
    runtime = DeskRuntime(mode=args.mode, interface=args.interface,
        interface_address=args.interface_address, persona=args.persona,
        voice=args.voice, speech_rate=args.speech_rate,
        confirmation_mode=args.confirmation_mode,
        sdk_python=args.sdk_python, mock_fault=args.mock_fault, run_dir=args.run_dir)
    server = None
    try:
        try:
            server = DeskServer(runtime, args.port)
        except OSError as error:
            raise SystemExit(f"ポート {args.port} を開けません。既に起動している画面を開くか、--port 8766 など別ポートを指定してください。 ({error})") from error
        print(json.dumps({"url": server.origin, "mode": args.mode,
                          "robot_commands_sent": False if args.mode == "mock" else "not_assessed",
                          "note": "Ctrl+C stops the app; this is not a robot emergency stop."}), flush=True)
        if args.open:
            webbrowser.open(server.origin + ("/#input-title" if args.confirmation_mode == "handsign" else ""))
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        runtime.close()


if __name__ == "__main__":
    main()
