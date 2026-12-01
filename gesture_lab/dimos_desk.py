"""Run the existing hand-sign dashboard with a limited dimOS tool endpoint.

Default mode is SDK mock. No dimOS robot blueprint or low-level client is used.
This launcher does not install dimOS, launch an LLM, or start a camera.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import threading
import webbrowser

from desk import DeskServer
from desk_runtime import DeskRuntime
from dimos_adapter import DimosAdapter
from dimos_gateway import DIMOS_COMMIT, DimosGateway
from signal_catalog import PERSONAS, VOICES, SPEECH_RATES, DEFAULT_VOICE

ROOT = Path(__file__).resolve().parent


def write_connection(path, dashboard, gateway, mode):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": 1, "transport": "dimos-jsonrpc-http",
            "mcp_server_url": gateway.url, "dashboard_url": dashboard.origin,
            "mode": mode, "dimos_reference_commit": DIMOS_COMMIT,
            "tool_names": [tool["name"] for tool in gateway.adapter.tools()]}
    temporary = path.with_suffix(path.suffix + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mcp-port", type=int, default=8767)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--interface", help="Only for an explicit live run; never auto-detected")
    parser.add_argument("--interface-address", help="Local PC IPv4, e.g. 192.168.123.99")
    parser.add_argument("--persona", choices=tuple(PERSONAS), default="standard")
    parser.add_argument("--voice", choices=tuple(VOICES), default=DEFAULT_VOICE)
    parser.add_argument("--speech-rate", choices=tuple(SPEECH_RATES), default="normal")
    parser.add_argument("--confirmation-mode", choices=("manual", "handsign"), default="manual",
                        help="handsign: repeat the sign aloud, then respond without per-motion buttons")
    parser.add_argument("--sdk-python", type=Path)
    parser.add_argument('--motion-backend',choices=('builtin','learned_arm','registered'),default='builtin')
    parser.add_argument('--arm-profile',choices=('g1_29_arms14','g1_23_arms10'))
    parser.add_argument('--enable-arm-output',action='store_true',help='Explicit onsite session only; default is read-only in live mode')
    parser.add_argument('--enable-locomotion-output',action='store_true',help='Enable bounded language-only G1 movement; off by default')
    parser.add_argument('--learned-manifest',type=Path)
    parser.add_argument('--reference-labels',type=Path)
    parser.add_argument('--sensor-transport',choices=('ssh','sdk'),default='ssh')
    parser.add_argument('--sensor-ssh-config',type=Path)
    parser.add_argument("--connection-file", type=Path, default=ROOT / ".local/dimos_connection.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if any(not 0 <= port <= 65535 for port in (args.port, args.mcp_port)):
        parser.error("Ports must be between 0 and 65535")
    if args.mode == "live" and not (args.interface or args.interface_address):
        parser.error("Live mode requires --interface-address or --interface")
    if args.mode == "mock" and (args.interface or args.interface_address):
        parser.error("Interface options are used only for live mode")
    if args.mode=='live' and args.motion_backend=='learned_arm' and not args.arm_profile:
        parser.error('Live trained arms require the explicitly verified --arm-profile')
    runtime = DeskRuntime(mode=args.mode, interface=args.interface,
        interface_address=args.interface_address, persona=args.persona,
        voice=args.voice, speech_rate=args.speech_rate,
        confirmation_mode=args.confirmation_mode,
        sdk_python=args.sdk_python, run_dir=args.run_dir,
        motion_backend=args.motion_backend,arm_profile=args.arm_profile,
        enable_arm_output=args.enable_arm_output,learned_manifest=args.learned_manifest,
        reference_labels=args.reference_labels,sensor_transport=args.sensor_transport,
        sensor_ssh_config=args.sensor_ssh_config,enable_locomotion_output=args.enable_locomotion_output)
    dashboard = gateway = None
    threads = []
    quit_event = threading.Event()
    try:
        dashboard = DeskServer(runtime, args.port)
        gateway = DimosGateway(DimosAdapter(runtime), args.mcp_port)
        connection_file = write_connection(args.connection_file, dashboard, gateway, args.mode)
        for server, name in ((dashboard, "G1DeskHTTP"), (gateway, "G1DimosHTTP")):
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, name=name, daemon=True)
            thread.start()
            threads.append(thread)
        print(json.dumps({"dashboard_url": dashboard.origin, "mode": args.mode,
                          "confirmation_mode": args.confirmation_mode,
                          "connection_file": str(connection_file),
                          "tool_names": [tool["name"] for tool in gateway.adapter.tools()],
                          "dimos_runtime_started": False,
                          "note": "The private MCP URL is stored in the connection file, not printed."}), flush=True)
        if args.open:
            webbrowser.open(dashboard.origin + ("/#input-title" if args.confirmation_mode == "handsign" else ""))
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, lambda *_: quit_event.set())
        while not quit_event.wait(.2):
            pass
    except OSError as error:
        raise SystemExit(f"Could not start dashboard/tool endpoint. Close the previous dashboard or choose different ports. ({error})") from error
    finally:
        # shutdown() must only be called once serve_forever has actually started.
        for index, server in enumerate((dashboard, gateway)):
            if server is not None:
                if index < len(threads):
                    server.shutdown()
                server.server_close()
        for thread in threads:
            thread.join(3)
        runtime.close()


if __name__ == "__main__":
    main()
