"""Offline gesture preview. There is no G1 connection or robot SDK import."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

from gesture_core import GestureGate
from feedback import SimFeedbackAdapter, dispatch_gate_event
from vision import classify_pose, UPPER_BODY_CONNECTIONS

ROOT = Path(__file__).resolve().parent
PREVIEW_ACTIONS = {"CALL": "high wave", "HOLD": "reject", "DONE": "clap"}


def describe_event(event):
    result = dict(event)
    result["robot_connected"] = False
    if event["kind"] == "proposal":
        result["preview_action"] = PREVIEW_ACTIONS[event["signal"]]
        result["message"] = f"Read {event['signal']}. Confirm with Y or reject with N."
    return result


def dispatch_event(event, feedback, gate):
    """Describe an application event and feed the local simulated responder."""
    result = describe_event(event)
    result.update(dispatch_gate_event(gate, feedback, event))
    return result


def simulate():
    """Exercise decision logic with synthetic labels, without camera or model."""
    gate = GestureGate()
    feedback = SimFeedbackAdapter()
    events = []

    def observe(label, confidence, now):
        events.extend(dispatch_event(event, feedback, gate) for event in gate.update(label, confidence, now))

    def respond(accepted, now):
        events.extend(dispatch_event(event, feedback, gate) for event in gate.respond(accepted, now))

    observe("UNKNOWN", 0.95, 0.0)
    observe("CALL", 0.95, 1.0)
    observe("CALL", 0.95, 1.7)
    respond(True, 1.8)
    observe("CALL", 0.95, 2.2)
    observe("UNKNOWN", 0.95, 3.0)
    observe("HOLD", 0.95, 4.0)
    observe("HOLD", 0.95, 4.7)
    respond(False, 4.8)
    observe("UNKNOWN", 0.95, 5.0)
    observe("DONE", 0.95, 6.0)
    observe("DONE", 0.95, 6.7)
    observe("UNKNOWN", 0.0, 6.9)
    respond(True, 7.0)
    observe("UNKNOWN", 0.95, 8.0)
    observe("DONE", 0.95, 9.0)
    observe("DONE", 0.95, 9.7)
    observe("DONE", 0.95, 15.0)
    report = {"source": "synthetic labels, not camera recognition", "events": events,
              "final_state": gate.snapshot(), "feedback_state": feedback.snapshot(),
              "robot_connected": False, "physical_motion_completed": False}
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs/simulation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def classify_result(result):
    if len(result.pose_landmarks) != 1:
        return "UNKNOWN", 0.0
    return classify_pose(result.pose_landmarks[0])


def drain_keys(cv2):
    """Discard keys queued before the displayed proposal transition."""
    quit_requested = False
    for _ in range(256):
        value = cv2.pollKey()
        if value < 0:
            return quit_requested, True
        quit_requested |= (value & 0xFF) in (27, ord("q"), ord("Q"))
    return quit_requested, False


def render(frame, result, label, confidence, snapshot, last_event, inference_ms, mirror=False, feedback_snapshot=None):
    import cv2
    import numpy as np

    display = frame.copy()
    height, width = display.shape[:2]
    for pose in result.pose_landmarks:
        for start, end in UPPER_BODY_CONNECTIONS:
            a, b = pose[start], pose[end]
            if min(a.visibility or 0, b.visibility or 0) < 0.6:
                continue
            if not all(0 <= value <= 1 for value in (a.x, a.y, b.x, b.y)):
                continue
            p1, p2 = (int(a.x * width), int(a.y * height)), (int(b.x * width), int(b.y * height))
            cv2.line(display, p1, p2, (80, 220, 160), 2, cv2.LINE_AA)
            cv2.circle(display, p1, 4, (245, 245, 245), -1)
    if mirror:
        display = cv2.flip(display, 1)
    canvas = np.full((height + 252, max(width, 640), 3), (24, 24, 24), dtype=np.uint8)
    canvas[64:64 + height, :width] = display
    cv2.putText(canvas, "G1 GESTURE LAB | PC-only preview", (18, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    lines = [
        f"Signal: {label}  |  landmark confidence: {confidence:.2f}  |  {inference_ms:.1f} ms",
        f"State: {snapshot['state']}  |  pending: {snapshot['pending'] or '-'}",
        f"Last: {last_event}",
        f"Sim feedback: {(feedback_snapshot or {}).get('state', 'idle')} | G1: disconnected",
        "Y: confirm   N: reject   Q/Esc: quit   |   Lower both arms to reset",
        "Demo signs only. No robot commands. No video recording or upload.",
    ]
    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (12, height + 88 + index * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def run_image(path, variant, preview_path):
    import cv2
    from runtime import make_landmarker, prepare_image

    frame, image = prepare_image(cv2.imread(str(path)))
    with make_landmarker(variant) as model:
        started = time.perf_counter()
        result = model.detect(image)
        elapsed_ms = (time.perf_counter() - started) * 1000
    label, confidence = classify_result(result)
    gate = GestureGate()
    events = gate.update(label, confidence, 0.0)
    if preview_path:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        canvas = render(frame, result, label, confidence, gate.snapshot(), "single image", elapsed_ms)
        if not cv2.imwrite(str(preview_path), canvas):
            raise OSError(f"Could not write preview: {preview_path}")
    print(json.dumps({"people": len(result.pose_landmarks), "signal": label,
                      "confidence": confidence, "inference_ms": round(elapsed_ms, 2),
                      "events": events, "robot_connected": False}, indent=2))


def run_camera(index, variant, mirror):
    import cv2
    from runtime import make_landmarker, prepare_image

    gate = GestureGate()
    feedback = SimFeedbackAdapter()
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Close other camera apps, check Windows camera permissions, or try --camera 1.")
    try:
        (ROOT / "runs").mkdir(exist_ok=True)
        log_path = ROOT / "runs" / ("events-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        last_event = "Waiting for one person with shoulders, hips and wrists visible"
        start = time.monotonic()
        last_timestamp = -1
        last_observation = None
        keyboard_ready = True
        window = "G1 Gesture Lab"
        with log_path.open("w", encoding="utf-8") as log:
            def record_event(event):
                enriched = dispatch_event(event, feedback, gate)
                line = json.dumps(enriched)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)

            try:
                with make_landmarker(variant, video=True) as model:
                    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
                    while True:
                        ok, raw = cap.read()
                        if not ok:
                            raise RuntimeError("Camera frame could not be read; preview stopped.")
                        frame, image = prepare_image(raw)
                        timestamp = max(last_timestamp + 1, int((time.monotonic() - start) * 1000))
                        last_timestamp = timestamp
                        before = time.perf_counter()
                        result = model.detect_for_video(image, timestamp)
                        inference_ms = (time.perf_counter() - before) * 1000
                        label, confidence = classify_result(result)
                        now = time.monotonic() - start
                        events = []
                        if last_observation is not None and now - last_observation > 0.5:
                            events.extend(gate.update("UNKNOWN", 0.0, now))
                        last_observation = now
                        events.extend(gate.update(label, confidence, now))
                        # Persist state transitions before any UI operation can fail.
                        for event in events:
                            record_event(event)
                            last_event = f"{event['kind']}: {event['signal']}"
                        cv2.imshow(window, render(frame, result, label, confidence,
                                                  gate.snapshot(), last_event, inference_ms, mirror,
                                                  feedback_snapshot=feedback.snapshot()))
                        quit_requested = False
                        if events or not keyboard_ready:
                            quit_requested, keyboard_ready = drain_keys(cv2)
                        key = cv2.waitKey(1) & 0xFF
                        stop_requested = quit_requested or key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                        # Do not apply a queued key on a frame that creates/cancels a proposal.
                        if not stop_requested and keyboard_ready and not events and key in (ord("y"), ord("Y"), ord("n"), ord("N")):
                            responses = gate.respond(key in (ord("y"), ord("Y")), time.monotonic() - start)
                            for event in responses:
                                record_event(event)
                                last_event = f"{event['kind']}: {event['signal']}"
                            if responses:
                                quit_requested, keyboard_ready = drain_keys(cv2)
                        if stop_requested or quit_requested:
                            for event in gate.cancel(time.monotonic() - start, reason="app_closed"):
                                record_event(event)
                                last_event = f"{event['kind']}: {event['signal']}"
                        if stop_requested or quit_requested:
                            break
            except BaseException as error:
                # Include Ctrl+C, retain the original exception, and cancel while
                # the log is still open. A resolved proposal emits no second cancel.
                try:
                    for event in gate.cancel(time.monotonic() - start, reason="app_error"):
                        record_event(event)
                except BaseException as cleanup_error:
                    error.add_note(f"Could not record shutdown cancellation: {cleanup_error!r}")
                raise
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"Event-only log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--simulate", action="store_true", help="Synthetic confirmation-flow demo; no camera")
    source.add_argument("--image", type=Path, help="Run local inference on a still image")
    source.add_argument("--camera", type=int, help="Open this local camera index")
    parser.add_argument("--model", choices=("lite", "full"), default="lite")
    parser.add_argument("--preview", type=Path, help="Save annotated preview for --image only")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored camera display")
    args = parser.parse_args()
    if args.preview and not args.image:
        parser.error("--preview requires --image")
    if args.simulate:
        simulate()
    elif args.image:
        run_image(args.image, args.model, args.preview)
    else:
        if args.camera < 0:
            parser.error("Camera index must be non-negative")
        run_camera(args.camera, args.model, not args.no_mirror)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Gesture Lab: {error}") from error

