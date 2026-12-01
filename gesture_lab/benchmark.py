"""Inference-only benchmark on a public static image, not camera accuracy."""

import argparse
import json
import statistics
import time

import cv2
import numpy as np

from runtime import ROOT, make_landmarker, memory_mib, prepare_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=40)
    args = parser.parse_args()
    if not 10 <= args.frames <= 1000:
        parser.error("--frames must be between 10 and 1000")
    frame, image = prepare_image(cv2.imread(str(ROOT / "assets/pose.jpg")))
    _, blank = prepare_image(np.zeros_like(frame))
    results = []
    for variant in ("lite", "full"):
        samples = []
        with make_landmarker(variant, video=True) as model:
            for index in range(args.frames + 5):
                start = time.perf_counter()
                detected = model.detect_for_video(image, index * 100)
                elapsed = (time.perf_counter() - start) * 1000
                if index >= 5:
                    samples.append(elapsed)
                if len(detected.pose_landmarks) != 1:
                    raise RuntimeError(f"{variant}: public fixture should contain one detected person")
            # A sustained empty scene must not retain a tracked person.
            for index in range(10):
                empty = model.detect_for_video(blank, (args.frames + 5 + index) * 100)
            if empty.pose_landmarks:
                raise RuntimeError(f"{variant}: pose remained on blank input")
            mean = statistics.mean(samples)
            results.append({
                "model": variant, "delegate": "CPU", "measured_frames": args.frames,
                "input_width": frame.shape[1], "input_height": frame.shape[0],
                "mean_ms": round(mean, 2), "median_ms": round(statistics.median(samples), 2),
                "p95_ms": round(sorted(samples)[int(0.95 * (len(samples) - 1))], 2),
                "inference_only_fps": round(1000 / mean, 1),
                "person_fixture_detected": True, "empty_scene_rejected": True,
                **memory_mib(),
            })
    report = {
        "method": "Same public still image repeated in VIDEO mode, 5 warmups, num_poses=2; excludes capture, conversion, display and gesture accuracy",
        "results": results,
    }
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs/benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

