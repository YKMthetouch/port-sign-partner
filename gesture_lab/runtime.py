"""Local CPU inference helpers. This module contains no robot transport."""

from pathlib import Path
import ctypes
import os

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent


def make_landmarker(variant="lite", video=False):
    if variant not in {"lite", "full"}:
        raise ValueError("Model must be lite or full")
    path = ROOT / "models" / f"pose_landmarker_{variant}.task"
    if not path.is_file():
        raise FileNotFoundError(f"Model is missing: {path}; see models/manifest.json")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=(mp.tasks.vision.RunningMode.VIDEO if video
                      else mp.tasks.vision.RunningMode.IMAGE),
        num_poses=2,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def prepare_image(frame, max_width=640):
    if frame is None or frame.size == 0:
        raise ValueError("Image is empty")
    if frame.shape[1] > max_width:
        height = round(frame.shape[0] * max_width / frame.shape[1])
        frame = cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frame, mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def memory_mib():
    """Windows process working set, including native inference allocations."""
    if os.name != "nt":
        return {}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong
    ]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return {}
    return {
        "working_set_mib": round(counters.WorkingSetSize / 2**20, 1),
        "peak_working_set_mib": round(counters.PeakWorkingSetSize / 2**20, 1),
    }

