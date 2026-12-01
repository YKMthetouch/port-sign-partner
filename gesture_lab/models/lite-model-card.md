---
license: apache-2.0
library_name: mediapipe
pipeline_tag: keypoint-detection
tags:
- mediapipe
- litert
- tflite
- keypoint-detection
- on-device
- android
- ios
- web
- python
- flutter
- pose-estimation
- blazepose
- ghum-3d
- fp16
- blazepose-lite
- arxiv:2006.10204
---

# MediaPipe Pose Landmarker (Lite)

Two-stage BlazePose GHUM 3D bundle (`pose_landmarker_lite.task`, 5.8 MB, FP16 weights) combining a full-body pose detector and the **Lite** 33-keypoint 3D pose landmark and segmentation network for the [MediaPipe Pose Landmarker (`PoseLandmarker`)](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) task across Android, iOS, Web, Python, and Flutter.

<div style="border: 1px solid rgba(59, 130, 246, 0.28); background-color: rgba(59, 130, 246, 0.06); border-radius: 8px; padding: 12px 16px; margin: 16px 0;">
  <p style="margin: 0 0 6px 0;"><strong>Documentation:</strong> <a href="https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker">MediaPipe Pose Landmarker Docs</a></p>
  <p style="margin: 0 0 6px 0;"><strong>Samples:</strong> <a href="https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/pose_landmarker/android">Android</a> · <a href="https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/pose_landmarker/ios">iOS</a> · <a href="https://colab.research.google.com/github/google-ai-edge/mediapipe-samples/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb">Python Colab</a> · <a href="https://github.com/google-ai-edge/mediapipe-samples-web/blob/main/src/tasks/pose-landmarker.ts">Web</a> · <a href="https://github.com/google/flutter-mediapipe/tree/main/samples/vision/pose_landmarker">Flutter</a></p>
  <p style="margin: 0;"><strong>Try live:</strong> <a href="https://google-ai-edge.github.io/mediapipe-samples-web/#/vision/pose_landmarker">Web Demo</a></p>
</div>

`pose_landmarker_lite.task` packages two FP16 `.tflite` sub-models:

1. **Pose detector (`pose_detector.tflite`):** Locates a person bounding box / alignment ROI from `[1, 224, 224, 3]` RGB input.
2. **Pose landmarks detector (`pose_landmarks_detector.tflite`):** Takes the `[1, 256, 256, 3]` RGB ROI crop and predicts 33 2D/3D normalized screen landmarks (`[1, 195]`, `39`-stride heatmap `[1, 64, 64, 39]`), 33 3D metric world landmarks (`[1, 117]`, derived using GHUM), pose presence (`[1, 1]`), and a `[1, 256, 256, 1]` foreground segmentation mask.

### 33 Pose Landmark Indices

| ID | Landmark | ID | Landmark | ID | Landmark |
|---:|---|---:|---|---:|---|
| `0` | `nose` | `11` | `left_shoulder` | `22` | `right_thumb` |
| `1` | `left_eye_inner` | `12` | `right_shoulder` | `23` | `left_hip` |
| `2` | `left_eye` | `13` | `left_elbow` | `24` | `right_hip` |
| `3` | `left_eye_outer` | `14` | `right_elbow` | `25` | `left_knee` |
| `4` | `right_eye_inner` | `15` | `left_wrist` | `26` | `right_knee` |
| `5` | `right_eye` | `16` | `right_wrist` | `27` | `left_ankle` |
| `6` | `right_eye_outer` | `17` | `left_pinky` | `28` | `right_ankle` |
| `7` | `left_ear` | `18` | `right_pinky` | `29` | `left_heel` |
| `8` | `right_ear` | `19` | `left_index` | `30` | `right_heel` |
| `9` | `mouth_left` | `20` | `right_index` | `31` | `left_foot_index` |
| `10` | `mouth_right` | `21` | `left_thumb` | `32` | `right_foot_index` |

## Files

| File | Precision | Size | SHA-256 |
|---|---|---:|---|
| [`pose_landmarker_lite.task`](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/blob/main/pose_landmarker_lite.task) | `float16` | 5.78 MB (5,777,746 B) | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` |

### Companion Files in Repo Root

| File | Role | Size | SHA-256 |
|---|---|---:|---|
| [`Model Card BlazePose GHUM 3D.pdf`](./Model%20Card%20BlazePose%20GHUM%203D.pdf) | Upstream Google model card (PDF) | 1.40 MB (1,398,977 B) | `e982460cedece5ad9a46aa8f13523328e9ab95d7d5b2b8c99b33f13f6a79ca86` |

### Download

```bash
pip install -U huggingface_hub
hf download litert-community/MediaPipe-PoseLandmarker-Lite pose_landmarker_lite.task --local-dir .
```

## Inputs, Outputs, and Model Specifications

### Bundle Contents (`pose_landmarker_lite.task`)

| Bundled Member | Uncompressed Size | SHA-256 (prefix) |
|---|---:|---|
| `pose_detector.tflite` | 2.96 MB (2,959,078 B) | `46837eb883e6ec75…` |
| `pose_landmarks_detector.tflite` | 2.82 MB (2,818,390 B) | `ad6cfd3c903eb31a…` |

### Sub-model `pose_detector.tflite`

- Embedded `TFLITE_METADATA`: name `Full Range Face Detection` · version `1` · author `MediaPipe`

| Direction | Tensor | Shape | Type | Notes |
|---|---|---|---|---|
| Input | `input_1` | `[1, 224, 224, 3]` | `float32` | image — Input image to be detected — Normalization: `mean=[127.5], std=[127.5]` |
| Output | `Identity` | `[1, 2254, 12]` | `float32` | raw boxes/keypoints — Undecoded face bboxes location and keypoints |
| Output | `Identity_1` | `[1, 2254, 1]` | `float32` | scores — Scores of the detected bboxes. |

### Sub-model `pose_landmarks_detector.tflite`

- Embedded `TFLITE_METADATA`: name `Pose Landmark` · version `1` · author `MediaPipe`

| Direction | Tensor | Shape | Type | Notes |
|---|---|---|---|---|
| Input | `input_1` | `[1, 256, 256, 3]` | `float32` | image — Input image to be landmarked — Normalization: `mean=[0.0], std=[255.0]` |
| Output | `Identity` | `[1, 195]` | `float32` | landmarks — Pose landmarks |
| Output | `Identity_1` | `[1, 1]` | `float32` | presence — Presence of pose. |
| Output | `Identity_2` | `[1, 256, 256, 1]` | `float32` | segmentation_mask — Segmentation mask for pose. |
| Output | `Identity_3` | `[1, 64, 64, 39]` | `float32` | heat_map — Heat map for pose. |
| Output | `Identity_4` | `[1, 117]` | `float32` | world_landmarks — World landmarks for pose. |

## Use with MediaPipe Tasks

### Python Quickstart

```bash
pip install -U mediapipe huggingface_hub
```

```python
import mediapipe as mp
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="litert-community/MediaPipe-PoseLandmarker-Lite",
    filename="pose_landmarker_lite.task",
)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=1,
    output_segmentation_masks=False,
)

with PoseLandmarker.create_from_options(options) as runner:
    mp_image = mp.Image.create_from_file("input.jpg")
    result = runner.detect(mp_image)
    for pose in result.pose_landmarks:
        print(f"Nose=({pose[0].x:.3f}, {pose[0].y:.3f}, vis={pose[0].visibility:.2f})")
```

### Cross-Platform Guides & Samples

- **Task overview & options:** [Pose Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- **Platform setup guides:** [Python](https://developers.google.com/edge/mediapipe/solutions/setup_python) · [Web / JavaScript](https://developers.google.com/edge/mediapipe/solutions/setup_web) · [Android (Kotlin / Java)](https://developers.google.com/edge/mediapipe/solutions/setup_android) · [iOS (Swift)](https://developers.google.com/edge/mediapipe/solutions/setup_ios) · [Flutter (Dart)](https://developers.google.com/edge/mediapipe/solutions/setup_flutter)
- **Runnable sample apps:** [Web Demo](https://google-ai-edge.github.io/mediapipe-samples-web/#/vision/pose_landmarker) · [Web Source](https://github.com/google-ai-edge/mediapipe-samples-web/blob/main/src/tasks/pose-landmarker.ts) · [Android](https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/pose_landmarker/android) · [iOS](https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/pose_landmarker/ios) · [Python Notebook](https://colab.research.google.com/github/google-ai-edge/mediapipe-samples/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb) · [Flutter](https://github.com/google/flutter-mediapipe/tree/main/samples/vision/pose_landmarker)

## Latency Benchmarks

The MediaPipe Pose Landmarker documentation does not list a Pixel 6 latency table. From the bundled `Model Card BlazePose GHUM 3D.pdf`, Pixel 3 throughput for the **Lite** model is **≈44 FPS (CPU XNNPACK) / ≈49 FPS (GPU)**.

## Intended Use, Limitations, and Fairness

Summarized from the bundled [`Model Card BlazePose GHUM 3D.pdf`](./Model%20Card%20BlazePose%20GHUM%203D.pdf) (Google, April 16, 2021):

- **Intended applications:** Real-time 3D full-body pose estimation for single-person fitness, repetition counting, angle/distance analysis, gesture recognition, and mobile AR.
- **Training data:** Real-world consented in-the-wild AR images (30K) and fitness pose datasets (85K) captured via back-facing smartphone cameras, plus synthetic 3D depth supervision via GHUM.
- **Out-of-scope uses:**
  - **Any form of surveillance or identity recognition is explicitly out of scope and not enabled by this technology.**
  - Human life-critical decisions or applications requiring metric-accurate Z depth (Z is predicted relative to mid-hip origin up to scale).
  - Multiple people in the same frame, individuals > 4 meters (14 ft) from the camera, or frames where the head is not visible.
- **Fairness evaluation (Lite model summary, PDJ / PCK@0.2 vs. 97.5% human inter-annotator baseline):**
  - **14 UN geographic subregions** (1,400 images, 100/region): avg **87.0% ± 2.0%** (range 83.2%–89.7%)
  - **6 Fitzpatrick skin-tone groups** (1,400 images): avg **86.2%** (range 80.5%–87.8%)
  - **Perceived gender** (43.5% Male / 56.5% Female): avg **87.6%** (86.0% Female / 89.1% Male)

## Provenance

Every model binary in this repository is byte-identical (unmodified weights, metadata, and `.task` bundle archive bytes) to the official artifact served by Google from `storage.googleapis.com/mediapipe-models`.

| Repo File | Upstream URL | GCS Generation | Upstream `Last-Modified` | Pinned Bucket Version |
|---|---|---|---|---|
| `pose_landmarker_lite.task` | [`pose_landmarker_lite.task`](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task) | `1682624738331272` | Thu, 27 Apr 2023 19:45:38 GMT | `/1/` |

## License and Citation

- License: `apache-2.0` — Stated as Apache License, Version 2.0 in the bundled upstream Google model-card PDF.

### Citation

```bibtex
@article{bazarevsky2020blazepose,
  title   = {BlazePose: On-device Real-time Body Pose tracking},
  author  = {Bazarevsky, Valentin and Grishchenko, Ivan and Raveendran, Karthik and Zhu, Tyler and Zhang, Fan and Grundmann, Matthias},
  journal = {arXiv preprint arXiv:2006.10204},
  year    = {2020},
  url     = {https://arxiv.org/pdf/2006.10204}
}

@inproceedings{xu2020ghum,
  title     = {GHUM & GHUML: Generative 3D Human Shape and Articulated Pose Models},
  author    = {Xu, Hongyi and Bazavan, Eduard Gabriel and Zanfir, Andrei and Freeman, William T. and Sukthankar, Rahul and Sminchisescu, Cristian},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {6184--6193},
  year      = {2020}
}
```
