"""Fetch the pinned MediaPipe models; --check-only never writes or downloads.

Uses only the Python standard library. The manifests distributed with this
repository supply the fixed revision, URL, byte count and SHA256 digest.
An existing model is replaced only after its complete replacement is verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "gesture_lab" / "models"
POSE_FILES = {"pose_landmarker_lite.task", "pose_landmarker_full.task"}
DETECTOR_FILE = "efficientdet_lite0_int8.tflite"
CHUNK_SIZE = 1024 * 1024


def validate_entry(entry: object) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("Model metadata must be an object")
    filename = entry.get("file")
    if (not isinstance(filename, str) or not filename
            or filename in (".", "..") or "/" in filename or "\\" in filename
            or ":" in filename):
        raise ValueError("Model filename must be a simple filename")
    digest = entry.get("sha256")
    revision = entry.get("revision")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid SHA256: {filename}")
    if type(entry.get("bytes")) is not int or entry["bytes"] <= 0:
        raise ValueError(f"Invalid byte count: {filename}")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Expected a pinned model revision: {filename}")
    repository = entry.get("repository")
    if not isinstance(repository, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        raise ValueError(f"Invalid model repository: {filename}")
    expected_url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
    if entry.get("source") != expected_url:
        raise ValueError(f"Source URL must match the pinned revision: {filename}")
    return entry


def read_models(model_dir: Path, include_detector: bool = True) -> list[dict]:
    entries = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError("Pose manifest must contain the two supported models")
    entries = [validate_entry(entry) for entry in entries]
    if {entry["file"] for entry in entries} != POSE_FILES:
        raise ValueError("Pose manifest filenames do not match the supported models")
    if include_detector:
        detector = validate_entry(json.loads(
            (model_dir / "object_detector_manifest.json").read_text(encoding="utf-8-sig")))
        if detector["file"] != DETECTOR_FILE:
            raise ValueError("Unexpected object-detector filename")
        entries.append(detector)
    return entries


def check_model(path: Path, entry: dict) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    if path.stat().st_size != entry["bytes"]:
        return False, "byte count mismatch"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        return False, "SHA256 mismatch"
    return True, "verified"


def download_model(model_dir: Path, entry: dict) -> None:
    target = model_dir / entry["file"]
    temporary: Path | None = None
    try:
        # The temporary file lives on the target volume for atomic os.replace.
        with tempfile.NamedTemporaryFile(prefix=f".{target.name}.", suffix=".part",
                                         dir=model_dir, delete=False) as output:
            temporary = Path(output.name)
            request = Request(entry["source"], headers={"User-Agent": "port-sign-partner-model-preparation/1"})
            with urlopen(request, timeout=60) as response:
                if urlparse(response.geturl()).scheme != "https":
                    raise ValueError("Model download redirected away from HTTPS")
                total = 0
                digest = hashlib.sha256()
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > entry["bytes"]:
                        raise ValueError(f"Downloaded model is larger than expected: {target.name}")
                    digest.update(chunk)
                    output.write(chunk)
            if total != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Downloaded model failed byte count/SHA256 verification: {target.name}")
            output.flush()
            os.fsync(output.fileno())
        # Windows requires the temporary file handle to be closed first.
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="Directory containing the model manifests and model files")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify local files only; no network calls or file writes")
    parser.add_argument("--skip-object-detector", action="store_true",
                        help="Prepare/check only the two pose models")
    args = parser.parse_args(argv)
    try:
        model_dir = args.model_dir.resolve()
        entries = read_models(model_dir, include_detector=not args.skip_object_detector)
        failures = 0
        for entry in entries:
            valid, reason = check_model(model_dir / entry["file"], entry)
            if not valid and args.check_only:
                print(f"FAIL {entry['file']}: {reason}", file=sys.stderr)
                failures += 1
                continue
            if not valid:
                print(f"Downloading {entry['file']} ({entry['bytes']} bytes)", flush=True)
                download_model(model_dir, entry)
            print(f"OK {entry['file']} ({entry['bytes']} bytes; SHA256 verified)")
        if failures:
            return 1
        print(f"Verified {len(entries)} models. No camera or robot connection was opened.")
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Model preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
