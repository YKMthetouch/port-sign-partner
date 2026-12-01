"""Explicit model preparation only; application transcription never downloads."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
REPO = "Systran/faster-whisper-small"
REVISION = "536b0662742c02347bc0e980a01041f333bce120"
MODEL = ROOT / "models/faster-whisper-small"


def main():
    info = HfApi().model_info(REPO, revision=REVISION)
    snapshot_download(REPO, revision=info.sha, local_dir=MODEL,
                      allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.json",
                                      "vocabulary.txt", "preprocessor_config.json"])
    files = []
    for path in sorted(MODEL.iterdir()):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            files.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    report = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(), "repository": REPO,
              "revision": info.sha, "source": "https://huggingface.co/" + REPO,
              "implementation": "https://github.com/SYSTRAN/faster-whisper", "license": "MIT",
              "device": "cpu", "compute_type": "int8", "model_files": files,
              "total_model_bytes": sum(entry["bytes"] for entry in files),
              "versions": {name: importlib.metadata.version(name) for name in
                           ("faster-whisper", "ctranslate2", "onnxruntime", "huggingface-hub", "tokenizers")},
              "microphone_opened": False, "audio_uploaded": False}
    (ROOT / "preparation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
