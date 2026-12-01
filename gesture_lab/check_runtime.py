"""Check installed packages and downloaded models without opening a camera."""

import hashlib
import importlib.metadata
import json
import sys

from runtime import ROOT, memory_mib


def main():
    manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8-sig"))
    checked = []
    for entry in manifest:
        path = ROOT / "models" / entry["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"Model hash mismatch: {entry['file']}")
        checked.append({"file": entry["file"], "mib": round(path.stat().st_size / 2**20, 2)})
    report = {
        "python": sys.version.split()[0],
        "packages": {name: importlib.metadata.version(name) for name in
                     ("mediapipe", "opencv-contrib-python", "numpy")},
        "models_verified": checked,
        "delegate": "CPU",
        "network_required_at_runtime": False,
        "robot_connection": False,
        **memory_mib(),
    }
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs/runtime-check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

