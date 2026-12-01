"""Fetch only the pinned official G1 MJCF, its referenced meshes, and license.

No robot SDK or executable source is fetched or imported. Original assets remain
byte-for-byte intact. This script is an explicit network setup operation.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

REPO = "unitreerobotics/unitree_mujoco"
COMMIT = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
DEST = Path(__file__).resolve().parent / "models" / "unitree_g1"


def fetch_one(pair):
    upstream, local = pair
    data = urllib.request.urlopen(BASE + upstream, timeout=45).read()
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Unexpectedly large individual asset")
    path = DEST / local
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing asset differs: {path}")
    path.write_bytes(data)
    return {"path": local, "source_path": upstream, "url": BASE + upstream,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    files = [fetch_one(("unitree_robots/g1/g1_29dof.xml", "g1_29dof.xml"))]
    root = ET.parse(DEST / "g1_29dof.xml").getroot()
    meshes = sorted({mesh.attrib["file"] for mesh in root.findall("asset/mesh")})
    pairs = [("unitree_robots/g1/meshes/" + mesh, "meshes/" + mesh) for mesh in meshes]
    pairs += [("unitree_robots/g1/scene_29dof.xml", "scene_29dof.xml"), ("LICENSE", "LICENSE")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        files += list(pool.map(fetch_one, pairs))
    manifest = {"repository": f"https://github.com/{REPO}", "commit": COMMIT,
                "files": sorted(files, key=lambda x: x["path"]),
                "asset_bytes": sum(x["bytes"] for x in files),
                "original_assets_modified": False, "robot_execution_allowed": False,
                "purpose": "Offline physics simulation and training only; no robot SDK"}
    (DEST / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model": str(DEST / "g1_29dof.xml"),
                      "files": len(files), "bytes": manifest["asset_bytes"]}))


if __name__ == "__main__":
    main()
