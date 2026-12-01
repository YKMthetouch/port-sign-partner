"""Hash-bound local MuJoCo XML and the exact mesh files that XML references.

No simulator, SDK, network access, downloads, or executable deserialization.
This identifies simulation assets; it cannot identify installed robot hardware.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SHA = re.compile(r'[0-9a-f]{64}\Z')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bound_file(value, sha, root):
    if not isinstance(value, str) or not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise ValueError('Invalid physics asset reference')
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError('Physics asset missing, oversized or outside workspace')
    if file_sha(path) != sha:
        raise ValueError('Physics asset SHA mismatch')
    return path


def mesh_paths(xml_path, *, root=ROOT):
    root = Path(root).resolve(); xml_path = Path(xml_path).resolve()
    tree = ET.fromstring(xml_path.read_bytes())
    compiler = tree.find('compiler')
    directory = (xml_path.parent / (compiler.get('meshdir', '') if compiler is not None else '')).resolve()
    paths = []
    for mesh in tree.findall('./asset/mesh'):
        filename = mesh.get('file')
        if not filename:
            raise ValueError('Only explicit local mesh files are supported')
        path = (directory / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Referenced mesh missing or outside workspace')
        paths.append(path)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Mesh list missing or duplicate')
    return sorted(paths)


def resolve_physics_model(spec, *, profile=None, root=ROOT):
    root = Path(root).resolve()
    if not isinstance(spec, dict) or spec.get('format') != 'g1_physics_model/v1':
        raise ValueError('Explicit physics model specification required')
    if profile is not None and spec.get('profile') != profile:
        raise ValueError('Physics model profile mismatch')
    path = _bound_file(spec.get('path'), spec.get('sha256'), root)
    asset_path = _bound_file(spec.get('mesh_manifest_path'), spec.get('mesh_manifest_sha256'), root)
    assets = json.loads(asset_path.read_bytes())
    if assets.get('format') != 'g1_physics_mesh_manifest/v1' or not isinstance(assets.get('meshes'), list):
        raise ValueError('Invalid mesh manifest')
    bound = [_bound_file(row.get('path'), row.get('sha256'), root) for row in assets['meshes']]
    if len(set(bound)) != len(bound) or sorted(bound) != mesh_paths(path, root=root):
        raise ValueError('Physics mesh manifest does not exactly match XML references')
    return path


def make_physics_model_reference(xml_path, manifest_path, *, profile, hand_model,
                                 rubber_hand_collision_enabled, root=ROOT):
    root = Path(root).resolve(); xml_path = Path(xml_path).resolve(); manifest_path = Path(manifest_path).resolve()
    if not xml_path.is_relative_to(root) or not manifest_path.is_relative_to(root):
        raise ValueError('Physics model references must stay in workspace')
    assets = {'format': 'g1_physics_mesh_manifest/v1', 'meshes': [
        {'path': path.relative_to(root).as_posix(), 'sha256': file_sha(path)} for path in mesh_paths(xml_path, root=root)]}
    with manifest_path.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(assets, indent=2) + '\n')
    spec = {'format': 'g1_physics_model/v1', 'profile': profile,
            'path': xml_path.relative_to(root).as_posix(), 'sha256': file_sha(xml_path),
            'mesh_manifest_path': manifest_path.relative_to(root).as_posix(),
            'mesh_manifest_sha256': file_sha(manifest_path), 'hand_model': hand_model,
            'rubber_hand_collision_enabled': bool(rubber_hand_collision_enabled),
            'hardware_geometry_verified': False}
    resolve_physics_model(spec, profile=profile, root=root)
    return spec
