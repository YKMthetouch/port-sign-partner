"""Read-only review of explicitly supplied motion ZIPs; never an executor."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'motion_training') not in sys.path:
    sys.path.insert(0, str(ROOT / 'motion_training'))

ID = re.compile(r'[A-Za-z0-9_-]{1,80}\Z')
INTENTS = frozenset({'MOVE_LEFT', 'MOVE_RIGHT', 'HOIST_UP', 'HOIST_DOWN', 'STOP', 'EMERGENCY_STOP', 'WORK_COMPLETE'})


class MotionLibrary:
    def __init__(self, directory=None, bindings_file=None, preview_index=None, preview_root=None):
        self.directory = Path(directory or ROOT / 'motion').resolve()
        self.bindings_file = Path(bindings_file or ROOT / 'motion_training/capsule_bindings.json')
        self.preview_index = Path(preview_index or ROOT / 'motion_training/preview_index.json')
        self.preview_root = Path(preview_root or ROOT / 'motion_training/runs').resolve()
        self._lock = threading.RLock()
        self._cache = {}

    def _paths(self):
        paths = {}
        if not self.directory.is_dir():
            return paths
        for path in sorted(self.directory.glob('*.zip'))[:64]:
            if path.is_symlink() or not path.is_file() or path.resolve().parent != self.directory:
                continue
            identity = path.stem if ID.fullmatch(path.stem) else 'clip-' + hashlib.sha256(path.name.encode()).hexdigest()[:24]
            if identity in paths:
                raise ValueError('Duplicate clip identity')
            paths[identity] = path
        return paths

    def _bindings(self):
        if not self.bindings_file.is_file():
            return {}
        if self.bindings_file.stat().st_size > 65536:
            raise ValueError('Motion bindings are too large')
        value = json.loads(self.bindings_file.read_text(encoding='utf-8-sig'))
        if not isinstance(value, dict) or set(value) != {'version', 'bindings'} or value['version'] != 1 or not isinstance(value['bindings'], dict):
            raise ValueError('Invalid motion bindings schema')
        result = {}
        for identity, binding in value['bindings'].items():
            if (not ID.fullmatch(identity) or not isinstance(binding, dict)
                    or set(binding) != {'intent', 'archive_sha256', 'confirmed_by'}
                    or binding['intent'] not in INTENTS
                    or not re.fullmatch(r'[a-f0-9]{64}', str(binding['archive_sha256']))
                    or not isinstance(binding['confirmed_by'], str) or not binding['confirmed_by'].strip()):
                raise ValueError('A motion binding needs a named intent, source hash and confirmation provenance')
            result[identity] = binding
        return result

    @staticmethod
    def _mapping(identity, binding, digest):
        item = binding.get(identity)
        if item and item['archive_sha256'] == digest:
            return {'intent': item['intent'], 'status': 'assigned_review_only', 'confirmed_by': item['confirmed_by']}
        return {'intent': None, 'status': 'source_changed' if item else 'unassigned'}

    def _inspect(self, path):
        from capsule_import import inspect_capsule
        before = path.stat()
        key = (str(path), before.st_size, before.st_mtime_ns)
        if key in self._cache:
            return deepcopy(self._cache[key])
        result = inspect_capsule(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('File changed while it was being read; refresh after copying finishes')
        self._cache = {k: v for k, v in self._cache.items() if k[0] != str(path)}
        self._cache[key] = deepcopy(result)
        return result

    def catalog(self):
        with self._lock:
            try:
                bindings, binding_error = self._bindings(), None
            except (OSError, ValueError) as error:
                bindings, binding_error = {}, str(error)
            clips = []
            for identity, path in self._paths().items():
                item = {'id': identity, 'source_file': path.name, 'title': path.stem,
                        'state': 'empty', 'reason': '0バイトです。コピー完了後に一覧を更新してください。',
                        'fps': None, 'frame_count': None, 'duration_seconds': None,
                        'mapping': {'intent': None, 'status': 'unassigned'},
                        'interpretation': {'joint_order': 'unknown', 'quaternion_order': 'unknown', 'units': 'unknown'},
                        'robot_execution_allowed': False, 'training_performed': False}
                if path.stat().st_size:
                    try:
                        report = self._inspect(path)
                        item.update({key: deepcopy(report[key]) for key in ('title', 'fps', 'frame_count', 'duration_seconds', 'interpretation') if key in report})
                        item.update(state='ready_raw', reason='数値データを読み込みました。関節順・座標の解釈と合図の割当を確認中です。')
                        digest = report.get('provenance', {}).get('archive_sha256')
                        item['mapping'] = self._mapping(identity, bindings, digest)
                        item['provenance'] = deepcopy(report.get('provenance', {}))
                        item['quality'] = deepcopy(report.get('quality', {}))
                    except (OSError, ValueError, EOFError) as error:
                        item.update(state='invalid', reason=str(error)[:500])
                clips.append(item)
            return {'format': 'motion_library/v1', 'clips': clips, 'binding_error': binding_error,
                    'robot_execution_allowed': False, 'training_performed': False,
                    'scope': 'source recording inspection and local playback of numeric values only'}

    def load(self, identity):
        from capsule_import import load_capsule
        if not isinstance(identity, str) or not ID.fullmatch(identity):
            raise ValueError('Invalid clip identity')
        with self._lock:
            paths = self._paths()
            if identity not in paths:
                raise KeyError(identity)
            path = paths[identity]
            before = path.stat()
            value = load_capsule(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('File changed while it was being read')
            try:
                binding = self._bindings()
            except (OSError, ValueError):
                binding = {}
            value['id'] = identity
            value['source_file'] = path.name
            value['mapping'] = self._mapping(identity, binding, value['provenance']['archive_sha256'])
            value['robot_execution_allowed'] = False
            value['training_performed'] = False
            if self._preview_path(identity, value['provenance']['archive_sha256']) is not None:
                value['kinematic_preview_url'] = '/api/motions/' + identity + '/kinematics'
            return value

    def _preview_path(self, identity, digest):
        if not self.preview_index.is_file() or self.preview_index.stat().st_size > 65536:
            return None
        try:
            index = json.loads(self.preview_index.read_text(encoding='utf-8'))
            if index.get('version') != 1 or not isinstance(index.get('previews'), dict):
                return None
            entry = index['previews'].get(identity)
            if not isinstance(entry, dict) or entry.get('archive_sha256') != digest:
                return None
            relative = Path(entry.get('path', ''))
            if relative.is_absolute() or '..' in relative.parts:
                return None
            path = (self.preview_root / relative).resolve()
            if (not path.is_relative_to(self.preview_root) or path.suffix != '.json'
                    or not path.is_file() or path.stat().st_size > 8_000_000):
                return None
            return path
        except (OSError, ValueError, TypeError):
            return None

    def kinematics(self, identity):
        recording = self.load(identity)
        path = self._preview_path(identity, recording['provenance']['archive_sha256'])
        if path is None:
            raise KeyError(identity)
        value = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(value, dict) or value.get('format') != 'g1_conditional_fk_preview/v1'
                or value.get('archive_sha256') != recording['provenance']['archive_sha256']
                or value.get('fps') != recording['fps'] or value.get('frame_count') != recording['frame_count']
                or value.get('profile_applies_to_recording') != 'unconfirmed'
                or value.get('robot_execution_allowed') is not False):
            raise ValueError('Preview provenance differs from the supplied recording')
        names, edges, frames = value.get('body_names'), value.get('edges'), value.get('frames')
        if (not isinstance(names, list) or not 1 <= len(names) <= 100
                or any(not isinstance(name, str) or not ID.fullmatch(name) for name in names)
                or len(set(names)) != len(names) or not isinstance(edges, list) or len(edges) > 100
                or any(not isinstance(edge, list) or len(edge) != 2 or any(n not in names for n in edge) for edge in edges)
                or not isinstance(frames, list) or len(frames) != recording['frame_count']):
            raise ValueError('Invalid body preview topology or frames')
        for frame in frames:
            if not isinstance(frame, dict) or set(frame) != set(names):
                raise ValueError('Incomplete body preview frame')
            for point in frame.values():
                if (not isinstance(point, list) or len(point) != 3
                        or any(type(n) not in (int, float) or not math.isfinite(n) for n in point)):
                    raise ValueError('Invalid body preview position')
        return value
