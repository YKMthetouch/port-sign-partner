"""Fail-closed bindings from captured sources to trained, registered motions.

This module only reads local files. Flags are explicit review attestations;
neither a successful training run nor an existing robot name sets them for us.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from intent_commands import INTENTS

ROOT = Path(__file__).resolve().parent.parent
ID = re.compile(r'[A-Za-z0-9_-]{1,100}\Z')
SHA = re.compile(r'[a-f0-9]{64}\Z')
FLAGS = ('registered', 'content_verified', 'label_confirmed', 'verified',
         'simulation_validated', 'robot_registration_matches_trained_motion')
FIELDS = set(FLAGS) | {'capsule_id', 'archive_sha256', 'robot_action_name',
    'duration_seconds', 'confirmed_by', 'training_run_id', 'checkpoint_sha256',
    'trained_motion_sha256', 'checkpoint_path', 'trained_motion_path'}


class RegistryError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def unset_binding():
    return {key: False if key in FLAGS else None for key in sorted(FIELDS)}


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise RegistryError('registry_invalid')
        result[key] = value
    return result


class CustomMotionRegistry:
    def __init__(self, path=None, motion_dir=None, training_root=None):
        self.path = Path(path or ROOT/'gesture_lab/config/custom_motions.json')
        self.motion_dir = Path(motion_dir or ROOT/'motion').resolve()
        self.training_root = Path(training_root or ROOT/'motion_training/runs').resolve()

    def _read(self):
        try:
            with self.path.open('rb') as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise RegistryError('registry_invalid')
            value = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs)
            if (type(value) is not dict or set(value) != {'version', 'bindings'}
                    or type(value['version']) is not int or value['version'] != 1
                    or type(value['bindings']) is not dict or set(value['bindings']) != INTENTS):
                raise RegistryError('registry_invalid')
            for binding in value['bindings'].values():
                if type(binding) is not dict or set(binding) != FIELDS:
                    raise RegistryError('registry_invalid')
                if any(type(binding[key]) is not bool for key in FLAGS):
                    raise RegistryError('registry_invalid')
            return value['bindings']
        except FileNotFoundError:
            raise RegistryError('registry_missing') from None
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            raise RegistryError('registry_invalid') from None

    @staticmethod
    def _digest(path, expected, *, root):
        if type(expected) is not str or not SHA.fullmatch(expected):
            raise RegistryError('invalid_artifact_hash')
        try:
            resolved = path.resolve(strict=True)
            if path.is_symlink() or not resolved.is_relative_to(root) or not resolved.is_file():
                raise RegistryError('artifact_path_invalid')
            before = resolved.stat()
            if not 0 < before.st_size <= 64 * 1024 * 1024:
                raise RegistryError('artifact_size_invalid')
            digest = hashlib.sha256()
            read_bytes = 0
            with resolved.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    read_bytes += len(chunk)
                    if read_bytes > 64 * 1024 * 1024:
                        raise RegistryError('artifact_size_invalid')
                    digest.update(chunk)
            after = resolved.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RegistryError('artifact_changed')
            if digest.hexdigest() != expected:
                raise RegistryError('artifact_hash_mismatch')
        except OSError:
            raise RegistryError('artifact_missing') from None

    def resolve(self, intent):
        if intent not in INTENTS:
            raise RegistryError('unsupported_intent')
        binding = self._read()[intent]
        if not binding['capsule_id']:
            raise RegistryError('motion_unbound')
        if not all(binding[key] for key in FLAGS):
            raise RegistryError('trained_motion_not_verified')
        for key in ('capsule_id', 'training_run_id'):
            if type(binding[key]) is not str or not ID.fullmatch(binding[key]):
                raise RegistryError('invalid_binding_identity')
        name = binding['robot_action_name']
        if type(name) is not str or not 1 <= len(name) <= 128 or any(ord(c) < 32 for c in name):
            raise RegistryError('invalid_robot_action_name')
        if type(binding['confirmed_by']) is not str or not binding['confirmed_by'].strip():
            raise RegistryError('review_provenance_missing')
        duration = binding['duration_seconds']
        if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 300:
            raise RegistryError('invalid_motion_duration')
        self._digest(self.motion_dir/(binding['capsule_id']+'.zip'), binding['archive_sha256'], root=self.motion_dir)
        for prefix in ('checkpoint', 'trained_motion'):
            relative = binding[prefix+'_path']
            if type(relative) is not str or not relative or '\\' in relative:
                raise RegistryError('artifact_path_invalid')
            parts = Path(relative).parts
            if Path(relative).is_absolute() or '..' in parts or not parts or parts[0] != binding['training_run_id']:
                raise RegistryError('artifact_path_invalid')
            self._digest(self.training_root/relative, binding[prefix+'_sha256'], root=self.training_root)
        return deepcopy(binding)

    def snapshot(self):
        bindings = []
        for intent in sorted(INTENTS):
            try:
                binding = self.resolve(intent)
                bindings.append({'intent': intent, 'available': True, 'reason': None, 'binding': binding})
            except RegistryError as error:
                bindings.append({'intent': intent, 'available': False, 'reason': error.code, 'binding': None})
        return {'format': 'custom_motion_registry/v1', 'bindings': bindings,
                'raw_capture_execution_allowed': False, 'builtin_fallback_available': False}
