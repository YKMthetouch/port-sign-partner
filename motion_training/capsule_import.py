"""Read bounded G1 export capsules without importing or executing pickle globals.

The only supported NumPy pickle constructors are replaced by inert local stubs.
Numeric buffers become ordinary Python lists; no NumPy/SDK/network is imported.
This validates storage, not robot joint ordering, units, or physical feasibility.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import pickletools
import struct
import zipfile
import zlib

FORMAT = 'g1_raw_capsule/v1'
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_METADATA_BYTES = 128 * 1024
MAX_FRAMES = 72000
MAX_ARRAY_VALUES = MAX_FRAMES * 29
MAX_PICKLE_OPS = 200000
_ARRAY_TOKEN = object()
_OPS = frozenset('PROTO FRAME STOP MARK POP DUP NONE NEWTRUE NEWFALSE BININT BININT1 BININT2 LONG1 BINFLOAT SHORT_BINUNICODE BINUNICODE SHORT_BINBYTES BINBYTES EMPTY_DICT EMPTY_LIST EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3 APPEND APPENDS SETITEM SETITEMS MEMOIZE BINPUT LONG_BINPUT BINGET LONG_BINGET GLOBAL STACK_GLOBAL REDUCE BUILD'.split())


def _number(value, label):
    if (type(value) not in (int, float) or (type(value) is int and value.bit_length() > 53)
            or not math.isfinite(value)):
        raise ValueError(label + ' must be finite numeric data')
    return float(value)


class _NumericDtype:
    __slots__ = ('code', 'endian')

    def __init__(self, code, align=False, copy=True):
        if code not in ('f4', 'f8') or type(code) is not str or type(align) is not bool or type(copy) is not bool:
            raise ValueError('Only plain float32/float64 NumPy dtype is supported')
        self.code, self.endian = code, None

    def __setstate__(self, state):
        if (not isinstance(state, tuple) or len(state) != 8 or state[0] != 3
                or state[1] not in ('<', '>') or state[2:] != (None, None, None, -1, -1, 0)):
            raise ValueError('Unsupported structured, object, or platform-specific dtype state')
        self.endian = state[1]


class _NumericArray:
    __slots__ = ('shape', 'values', '_budget')

    def __setstate__(self, state):
        if not isinstance(state, tuple) or len(state) != 5:
            raise ValueError('Invalid numeric array state')
        version, shape, dtype, fortran, raw = state
        if (type(version) is not int or version != 1 or not isinstance(shape, tuple)
                or not 1 <= len(shape) <= 3 or any(type(n) is not int or not 1 <= n <= MAX_FRAMES for n in shape)
                or type(dtype) is not _NumericDtype or dtype.endian not in ('<', '>')
                or fortran is not False or type(raw) is not bytes):
            raise ValueError('Unsupported numeric array shape, dtype, layout, or buffer')
        count = math.prod(shape)
        itemsize = int(dtype.code[1])
        if count > MAX_ARRAY_VALUES or len(raw) != count * itemsize:
            raise ValueError('Array size does not match its numeric buffer')
        self._budget['values'] += count
        if self._budget['values'] > MAX_ARRAY_VALUES * 2:
            raise ValueError('Total decoded numeric values exceed the capsule limit')
        values = [item[0] for item in struct.iter_unpack(dtype.endian + ('f' if itemsize == 4 else 'd'), raw)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Motion array contains non-finite values')
        self.shape, self.values = shape, values


def _array_reconstruct(token, shape, dtype, budget):
    if token is not _ARRAY_TOKEN or shape != (0,) or dtype != b'b':
        raise ValueError('Unsupported NumPy reconstruction request')
    budget['arrays'] += 1
    if budget['arrays'] > 16:
        raise ValueError('Too many numeric arrays in the motion pickle')
    result = object.__new__(_NumericArray)
    result._budget = budget
    return result


class _NumericUnpickler(pickle.Unpickler):
    def __init__(self, stream):
        super().__init__(stream)
        self._budget = {'values': 0, 'arrays': 0}

    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return lambda token, shape, dtype: _array_reconstruct(token, shape, dtype, self._budget)
        if module == 'numpy' and name == 'ndarray':
            return _ARRAY_TOKEN
        if module == 'numpy' and name == 'dtype':
            return _NumericDtype
        raise ValueError('Unsupported pickle global: ' + module + '.' + name)

    def persistent_load(self, pid):
        raise ValueError('Persistent pickle references are not supported')


def _numeric_pickle(raw):
    """Restricted unpickling with inert constructors; never pickle.load/loads."""
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_MEMBER_BYTES:
        raise ValueError('Motion pickle is empty or exceeds its size limit')
    stopped = False
    for count, (op, arg, position) in enumerate(pickletools.genops(raw), 1):
        if count > MAX_PICKLE_OPS or op.name not in _OPS:
            raise ValueError('Unsupported pickle opcode or operation limit exceeded')
        if op.name == 'PROTO' and arg not in (4, 5):
            raise ValueError('Only bounded protocol 4/5 numeric exports are supported')
        if op.name in ('BINPUT', 'LONG_BINPUT', 'BINGET', 'LONG_BINGET') and arg > MAX_PICKLE_OPS:
            raise ValueError('Pickle memo index exceeds its limit')
        if op.name == 'FRAME' and arg > len(raw):
            raise ValueError('Pickle frame exceeds the input size')
        if op.name == 'STOP':
            if position + 1 != len(raw):
                raise ValueError('Trailing bytes after pickle STOP')
            stopped = True
    if not stopped:
        raise ValueError('Incomplete motion pickle')
    try:
        return _NumericUnpickler(io.BytesIO(raw)).load()
    except (pickle.UnpicklingError, AttributeError, TypeError, IndexError, KeyError, EOFError, OverflowError, RecursionError) as error:
        raise ValueError('Invalid numeric pickle: ' + type(error).__name__) from error


def _safe_name(name):
    if not isinstance(name, str) or not name or len(name) > 500 or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError('Invalid capsule member path')
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')):
        raise ValueError('Capsule member path traversal is forbidden')
    return name


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError('Duplicate metadata key')
        value[key] = item
    return value


def _bad_constant(value):
    raise ValueError('Metadata contains non-finite JSON')


def _rows(array, shape, label):
    if type(array) is not _NumericArray or not hasattr(array, 'shape') or array.shape != shape:
        raise ValueError(label + ' shape does not match metadata')
    if len(shape) != 2:
        raise ValueError('Internal row shape must have two dimensions')
    return [array.values[i:i+shape[1]] for i in range(0, len(array.values), shape[1])]


def load_capsule(path):
    """Return raw numeric arrays and provenance, with interpretation unverified.

    Raises ValueError for incomplete/malformed/unsupported exports. This does not
    write, extract, resample, normalize quaternions, reorder joints, or send data.
    """
    path = Path(path)
    size = path.stat().st_size
    if not 1 <= size <= MAX_ARCHIVE_BYTES:
        raise ValueError('Capsule is empty or exceeds the archive size limit')
    with path.open('rb') as stream:
        archive_raw = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(archive_raw) != size or len(archive_raw) > MAX_ARCHIVE_BYTES:
        raise ValueError('Capsule changed while reading; retry after the copy completes')
    try:
        with zipfile.ZipFile(io.BytesIO(archive_raw)) as archive:
            entries = archive.infolist()
            if not 2 <= len(entries) <= 16:
                raise ValueError('Unsupported capsule member count')
            names = [_safe_name(entry.filename) for entry in entries]
            for entry in entries:
                _safe_name(entry.orig_filename)
            if len(set(names)) != len(names):
                raise ValueError('Duplicate capsule member paths')
            if sum(entry.file_size for entry in entries) > MAX_TOTAL_BYTES:
                raise ValueError('Expanded capsule exceeds its size limit')
            for entry in entries:
                if (entry.is_dir() or entry.flag_bits & 1 or entry.file_size > MAX_MEMBER_BYTES
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or entry.file_size > max(1, entry.compress_size) * 1000
                        or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError('Unsupported, encrypted, linked, or oversized capsule member')
            metadata_names = [name for name in names if name.endswith('_Metadata.json')]
            if len(metadata_names) != 1:
                raise ValueError('Expected exactly one Metadata.json capsule record')
            meta_name = metadata_names[0]
            if archive.getinfo(meta_name).file_size > MAX_METADATA_BYTES:
                raise ValueError('Metadata exceeds its size limit')
            meta_raw = archive.read(meta_name)
            metadata = json.loads(meta_raw.decode('utf-8-sig'), object_pairs_hook=_pairs, parse_constant=_bad_constant)
            if not isinstance(metadata, dict) or type(metadata.get('schema_version')) is not int or metadata['schema_version'] != 1:
                raise ValueError('Unsupported metadata schema')
            target = metadata.get('target_robot')
            if (not isinstance(target, dict) or target.get('manufacturer') != 'unitree'
                    or target.get('model') != 'g1' or target.get('variant') != 'g1_29dof'):
                raise ValueError('Capsule does not identify Unitree G1 29DoF')
            for key in ('capsule_id', 'title'):
                if not isinstance(metadata.get(key), str) or not 1 <= len(metadata[key]) <= 200:
                    raise ValueError('Missing or invalid ' + key)
            result, files = metadata.get('result'), metadata.get('files')
            if not isinstance(result, dict) or not isinstance(files, list) or not 1 <= len(files) <= 16:
                raise ValueError('Invalid recording metadata')
            motions = [item for item in files if isinstance(item, dict) and item.get('type') == 'robot_motion']
            if len(motions) != 1:
                raise ValueError('Expected one robot_motion metadata entry')
            entry = motions[0]
            motion_name = _safe_name(entry.get('path'))
            if motion_name not in names or not motion_name.endswith('.pkl'):
                raise ValueError('Referenced RobotMotion.pkl is absent')
            frame_count = entry.get('frame_count')
            if type(frame_count) is not int or not 3 <= frame_count <= MAX_FRAMES:
                raise ValueError('Invalid frame count')
            fps = _number(entry.get('fps'), 'fps')
            if not 1 <= fps <= 240 or (frame_count - 1) / fps > 300:
                raise ValueError('Unsupported sample rate or recording duration')
            if result.get('frame_count') != frame_count or type(result.get('frame_count')) is not int:
                raise ValueError('Metadata frame counts disagree')
            if _number(result.get('input_fps'), 'input_fps') != fps:
                raise ValueError('Metadata sample rates disagree')
            start = _number(entry.get('start_seconds'), 'start_seconds')
            if start < 0 or _number(result.get('start_seconds'), 'result.start_seconds') != start:
                raise ValueError('Metadata start times disagree')
            motion_raw = archive.read(motion_name)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError('Invalid capsule archive or metadata: ' + type(error).__name__) from error
    payload = _numeric_pickle(motion_raw)
    required = {'fps', 'root_pos', 'root_rot', 'dof_pos'}
    optional = {'local_body_pos', 'link_body_list'}
    if not isinstance(payload, dict) or not required <= payload.keys() or payload.keys() - required - optional:
        raise ValueError('Unexpected or missing motion payload fields')
    if _number(payload['fps'], 'payload.fps') != fps:
        raise ValueError('Pickle and metadata sample rates disagree')
    arrays = {'root_pos': _rows(payload['root_pos'], (frame_count, 3), 'root_pos'),
              'root_rot': _rows(payload['root_rot'], (frame_count, 4), 'root_rot'),
              'dof_pos': _rows(payload['dof_pos'], (frame_count, 29), 'dof_pos')}
    optional_fields = {'local_body_pos': None, 'link_body_list': None}
    links, local = payload.get('link_body_list'), payload.get('local_body_pos')
    if links is not None:
        if (not isinstance(links, list) or not 1 <= len(links) <= 128
                or any(not isinstance(name, str) or not 1 <= len(name) <= 200 for name in links)
                or len(set(links)) != len(links)):
            raise ValueError('Invalid link_body_list')
        optional_fields['link_body_list'] = links
    if local is not None:
        if (type(local) is not _NumericArray or not hasattr(local, 'shape') or len(local.shape) != 3
                or local.shape[0] != frame_count or local.shape[2] != 3 or links is None or local.shape[1] != len(links)):
            raise ValueError('Invalid local_body_pos or missing matching link names')
        width = len(links) * 3
        optional_fields['local_body_pos'] = [[local.values[f*width+i:f*width+i+3] for i in range(0, width, 3)]
                                             for f in range(frame_count)]
    return {'format': FORMAT, 'capsule_id': metadata['capsule_id'], 'title': metadata['title'],
            'target_robot': target, 'fps': fps, 'frame_count': frame_count,
            'duration_seconds': (frame_count - 1) / fps, 'duration_definition': '(frame_count - 1) / fps; first-to-last sample span',
            'arrays': arrays, 'optional_fields': optional_fields, 'metadata': metadata,
            'provenance': {'archive_file': path.name, 'motion_member': motion_name, 'metadata_member': meta_name,
                'archive_sha256': hashlib.sha256(archive_raw).hexdigest(),
                'motion_sha256': hashlib.sha256(motion_raw).hexdigest(), 'metadata_sha256': hashlib.sha256(meta_raw).hexdigest()},
            'interpretation': {'joint_order': 'unknown', 'quaternion_order': 'unknown', 'units': 'unknown',
                'coordinates': 'unknown', 'signal_intent': 'unassigned'},
            'retargeting_verified': False, 'training_performed': False, 'robot_execution_allowed': False}


def inspect_capsule(path):
    recording = load_capsule(path)
    arrays = recording.pop('arrays')
    recording['array_summary'] = {name: {'shape': [len(rows), len(rows[0])],
        'min': min(min(row) for row in rows), 'max': max(max(row) for row in rows)} for name, rows in arrays.items()}
    norms = [math.hypot(*row) for row in arrays['root_rot']]
    if not all(math.isfinite(value) for value in norms):
        raise ValueError('Root rotation magnitude overflows numeric analysis')
    recording['root_rotation_norm'] = {'min': min(norms), 'max': max(norms), 'normalized_by_importer': False}
    recording['numeric_storage_valid'] = True
    recording['optional_fields'] = {name: {'present': value is not None} for name, value in recording['optional_fields'].items()}
    return recording


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capsule', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--raw-json', type=Path)
    args = parser.parse_args()
    paths = [args.capsule.resolve(), args.report.resolve()] + ([args.raw_json.resolve()] if args.raw_json else [])
    if len(paths) != len(set(paths)):
        raise SystemExit('Input, report and raw JSON paths must differ')
    try:
        report = inspect_capsule(args.capsule)
        if args.raw_json:
            args.raw_json.parent.mkdir(parents=True, exist_ok=True)
            args.raw_json.write_text(json.dumps(load_capsule(args.capsule), ensure_ascii=False, allow_nan=False), encoding='utf-8')
    except (OSError, ValueError) as error:
        report = {'numeric_storage_valid': False, 'error': str(error), 'robot_execution_allowed': False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'passed': report['numeric_storage_valid'], 'report': str(args.report)}))
    raise SystemExit(0 if report['numeric_storage_valid'] else 1)
