"""Download hash-pinned handover assets; never starts the app or robot transport."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'tools/release_assets.json'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def check_archive(path, record):
    return path.is_file() and path.stat().st_size==record['bytes'] and digest(path)==record['sha256']

def entries(archive, root):
    result=[]; seen=set(); total=0
    for info in archive.infolist():
        name=PurePosixPath(info.filename)
        if (name.is_absolute() or '..' in name.parts or '\\' in info.filename
            or ':' in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
            raise ValueError('Unsafe archive member')
        target=root.joinpath(*name.parts).resolve()
        if not target.is_relative_to(root) or target==root or target in seen:
            raise ValueError('Archive path escapes root or is duplicated')
        seen.add(target); total+=info.file_size
        if total>2*1024**3: raise ValueError('Archive expands beyond the expected size limit')
        if not info.is_dir(): result.append((info,target))
    return result

def unpack(path, root, *, check_only=False):
    with zipfile.ZipFile(path) as archive:
        members=entries(archive,root)
        # Precheck every existing target before changing any file.
        missing=[]
        for info,target in members:
            data=archive.read(info)
            if target.is_file():
                if hashlib.sha256(data).hexdigest()!=digest(target):
                    raise ValueError(f'Existing file differs; preserve your changes and resolve manually: {target.relative_to(root)}')
            else: missing.append((info,target))
        if check_only:
            if missing: raise ValueError(f'{len(missing)} extracted files are missing')
            return len(members)
        for info,target in missing:
            target.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                temporary=Path(tmp.name)
                try:
                    with archive.open(info) as src: shutil.copyfileobj(src,tmp)
                except BaseException:
                    tmp.close();temporary.unlink(missing_ok=True);raise
            try: os.replace(temporary,target)
            finally: temporary.unlink(missing_ok=True)
        return len(members)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',nargs='+',default=['app-assets'])
    p.add_argument('--offline-dir',type=Path,help='Use ZIPs from this directory without network access')
    p.add_argument('--check-only',action='store_true',help='Verify cached ZIPs and extracted files without changes/network')
    args=p.parse_args()
    config=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if config['repository']!='YKMthetouch/port-sign-partner': raise ValueError('Unexpected asset repository')
    cache=args.offline_dir.resolve() if args.offline_dir else ROOT/'.downloads'
    for name in args.bundle:
        record=config['assets'].get(name)
        if record is None: raise ValueError('Unknown asset bundle: '+name)
        filename=record['file']
        if Path(filename).name!=filename or not filename.endswith('.zip'): raise ValueError('Invalid asset filename')
        path=cache/filename
        if not check_archive(path,record):
            if args.check_only or args.offline_dir:
                raise ValueError('Missing or hash-mismatched archive: '+filename)
            cache.mkdir(parents=True,exist_ok=True)
            url=f"https://github.com/{config['repository']}/releases/download/{config['tag']}/{filename}"
            temporary=path.with_suffix('.zip.part')
            try:
                with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as output:
                    count=0
                    while block:=response.read(1024*1024):
                        count+=len(block)
                        if count>record['bytes']: raise ValueError('Download exceeds expected size')
                        output.write(block)
                if not check_archive(temporary,record): raise ValueError('Downloaded asset hash mismatch')
                os.replace(temporary,path)
            finally: temporary.unlink(missing_ok=True)
        count=unpack(path,ROOT,check_only=args.check_only)
        print(f'{name}: verified {count} files'+(' (check only)' if args.check_only else ''))

if __name__=='__main__': main()
