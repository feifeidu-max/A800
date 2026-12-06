import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import math
import re
import struct
import tarfile
import time
from collections import Counter
from pathlib import Path

FIELDS = ('coord', 'color', 'normal')
SCENES = {'scene0552_01': 91978, 'scene0088_01': 145650, 'scene0549_01': 200947}
MANIFEST_SHA = 'd5f57a6ffda773bb503e6edf19185b2168171950e5e7c902bfbfe748149a49b3'


def npy_shape(path):
    with path.open('rb') as stream:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError(f'Not NPY: {path.name}')
        major, _ = stream.read(2)
        if major not in (1, 2, 3):
            raise ValueError('Unknown NPY version')
        size = struct.unpack('<H' if major == 1 else '<I', stream.read(2 if major == 1 else 4))[0]
        if size > 8192:
            raise ValueError('Unexpected NPY header length')
        header = ast.literal_eval(stream.read(size).decode('utf-8' if major == 3 else 'latin-1'))
    return header['shape'], header['descr']


def scan(root, scene, n):
    sizes, dtypes = {}, {}
    for f in FIELDS:
        path = root / scene / (f + '.npy')
        shape, dtype = npy_shape(path)
        if shape != (n, 3):
            raise ValueError(f'{scene}/{path.name} expected {(n, 3)}, got {shape}')
        sizes[f], dtypes[f] = path.stat().st_size, dtype
    return sizes, dtypes


def sha(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha(stream)


def _sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


class CountingSink:
    def __init__(self, stream):
        self.stream = stream
        self.n = 0

    def write(self, data):
        self.n += len(data)
        return self.stream.write(data)


def package(bank, names, out):
    p = out / 'regis1_anchors.tar.gz'
    originals = {}
    start = time.monotonic()
    with p.open('xb') as raw, gzip.GzipFile(fileobj=raw, filename='', mode='wb', compresslevel=6, mtime=0) as gz:
        sink = CountingSink(gz)
        with tarfile.open(fileobj=sink, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
            for name in names:
                source = bank / name
                info = tarfile.TarInfo(name)
                info.size = source.stat().st_size
                with source.open('rb') as f:
                    reader = HashingReader(f)
                    tar.addfile(info, reader)
                originals[name] = reader.hash.hexdigest()
    pack_elapsed = time.monotonic() - start
    check_start = time.monotonic()
    checked = set()
    with tarfile.open(p, 'r|gz') as tar:
        for item in tar:
            if not item.isfile() or item.name in checked or item.name not in originals:
                raise ValueError('Unexpected package entry')
            with tar.extractfile(item) as f:
                if sha(f) != originals[item.name]:
                    raise ValueError(f'Round-trip mismatch: {item.name}')
            checked.add(item.name)
    if checked != set(originals):
        raise ValueError('Round-trip member set mismatch')
    with p.open('rb') as f:
        pack_hash = sha(f)
    return {'format': 'ustar with gzip -6, fixed metadata', 'members_verified': len(checked),
            'uncompressed_tar_bytes': sink.n, 'compressed_tar_bytes': p.stat().st_size,
            'compressed_tar_sha256': pack_hash, 'bytes_reduction_percent': 100 * (1 - p.stat().st_size / sink.n),
            'pack_wall_s': pack_elapsed, 'roundtrip_verify_wall_s': time.monotonic() - check_start}


def geometry_payload(root, scene, n):
    sizes, dtypes = scan(root, scene, n)
    with io.BytesIO() as buf:
        with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for name in FIELDS:
                path = root / scene / (name + '.npy')
                info = tarfile.TarInfo(path.name)
                info.size = sizes[name]
                with path.open('rb') as f:
                    tar.addfile(info, f)
        tar_bytes = buf.getbuffer().nbytes
    return {'scene': scene, 'points': n, 'fields_bytes': sizes, 'dtypes': dtypes,
            'geometry_ustar_bytes': tar_bytes,
            'example_dense_uint8_labels_bytes': n}


def main():
    ap = argparse.ArgumentParser()
    for name in ('bank', 'train', 'val', 'output'):
        ap.add_argument('--' + name, required=True, type=Path)
    a = ap.parse_args()
    if not a.output.is_absolute() or not a.output.resolve().is_relative_to(Path('/chencen005')):
        raise ValueError('Output must be a fresh directory on the authorized data disk')
    for p in (a.bank, a.train, a.val):
        if not p.is_dir():
            raise FileNotFoundError(p)
    manifest = a.bank / 'manifest.json'
    with manifest.open('rb') as f:
        observed_hash = sha(f)
    if observed_hash != MANIFEST_SHA:
        raise ValueError(f'Unexpected frozen manifest: {observed_hash}')
    source = json.loads(manifest.read_bytes())
    scenes = source['scenes']
    names = [str(r['scene']) for r in scenes]
    if len(names) != 1201 or len(set(names)) != 1201 or any(not re.fullmatch(r'scene\d{4}_\d\d', n) for n in names):
        raise ValueError('Unexpected frozen scene set')
    if sum(r['n_points'] for r in scenes) != 174350109:
        raise ValueError('Unexpected frozen point total')
    a.output.mkdir()
    total = Counter()
    types = {f: Counter() for f in FIELDS}
    rows = []
    for r in sorted(scenes, key=lambda e: e['scene']):
        scene = r['scene']
        anchor = a.bank / (scene + '.npz')
        size = anchor.stat().st_size
        sizes, dtypes = scan(a.train, scene, r['n_points'])
        total.update(sizes)
        for f in FIELDS:
            types[f][dtypes[f]] += 1
        rows.append({'scene': scene, 'n_points': r['n_points'], 'anchor_bytes': size, **sizes})
    anchors = sum(r['anchor_bytes'] for r in rows)
    geometry = sum(total.values())
    with (a.output / 'aligned_train_scenes.csv').open('x', newline='', encoding='utf-8') as file:
        w = csv.DictWriter(file, ['scene', 'n_points', 'anchor_bytes', *FIELDS])
        w.writeheader()
        w.writerows(rows)
    storage = {'protocol': 'ScanNet200 5-shot regis1', 'train_scenes': len(rows), 'points': sum(r['n_points'] for r in rows),
               'manifest_sha256': observed_hash, 'student_npy_bytes_by_field': dict(total),
               'student_dtypes_by_scene': {f: dict(types[f]) for f in FIELDS},
               'student_npy_total_bytes': geometry, 'anchor_npz_total_bytes': anchors,
               'manifest_bytes': manifest.stat().st_size, 'bank_files_bytes': anchors + manifest.stat().st_size,
               'anchor_npz_to_student_npy_percent': 100 * anchors / geometry,
               'bank_files_to_student_npy_percent': 100 * (anchors + manifest.stat().st_size) / geometry}
    out = {'storage': storage, 'query_examples': [geometry_payload(a.val, s, n) for s, n in SCENES.items()]}
    with (a.output / 'storage_and_query.json').open('x', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    print(json.dumps(out, indent=2), flush=True)
    summary = package(a.bank, ['manifest.json', *[r['scene'] + '.npz' for r in rows]], a.output)
    with (a.output / 'archive_roundtrip.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
