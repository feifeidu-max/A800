"""Compile official target chunk registrations without opening target annotations."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import importlib.util

# -I excludes the script directory; load only this authored sibling explicitly.
_spec = importlib.util.spec_from_file_location('cross_domain_protocol', Path(__file__).with_name('protocol.py'))
_protocol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_protocol)
ProtocolError, digest_json = _protocol.ProtocolError, _protocol.digest_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_registration(path, train_path, val_path, protocol):
    path = Path(path)
    match = re.fullmatch(r'scpp_regis_(1|5)_(10|20|30|40|50)\.txt', path.name)
    if not match:
        raise ProtocolError('Not a supported official registration filename')
    shot, seed = map(int, match.groups())
    train = set(Path(train_path).read_text(encoding='utf-8').splitlines())
    val = set(Path(val_path).read_text(encoding='utf-8').splitlines())
    if '' in train or '' in val or train & val:
        raise ProtocolError('Invalid or overlapping scene split')
    allowed_raw = protocol['target_novel_raw_to_internal']
    by_class = {int(c): [] for c in allowed_raw}
    entries, chunks = [], set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        parts = line.split('\t')
        if len(parts) != 2 or not parts[0].isdigit():
            raise ProtocolError('Malformed registration line %d' % number)
        raw = int(parts[0])
        rel = PurePosixPath(parts[1])
        if len(rel.parts) != 2 or rel.parts[0] != 'train_grid1mm_chunk6x6_stride3x3':
            raise ProtocolError('Registration is not a target train chunk')
        if '..' in rel.parts or str(raw) not in allowed_raw:
            raise ProtocolError('Invalid path or unauthorized class')
        parsed = re.fullmatch(r'([0-9a-f]{10})_(\d+)', rel.name)
        if not parsed:
            raise ProtocolError('Invalid chunk identifier')
        parent = parsed.group(1)
        if parent not in train or parent in val:
            raise ProtocolError('Support chunk parent outside target train split')
        if str(rel) in chunks:
            raise ProtocolError('Official registration repeats a chunk')
        chunks.add(str(rel))
        by_class[raw].append(parent)
        entries.append(dict(scene=rel.name, parent_scene=parent, chunk=int(parsed.group(2)),
                            relative_path=str(rel), raw_class_id=raw,
                            internal_class_id=allowed_raw[str(raw)], shot=shot, trial=seed // 10))
    if any(len(parents) != shot for parents in by_class.values()):
        raise ProtocolError('Shot count differs from official class budget')
    result = dict(shot=shot, trial=seed // 10, seed=seed, entries=entries,
                  entry_count=len(entries), parent_scene_count=len({e['parent_scene'] for e in entries}),
                  train_scene_count=len(train), val_scene_count=len(val), train_val_overlap=[],
                  within_class_parent_repeats={str(c): shot - len(set(parents))
                                               for c, parents in by_class.items() if len(set(parents)) < shot},
                  registration_sha256=sha(path), train_split_sha256=sha(train_path),
                  val_split_sha256=sha(val_path), protocol_sha256=protocol['protocol_sha256'],
                  shot_unit='official chunk; repeated parent scenes are recorded, not silently removed',
                  labels_opened=False, gpu_used=False)
    result['manifest_sha256'] = digest_json(result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registration', required=True)
    ap.add_argument('--train-split', required=True)
    ap.add_argument('--val-split', required=True)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding='utf-8'))
    result = parse_registration(args.registration, args.train_split, args.val_split, protocol)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Refuse overwrite of registration audit')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('shot','trial','entry_count','parent_scene_count',
        'train_scene_count','val_scene_count','within_class_parent_repeats','labels_opened','manifest_sha256')}, indent=2))


if __name__ == '__main__':
    main()
