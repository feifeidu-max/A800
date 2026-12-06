"""Hash-bound inputs and fresh stage outputs for four-setting raw validation."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re

ROOT = Path("/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2")
REPO = Path("/chencen005/users/duqifei/work2_recovery_20261118_v1/repo")
SEEDS = (20261106, 20261107)
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def bind(path, expected):
    path = Path(path)
    need(isinstance(expected, str) and HEX.fullmatch(expected) and path.is_file()
         and not path.is_symlink() and sha(path) == expected, 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            need(key not in out, 'duplicate JSON key: ' + key)
            out[key] = value
        return out
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def write_json(path, value, replace=False):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid())) if replace else path
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(str(temporary), str(path))


def write_npz(path, arrays):
    import numpy as np
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'unsafe NPZ')
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def _member(folder, relative):
    rel = PurePosixPath(relative)
    need(isinstance(relative, str) and not rel.is_absolute() and rel.parts
         and all(re.fullmatch(r'[\w.-]+', part) and part not in ('.', '..') for part in rel.parts),
         'invalid artifact member')
    folder = Path(folder).resolve()
    path = folder.joinpath(*rel.parts)
    need(path.is_file() and not path.is_symlink() and folder in path.resolve().parents, 'missing artifact member')
    return path


def verify_seal(folder, expected_sha):
    folder = Path(folder)
    need(folder.is_dir() and not folder.is_symlink(), 'invalid sealed directory')
    path = folder / 'seal.json'
    bind(path, expected_sha)
    value = read_json(path)
    need(value.get('schema_version') == 1 and value.get('status') == 'complete'
         and isinstance(value.get('files'), dict) and value['files'], 'incomplete seal')
    for relative, digest in value['files'].items():
        bind(_member(folder, relative), digest)
    bind(path, expected_sha)
    return value


def input_identity(ctx):
    entry = ctx['entry']
    return dict(key=ctx['key'], dataset=entry['dataset'], shot=entry['shot'], regis=entry['regis'],
                manifest_sha256=ctx['manifest_sha256'], ledger_sha256=ctx['ledger_sha256'],
                config_sha256=entry['config_sha256'], checkpoint_sha256=entry['checkpoint_sha256'],
                support_sha256=entry['support_sha256'], source_sha256=entry['source_sha256'],
                query_inventory_sha256=entry['query_inventory_sha256'])


def seal_result(ctx, files, extra):
    out = Path(ctx['out'])
    if isinstance(files, dict):
        values = dict(files)
        for relative, digest in values.items():
            bind(_member(out, relative), digest)
    else:
        values = {str(relative): sha(_member(out, str(relative))) for relative in files}
    need(values and 'seal.json' not in values, 'empty or recursive seal')
    result = dict(schema_version=1, status='complete', stage=ctx['stage'], key=ctx['key'], seed=ctx['seed'],
                  inputs=input_identity(ctx), files=values, extra=extra)
    write_json(out / 'seal.json', result)
    return result


def verify_geometry(entry, scene):
    need(scene in entry['query_scenes'], 'unregistered query scene')
    for field, value in entry['query_geometry'][scene].items():
        need(field in ('coord', 'color', 'normal'), 'invalid query geometry field')
        path = Path(entry['data_root']) / 'val' / scene / (field + '.npy')
        need(path.stat().st_size == value['bytes'], 'query geometry byte count changed')
        bind(path, value['sha256'])


def load_context(args):
    manifest_path = Path(args.manifest)
    need(manifest_path == ROOT / 'plans_v1/manifest.json', 'fixed manifest required')
    bind(manifest_path, args.manifest_sha256)
    manifest = read_json(manifest_path)
    need(manifest.get('schema_version') == 1 and manifest['root'] == str(ROOT), 'manifest identity')
    for relative, digest in manifest['code'].items():
        bind(_member(ROOT / 'bundle_v1', relative), digest)
    ledger_path = ROOT / 'plans_v1/source_ledger.json'
    bind(ledger_path, manifest['ledger_sha256'])
    bind(ROOT / 'protocol_v1.md', manifest['protocol_sha256'])
    ledger = read_json(ledger_path)
    key = args.key
    need(re.fullmatch(r'(sc200|scpp)_k[15]_r[1-5]', key) and key in ledger['entries'], 'invalid source key')
    entry = ledger['entries'][key]
    need(key == '%s_k%d_r%d' % (entry['dataset'], entry['shot'], entry['regis'])
         and entry['num_base'] == 12 and entry['num_classes'] == (57 if entry['dataset'] == 'sc200' else 30),
         'source taxonomy mismatch')
    need(not entry.get('already_completed', False), 'completed source must not be rerun')
    for name in ('config', 'checkpoint', 'support'):
        bind(Path(entry[name + '_path']), entry[name + '_sha256'])
    bind(Path(entry['original_config_path']), entry['config_sha256'])
    for relative, digest in entry['source_sha256'].items():
        bind(REPO / relative, digest)
    need(set(entry['query_geometry']) == set(entry['query_scenes']), 'query inventory mismatch')
    for scene in entry['query_scenes']:
        verify_geometry(entry, scene)
    stage = getattr(args, 'stage', None) or 'evaluate'
    need(stage in ('smoke', 'support', 'select', 'query', 'evaluate'), 'invalid stage')
    gpu_value = getattr(args, 'gpu', None)
    gpu = None if gpu_value in (None, 'none') else int(gpu_value)
    need((gpu in (1, 7) and stage in ('smoke', 'support', 'query'))
         or (gpu is None and stage in ('select', 'evaluate')), 'stage GPU mismatch')
    seed = getattr(args, 'seed', None) or SEEDS[0]
    need(seed in SEEDS and (stage == 'query' or seed == SEEDS[0]), 'invalid stage RNG')
    out = Path(args.out_dir)
    need(out.is_absolute() and out.parent == ROOT / 'runs' and out.name.startswith(key + '_')
         and not out.exists() and not out.is_symlink(), 'fresh source-specific output required')
    out.mkdir(parents=True, exist_ok=False)
    return dict(entry=entry, key=key, root=ROOT, out=out, stage=stage, physical_gpu=gpu, seed=seed,
                manifest=manifest, manifest_sha256=args.manifest_sha256, ledger_sha256=manifest['ledger_sha256'])
