"""Hash-bound experiment inputs and fresh outputs for the readout objective study."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
GPU_UUID = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))


def write_json(path, value, replace=False):
    path = Path(path)
    if replace:
        temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(str(temporary), str(path))
    else:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')


def write_npz(path, **arrays):
    import numpy as np
    need(all(np.asarray(v).dtype.kind != 'O' for v in arrays.values()), 'unsafe array')
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def bind(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == expected, 'SHA mismatch: ' + str(path))


def verify_seal(folder, expected):
    folder = Path(folder)
    need(folder.is_dir() and not folder.is_symlink(), 'sealed directory')
    bind(folder / 'seal.json', expected)
    seal = read_json(folder / 'seal.json')
    need(seal.get('status') == 'complete', 'incomplete seal')
    for relative, digest in seal['files'].items():
        rel = PurePosixPath(relative)
        need(not rel.is_absolute() and '..' not in rel.parts, 'invalid member')
        bind(folder / relative, digest)
    return seal


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest(path, expected):
    path = Path(path)
    need(path == ROOT / 'plans_v1/manifest.json', 'manifest path')
    bind(path, expected)
    value = read_json(path)
    need(value['root'] == str(ROOT), 'root identity')
    for relative, digest in value['code'].items():
        bind(ROOT / relative, digest)
    for item in value['documents']:
        bind(ROOT / item['path'], item['sha256'])
    bind(value['ledger']['path'], value['ledger']['sha256'])
    bind(ROOT / 'preflight/asset_inventory.json', value['inventory_sha256'])
    bind(ROOT / 'preflight/numerical_preflight.json', value['preflight_sha256'])
    for path, digest in value['upstream_inference_dependencies'].items():
        bind(path, digest)
    return value


def setup_gpu():
    import subprocess
    need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and
         os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'only physical GPU7 is allowed')
    actual = subprocess.check_output(['nvidia-smi', '-i', '7', '--query-gpu=uuid',
                                      '--format=csv,noheader'], text=True).strip()
    need(actual == GPU_UUID, 'GPU7 UUID mismatch')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        need(os.environ.get(key) == '4', 'CPU4 environment required')
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    need(torch.cuda.device_count() == 1, 'one GPU visible required')
    return 'cuda:0'


def parser(stage):
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--scope', choices=('d12', 'c24'), default='d12')
    p.add_argument('--seed', type=int, choices=(20261106, 20261107), default=20261106)
    p.set_defaults(stage=stage)
    return p


def build(args):
    value = manifest(args.manifest, args.manifest_sha256)
    ledger = read_json(value['ledger']['path'])
    need(args.key in value['assets'] and args.key in ledger['entries'], 'key not declared')
    entry = ledger['entries'][args.key]
    lists = read_json(ROOT / 'plans_v1/dev_scene_lists.json')
    scenes = lists['datasets'][entry['dataset']][args.scope]
    need(set(scenes) <= set(entry['query_scenes']), 'query inventory mismatch')
    out = Path(args.out_dir)
    need(out.parent == ROOT / 'runs' and out.name.startswith(args.key + '_'), 'output path')
    need(not out.exists(), 'refuse existing output: ' + str(out))
    out.mkdir()
    return {'entry': entry, 'asset': value['assets'][args.key], 'key': args.key,
            'out': out, 'manifest': value, 'manifest_sha256': args.manifest_sha256,
            'scope': args.scope, 'seed': args.seed, 'stage': args.stage, 'scenes': scenes,
            'started': __import__('time').time()}


def seal(ctx, paths, inputs):
    values = {str(p): sha(ctx['out'] / p) for p in paths}
    value = {'schema_version': 1, 'status': 'complete', 'stage': ctx['stage'], 'key': ctx['key'],
             'scope': ctx['scope'], 'seed': ctx['seed'], 'manifest_sha256': ctx['manifest_sha256'],
             'inputs': inputs, 'files': values}
    write_json(ctx['out'] / 'seal.json', value)


def progress(ctx, done, total, message):
    write_json(ctx['out'] / 'progress.json', {'done': done, 'total': total, 'message': message,
               'started': ctx['started'], 'updated': __import__('time').time()}, replace=True)


def failure(ctx, error):
    import traceback
    write_json(ctx['out'] / 'terminal.json', {'status': 'failed', 'error': str(error),
               'traceback': traceback.format_exc()}, replace=True)
