#!/usr/bin/env python3
"""Make and verify a matched FP64/FP16/INT8 update bundle without query labels."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import time
import zipfile

import numpy as np

BASE_KEYS = ('weight', 'temperature', 'alpha', 'vocabulary', 'checkpoint_sha256')
VARIANTS = ('fp64', 'fp16', 'int8')
BRANCHES = ('source', *VARIANTS)
HISTORICAL = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
SMOKE = ('scene0552_01', 'scene0088_01', 'scene0549_01')
SHAPE = (256, 57)
SEED = 20261106
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
OLD_SEAL_SHA = '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12'
OLD_PACK_SHA = '5f47cc5134a332266529fa311ce70637168fd22ac6ff964b41ffcbd7300798e5'
CONFIG_SHA = 'b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound(path, expected):
    buf = path.read_bytes()
    require(digest(buf) == expected, f'byte identity mismatch: {path.name}')
    return buf


def read_json(path):
    return json.loads(path.read_bytes())


def put(path, buf):
    with path.open('xb') as f:
        f.write(buf)


def emit(path, obj):
    put(path, (json.dumps(obj, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def decode(path, variant):
    require(variant in VARIANTS, 'unsupported storage format')
    keys = set(BASE_KEYS) | ({'scale_f32'} if variant == 'int8' else set())
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == keys and len(z.files) == len(keys), 'package fields')
        arrays = {key: z[key] for key in BASE_KEYS}
        w = arrays['weight']
        dtype = dict(fp64='<f8', fp16='<f2', int8='i1')[variant]
        require(w.shape == SHAPE and w.dtype == np.dtype(dtype) and np.isfinite(w).all(), 'weight axes/dtype')
        for key in ('temperature', 'alpha'):
            require(arrays[key].shape == () and arrays[key].dtype == np.float64, f'{key} axes/dtype')
        require(float(arrays['temperature']) == 0.06221638386260307 and float(arrays['alpha']) == 0.4,
                'calibration differs from the frozen registration')
        voc = arrays['vocabulary']
        require(voc.shape == (57,) and voc.dtype.kind == 'U' and len(set(voc.tolist())) == 57, 'vocabulary axes')
        require(arrays['checkpoint_sha256'].shape == () and str(arrays['checkpoint_sha256']) == CHECKPOINT_SHA,
                'checkpoint companion identity')
        if variant == 'int8':
            s = z['scale_f32']
            require(s.shape == (57,) and s.dtype == np.dtype('<f4') and np.isfinite(s).all()
                    and np.all(s > 0) and np.all(w >= -127), 'bad quantization scale or code')
            restored = w.astype(np.float64) * s.astype(np.float64)[None, :]
        else:
            restored = w.astype(np.float64)
    return arrays, np.asfortranarray(restored)


def compress(buf):
    dst = io.BytesIO()
    with gzip.GzipFile(fileobj=dst, filename='', mode='wb', compresslevel=6, mtime=0) as z:
        z.write(buf)
    return dst.getvalue()


def read_historical(path, history, rows):
    seal = json.loads(bound(path / 'prediction_seal.json', OLD_SEAL_SHA))
    require(seal['status'] == 'sealed' and seal['seed'] == SEED
            and seal['inputs']['plan'] == PLAN_SHA and tuple(seal['branches']) == HISTORICAL
            and seal['query_labels_read'] is False and seal['evaluation_performed'] is False,
            'historical seal identity')
    entries = seal['scene_predictions']
    require(len(entries) == len(rows), 'historical scene count')
    references = {}
    for row, item in zip(rows, entries):
        scene, n = row['scene'], row['points']
        require((item['scene'], item['points']) == (scene, n), 'historical room order')
        require(set(item['paths']) >= {'prediction', 'checks'}, 'historical member keys')
        prob = {}
        labels = {}
        for key, member in (('prediction', f'predictions_{scene}.npz'), ('checks', f'checks_{scene}.json')):
            expected = item['sha256'][key]
            require(item['paths'][key] == member and seal['files'][member] == expected, 'unbound historical member')
            data = bound(path / member, expected)
            if key == 'checks':
                check = json.loads(data)
                require(check['query_labels_read'] is False and check['full_probability_saved'] is False,
                        f'{scene}: historical check')
                for branch, prev in (('source', 'source'), ('fp64', 'linear')):
                    prob[branch] = check['probability_sha256'][prev]
                    require(re.fullmatch(r'[0-9a-f]{64}', prob[branch]), 'invalid probability digest')
            else:
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    p, ids = z['pred'], z['point_id']
                    require(str(z['scene']) == scene and tuple(z['branches']) == HISTORICAL
                            and p.shape == (5, n) and p.dtype == np.uint8 and np.all(p < 57)
                            and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)),
                            f'{scene}: sealed prediction axes')
                    for branch, index in (('source', 0), ('fp64', 2)):
                        labels[branch] = digest(p[index].tobytes())
        references[scene] = {'points': n, 'labels': labels, 'probabilities': prob}
    return references


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--existing', required=True, type=Path)
    ap.add_argument('--historical', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    out, old, hist = args.out, args.existing, args.historical
    source = old / 'readout.npz'
    original = bound(source, OLD_PACK_SHA)
    cfg = bound(old / 'config_inference.py', CONFIG_SHA)
    plan = json.loads(bound(hist / 'scene_plan.json', PLAN_SHA))
    rows = plan['scenes']
    names = [r['scene'] for r in rows]
    require(plan['labels_read'] is False and plan['split'] == 'val' and SEED in plan['source_seeds']
            and len(names) == len(set(names)) == 312 and sum(r['points'] for r in rows) == 49540568
            and set(SMOKE) <= set(names) and all(re.fullmatch(r'scene\d{4}_\d\d', s) for s in names),
            'frozen 312-room manifest identity')
    for row in rows:
        require(type(row['points']) is int and row['points'] > 0 and set(row['geometry']) == {'coord', 'color', 'normal'},
                'unexpected geometry fields')
    base, w = decode(source, 'fp64')
    s = (np.max(np.abs(w), axis=0) / 127.0).astype('<f4')
    s[np.all(w == 0, axis=0)] = 1.0
    require(np.isfinite(s).all() and np.all(s > 0), 'nonrepresentable scale')
    q = np.asfortranarray(np.clip(np.rint(w / s.astype(np.float64)[None, :]), -127, 127).astype('int8'))
    h = np.asfortranarray(w.astype('<f2'))
    require(np.isfinite(h).all(), 'FP16 overflow')

    out.mkdir()
    put(out / 'fp64.npz', original)
    put(out / 'config_inference.py', cfg)
    for variant, arr in (('fp16', h), ('int8', q)):
        payload = dict(base, weight=arr)
        if variant == 'int8':
            payload['scale_f32'] = s
        with (out / f'{variant}.npz').open('xb') as f:
            np.savez(f, **payload)
    ordered_hashes = {}
    measured = {}
    for variant in VARIANTS:
        path = out / f'{variant}.npz'
        arrays, restored = decode(path, variant)
        for key in BASE_KEYS[1:]:
            require(np.array_equal(arrays[key], base[key]) and arrays[key].dtype == base[key].dtype,
                    'non-weight field changed')
        with zipfile.ZipFile(path) as z:
            require(all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()), 'NPZ must be stored as is')
        expected = w if variant == 'fp64' else h.astype(np.float64) if variant == 'fp16' else q.astype(np.float64) * s.astype(np.float64)[None, :]
        require(np.array_equal(restored, expected), 'decoded bytes did not restore the chosen weights')
        error = np.abs(restored - w)
        encoded = path.read_bytes()
        zipped = compress(encoded)
        require(gzip.decompress(zipped) == encoded, 'lossless gzip round-trip failed')
        put(out / f'{variant}.npz.gz', zipped)
        repeats = []
        for _ in range(30):
            start = time.perf_counter_ns()
            decode(path, variant)
            repeats.append((time.perf_counter_ns() - start) / 1e6)
        ordered_hashes[variant] = digest(encoded)
        measured[variant] = {'npz_bytes': len(encoded), 'npz_sha256': digest(encoded),
                             'coefficient_payload_bytes': arrays['weight'].nbytes,
                             'scale_bytes': s.nbytes if variant == 'int8' else 0,
                             'gzip_bytes': len(zipped), 'gzip_sha256': digest(zipped),
                             'gzip_roundtrip_exact': True,
                             'local_cpu_load_and_restore_median_ms': statistics.median(repeats),
                             'local_cpu_load_and_restore_min_ms': min(repeats),
                             'local_cpu_load_and_restore_max_ms': max(repeats),
                             'weight_abs_error_mean': float(error.mean()), 'weight_abs_error_max': float(error.max())}
    for variant, baseline in (('fp16', 'fp64'), ('int8', 'fp64'), ('int8', 'fp16')):
        measured[variant][f'savings_vs_{baseline}'] = {}
        for col in ('npz_bytes', 'gzip_bytes'):
            oldn, newn = measured[baseline][col], measured[variant][col]
            measured[variant][f'savings_vs_{baseline}'][col] = {'bytes': oldn - newn, 'percent': 100 * (oldn - newn) / oldn}
    report = {'schema': 'hcis_sgca_int8_package_report_v1', 'scope': 'ScanNet200 5-shot regis1 one decision update',
              'transport': 'same ZIP_STORED NPZ representation; optional gzip level 6 with zero mtime and no filename',
              'cpu_load_repeats': 30, 'cpu_load_scope': 'local warm files; Python NPZ read, validate and restore FP64 once',
              'temperature': float(base['temperature']), 'alpha': float(base['alpha']), 'weight_shape': list(SHAPE),
              'checked_checkpoint_sha256': CHECKPOINT_SHA, 'formats': measured}
    emit(out / 'package_report.json', report)
    print(json.dumps({k: {x: m[x] for x in ('npz_bytes', 'gzip_bytes')} for k, m in measured.items()}), flush=True)

    refs = read_historical(hist / 'full_seed20261106_attempt1_fetch1/artifacts', hist, rows)
    inputs = {'schema': 'hcis_sgca_int8_inputs_v1', 'seed': SEED, 'branches': list(BRANCHES),
              'scene_plan_sha256': PLAN_SHA, 'archive_reference_seal_sha256': OLD_SEAL_SHA,
              'historical_prediction_and_check_files_verified': 2 * len(rows),
              'checkpoint_sha256': CHECKPOINT_SHA, 'model_state_sha256': MODEL_SHA,
              'extractor_sha256': plan['extractor_sha256'], 'registration_sha256': plan['registration_sha256'],
              'recipe_sha256': CONFIG_SHA, 'packages_sha256': ordered_hashes,
              'pack_report_sha256': file_sha(out / 'package_report.json'), 'probes': list(SMOKE),
              'predeclared_gates': {'raw_reduction_vs_fp64_percent_at_least': 75,
                                    'raw_reduction_vs_fp16_percent_at_least': 30,
                                    'hm_drop_points_at_most': 0.10, 'novel_drop_points_at_most': 0.20},
              'references': refs, 'scenes': rows}
    emit(out / 'experiment_inputs.json', inputs)
    print(f'BIND {len(refs)} frozen paired references, inputs={file_sha(out / "experiment_inputs.json")}', flush=True)


if __name__ == '__main__':
    main()
