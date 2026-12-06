#!/usr/bin/env python3
"""Compare two externally sealed diagnostic probes and limited saved references."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

SCENE = 'scene0552_01'
N = 91978
SEED = 20261106
CHUNK = 1024
MEMBERS = {'source.npz', 'raw.npz', 'final.npz', 'input_identity.json', 'runtime.json', 'trace.json', 'cost.json'}
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
REFERENCE_SHA = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
FAILED_SHA = '3ef1aa967125c04684cb15bcae74da584b39127e73ef3b172fce3be60b6b31d6'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
WORKER_SHA = 'b63a0b0b7deb60a2a8d190e10818c4ff77d73162d39b44873826221c443ad51e'
HISTORICAL_ROWS = (11485, 21982, 25804, 38166, 54282, 55558, 79136, 89625)
SELECT_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
FIXED = dict(plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='b2d615cec03eab83eb888563ebb9dfed093119bfbe73f2dc33564e7f88573f16',
    fee_worker='79c3043251e9ef13b15965bf8d84fb778885f3eddc0424baa0aa7161a5eba2d2',
    fee_reference='5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    full_worker='4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    selection_seal='9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa',
    reference_prediction=REFERENCE_SHA)
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and HEX.fullmatch(expected) and path.is_file() and not path.is_symlink()
         and digest(path) == expected, 'missing file or SHA mismatch: ' + str(path))


def read(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            need(k not in result, 'duplicate JSON key: ' + k)
            result[k] = v
        return result
    with path.open(encoding='utf-8') as f:
        return json.load(f, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON constant: ' + x)))


def sealed_probe(directory, expected, probe):
    need(not directory.is_symlink(), 'symlink probe directory')
    path = directory / 'probe_seal.json'; bind(path, expected)
    seal = read(path); files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'parity'
         and seal.get('probe') == probe and seal.get('seed') == SEED and seal.get('scene') == SCENE
         and seal.get('query_labels_read') is False and type(seal.get('parity_passed')) is bool
         and isinstance(files, dict) and set(files) == MEMBERS, 'probe seal identity')
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict) and all(inputs.get(k) == v for k, v in FIXED.items())
         and inputs.get('worker') == WORKER_SHA
         and inputs.get('selection_files', {}).get('selection.json') == SELECT_JSON_SHA
         and inputs.get('selection_files', {}).get('models.npz') == MODELS_SHA
         and isinstance(inputs.get('selection_inputs'), dict), 'probe inputs')
    for name, sha in files.items():
        bind(directory / name, sha)
    bind(path, expected)
    return seal


def load_npz(path, keys):
    with np.load(path, allow_pickle=False) as d:
        need(len(d.files) == len(keys) and set(d.files) == set(keys), 'NPZ fields: ' + str(path))
        return {key: d[key].copy() for key in keys}


def scene_axis(data):
    need(data['scene'].shape == () and data['scene'].dtype.kind == 'U' and str(data['scene']) == SCENE
         and data['point_id'].dtype == np.int64 and data['point_id'].shape == (N,)
         and np.array_equal(data['point_id'], np.arange(N, dtype=np.int64)), 'scene point axis')


def probabilities(value):
    need(value.dtype == np.float32 and value.shape == (N, 57) and np.isfinite(value).all()
         and np.all((value >= 0) & (value <= 1))
         and np.allclose(value.sum(1, dtype=np.float64), 1, rtol=0, atol=1e-5), 'probability schema')


def load_probe(directory, seal):
    source = load_npz(directory / 'source.npz', ('scene', 'point_id', 'feat', 'prob'))
    raw = load_npz(directory / 'raw.npz', ('valid', 'scores'))
    final = load_npz(directory / 'final.npz', ('scene', 'point_id', 'prob', 'pred'))
    scene_axis(source); scene_axis(final)
    feat, valid, score = source['feat'], raw['valid'], raw['scores']
    need(feat.dtype == np.float32 and feat.shape == (N, 256) and valid.dtype == np.bool_ and valid.shape == (N,)
         and score.dtype == np.float64 and score.shape == (N, 57) and np.isfinite(score[valid]).all()
         and np.all(score[~valid] == 0), 'feature/score schema')
    finite = np.isfinite(feat).all(1)
    norms = np.zeros(N, np.float64)
    norms[finite] = np.linalg.norm(feat[finite].astype(np.float64), axis=1)
    expected_valid = finite & np.isfinite(norms) & (norms > 0)
    need(np.array_equal(valid, expected_valid) and np.isfinite(feat[valid]).all(), 'raw validity')
    probabilities(source['prob']); probabilities(final['prob'])
    need(final['pred'].dtype == np.uint8 and final['pred'].shape == (N,) and np.all(final['pred'] < 57)
         and np.array_equal(final['pred'], final['prob'].argmax(1))
         and final['prob'][~valid].tobytes() == source['prob'][~valid].tobytes(), 'final prediction/fallback')
    identity, runtime, trace, cost = (read(directory / x) for x in ('input_identity.json', 'runtime.json', 'trace.json', 'cost.json'))
    need(isinstance(identity, dict) and isinstance(runtime, dict) and isinstance(trace, dict) and isinstance(cost, dict), 'probe metadata')
    need(identity.get('inputs') == seal['inputs'] and identity.get('inference_seed') == SEED
         and identity.get('physical_gpu') == 7 and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('historical_prediction_sha256') == FAILED_SHA and identity.get('query_labels_read') is False
         and identity.get('support_point_labels_read') is False, 'probe input identity')
    need(runtime.get('physical_gpu') == 7 and runtime.get('inference_seed') == SEED
         and runtime.get('query_labels_read') is False and runtime.get('source_model_forward_executed') is True
         and cost.get('query_labels_read') is False and cost.get('source_model_forward_executed') is True
         and cost.get('diagnostic_not_formal_cost') is True
         and all(type(cost.get(k)) is int and cost[k] == 0 for k in
                 ('fit_count', 'closed_form_solve_count', 'temperature_fit_count', 'source_model_update_count')),
         'probe runtime and cost identity')
    scope = runtime.get('scope')
    need(isinstance(scope, dict) and scope.get('physical_gpu') == 7 and scope.get('gpu_index') == 0
         and scope.get('cpu_threads') == 4 and scope.get('matmul_tf32') is False
         and scope.get('cudnn_tf32') is False and isinstance(runtime.get('baseline'), dict), 'runtime backend scope')
    summary = read(directory / 'summary.json')
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('status') == 'completed' and summary.get('stage') == 'parity'
         and summary.get('probe') == seal['probe'] and summary.get('seed') == SEED
         and summary.get('scene') == SCENE and summary.get('scene_count') == 1
         and summary.get('parity_passed') is seal['parity_passed']
         and summary.get('probe_seal_sha256') == digest(directory / 'probe_seal.json')
         and summary.get('query_labels_read') is False and summary.get('source_model_forward_executed') is True,
         'unsealed probe completion summary')
    return dict(source=source, raw=raw, final=final, identity=identity, runtime=runtime, trace=trace, cost=cost, seal=seal)


def compare_array(left, right, mask=None):
    need(left.shape == right.shape and left.dtype == right.dtype and left.ndim >= 1, 'comparison shape')
    count_elements = count_rows = byte_elements = byte_rows = 0
    max_abs = 0.0; first = []; nonfinite_mismatches = 0; checked = 0
    for start in range(0, len(left), CHUNK):
        stop = min(start + CHUNK, len(left))
        indices = np.arange(start, stop)
        if mask is not None:
            chosen = mask[start:stop]
            indices = indices[chosen]
            a, b = left[start:stop][chosen], right[start:stop][chosen]
        else:
            a, b = left[start:stop], right[start:stop]
        if not len(indices):
            continue
        checked += len(indices)
        a = np.ascontiguousarray(a); b = np.ascontiguousarray(b)
        numeric = np.not_equal(a, b)
        if a.dtype.kind == 'f':
            numeric &= ~(np.isnan(a) & np.isnan(b))
        byte_diff = np.any(a.view(np.uint8).reshape(a.shape + (a.dtype.itemsize,)) !=
                           b.view(np.uint8).reshape(b.shape + (b.dtype.itemsize,)), axis=-1)
        numeric_rows = numeric.reshape(len(a), -1).any(1)
        byte_diff_rows = byte_diff.reshape(len(a), -1).any(1)
        count_elements += int(numeric.sum()); count_rows += int(numeric_rows.sum())
        byte_elements += int(byte_diff.sum()); byte_rows += int(byte_diff_rows.sum())
        first.extend(indices[byte_diff_rows][:max(0, 32-len(first))].tolist())
        if a.dtype.kind in 'fiu':
            aa, bb = a.astype(np.float64), b.astype(np.float64)
            finite = np.isfinite(aa) & np.isfinite(bb)
            nonfinite_mismatches += int(np.count_nonzero(numeric & ~finite))
            if finite.any():
                max_abs = max(max_abs, float(np.max(np.abs(aa[finite] - bb[finite]))))
        elif a.dtype.kind == 'b' and numeric.any():
            max_abs = 1.0
    return dict(checked_rows=checked, numeric_mismatch_elements=count_elements, numeric_mismatch_rows=count_rows,
                byte_mismatch_elements=byte_elements, byte_mismatch_rows=byte_rows,
                exact_bytes=(byte_elements == 0), max_abs_finite=max_abs,
                nonfinite_numeric_mismatches=nonfinite_mismatches, first_mismatched_rows=first)


def recorded_prob_sha(prob):
    need(prob.dtype == np.dtype('<f4') or (prob.dtype == np.float32 and np.little_endian), 'probability byte order')
    return hashlib.sha256(np.ascontiguousarray(prob).tobytes()).hexdigest()


def reference_load(directory):
    path = directory / 'prediction_seal.json'; bind(path, REFERENCE_SHA)
    seal = read(path); files = seal.get('files'); rows = seal.get('scene_predictions'); inputs = seal.get('inputs')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('selection_seal') == FIXED['selection_seal'] and seal.get('query_labels_read') is False
         and seal.get('no_full_probability_saved') is True and isinstance(files, dict) and len(files) == 939
         and isinstance(rows, list) and len(rows) == 312 and isinstance(inputs, dict), 'reference identity')
    for k in ('plan', 'full_reference', 'adapter_worker', 'core', 'cache_worker', 'extractor', 'config', 'checkpoint', 'selection_seal'):
        need(inputs.get(k) == FIXED[k], 'reference input ' + k)
    need(inputs.get('worker') == FIXED['full_worker'], 'reference worker')
    need(isinstance(inputs.get('selection_files'), dict) and isinstance(inputs.get('selection_inputs'), dict), 'reference selection metadata')
    match = [row for row in rows if row.get('scene') == SCENE]
    need(len(match) == 1 and match[0].get('points') == N, 'reference scene')
    names = {'prediction': 'predictions_' + SCENE + '.npz', 'sample': 'sample_' + SCENE + '.npz',
             'checks': 'checks_' + SCENE + '.json'}
    row = match[0]
    need(row.get('paths') == names and row.get('sha256') == {k: files.get(v) for k, v in names.items()}, 'reference paths')
    verified = {}
    for name in list(names.values()) + ['input_identity.json', 'runtime.json', 'cost.json']:
        bind(directory / name, files.get(name)); verified[name] = files[name]
    identity = read(directory / 'input_identity.json')
    need(identity.get('inputs') == inputs and identity.get('source_model_state_sha256') == MODEL_SHA, 'reference metadata')
    pred = load_npz(directory / names['prediction'], ('scene', 'point_id', 'pred', 'branches'))
    sample = load_npz(directory / names['sample'], ('scene', 'point_id', 'prob', 'branches'))
    scene_axis(pred)
    need(tuple(pred['branches']) == tuple(sample['branches']) == BRANCHES and pred['pred'].dtype == np.uint8
         and pred['pred'].shape == (6, N) and np.all(pred['pred'] < 57)
         and sample['scene'].shape == () and str(sample['scene']) == SCENE
         and sample['point_id'].dtype == np.int64 and np.array_equal(sample['point_id'], np.arange(16))
         and sample['prob'].dtype == np.float32 and sample['prob'].shape == (6, 16, 57)
         and np.isfinite(sample['prob']).all() and np.array_equal(sample['prob'].argmax(2), pred['pred'][:, :16]), 'reference arrays')
    checks = read(directory / names['checks']); hashes = checks.get('probability_sha256')
    need(checks.get('full_probability_saved') is False and isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in hashes.values())
         and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[N, 57]), 'reference probability digests')
    bind(path, REFERENCE_SHA)
    return dict(pred=pred['pred'], sample=sample['prob'], checks=checks, inputs=inputs, members=verified)


def failed_load(path):
    bind(path, FAILED_SHA)
    data = load_npz(path, ('scene', 'point_id', 'pred', 'arm'))
    scene_axis(data)
    need(data['arm'].shape == () and str(data['arm']) == 'raw' and data['pred'].dtype == np.uint8
         and data['pred'].shape == (N,) and np.all(data['pred'] < 57), 'historical failed prediction')
    bind(path, FAILED_SHA)
    return data['pred']


def trace_differences(left, right, prefix=''):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(set(left) | set(right)):
            name = prefix + '.' + key if prefix else key
            if key not in left or key not in right:
                result.append(dict(path=name, first=left.get(key, '<缺失>'), second=right.get(key, '<缺失>')))
            else:
                result.extend(trace_differences(left[key], right[key], name))
        return result
    if isinstance(left, list) and isinstance(right, list):
        result = []
        for i in range(max(len(left), len(right))):
            name = prefix + '[' + str(i) + ']'
            if i >= len(left) or i >= len(right):
                result.append(dict(path=name, first=left[i] if i < len(left) else '<缺失>',
                                   second=right[i] if i < len(right) else '<缺失>'))
            else:
                result.extend(trace_differences(left[i], right[i], name))
        return result
    return [] if type(left) is type(right) and left == right else [dict(path=prefix, first=left, second=right)]


def validate_probe_trace(probe, reference, failed, computed):
    trace, cost, valid = probe['trace'], probe['cost'], probe['raw']['valid']
    need(trace.get('scene') == SCENE and trace.get('seed') == SEED and trace.get('query_labels_read') is False,
         'trace identity')
    def rng(value, startup=False):
        need(isinstance(value, dict) and set(value) == {'python', 'numpy', 'torch_cpu', 'torch_cuda'}, 'RNG keys')
        for k, v in value.items():
            if startup and k in ('torch_cpu', 'torch_cuda'):
                need(v is None, 'process-start torch RNG must be absent')
            else:
                need(isinstance(v, str) and HEX.fullmatch(v), 'invalid RNG digest: ' + k)
    rng(trace.get('process_start_rng'), startup=True)
    for key in ('torch_import_rng', 'model_built_rng', 'dataset_before_rng', 'dataset_after_rng',
                'extraction_before_rng', 'extraction_after_rng'):
        rng(trace.get(key))
    need(trace['dataset_before_rng'] == trace['dataset_after_rng'], 'dataset changed outer RNG')
    geometry = trace.get('geometry_before')
    need(isinstance(geometry, dict) and set(geometry) == {'coord', 'color', 'normal'}
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in geometry.values())
         and geometry == trace.get('geometry_after') == reference['checks'].get('geometry_sha256')
         and trace.get('model_before') == trace.get('model_after') == MODEL_SHA, 'trace geometry/model')
    fragments = trace.get('fragments'); timing = trace.get('extractor_timings'); extract = trace.get('extractor_checks')
    need(isinstance(fragments, list) and len(fragments) > 0 and isinstance(timing, dict)
         and type(timing.get('fragments')) is int and len(fragments) == timing['fragments']
         and cost.get('source_forward_attempted') == cost.get('source_forward_fragment_calls') == len(fragments)
         and isinstance(extract, dict) and extract.get('same_forward') is True
         and extract.get('query_gt_loaded') is False and extract.get('point_id_is_raw_row') is True
         and extract.get('raw_points') == N and extract.get('amp') is False, 'fragment/extraction identity')
    for index, item in enumerate(fragments, 1):
        need(isinstance(item, dict) and set(item) == {'index', 'rng_before', 'rng_after'}
             and item['index'] == index, 'fragment ordering')
        rng(item['rng_before']); rng(item['rng_after'])
    need(trace.get('invalid_feature_count') == int((~valid).sum()), 'invalid feature count')
    score, passed = trace.get('cpu_gpu_first16_score_max_abs'), trace.get('cpu_gpu_first16_score_passed')
    if not valid[:16].any():
        need(score is None and passed is None, 'empty CPU/GPU sample')
    else:
        need(type(score) in (int, float) and math.isfinite(score) and score >= 0
             and type(passed) is bool and passed == (score <= 1e-8), 'CPU/GPU score')
    refs = trace.get('reference')
    need(isinstance(refs, dict) and set(refs) == {'source', 'original_linear'}, 'reference trace')
    for branch, label, sample, sha_value, sha_match in (
        ('source', 'source_label', 'source_sample', 'source_probability_sha256', 'source_sha_matches_recorded_reference'),
        ('original_linear', 'raw_label', 'raw_sample', 'raw_probability_sha256', 'raw_sha_matches_recorded_reference')):
        r = refs[branch]
        need(isinstance(r, dict)
             and r.get('reference_prediction_exact') is computed[label]['exact_bytes']
             and r.get('reference_prediction_difference_count') == computed[label]['numeric_mismatch_rows']
             and r.get('reference_sample_exact') is computed[sample]['exact_bytes']
             and r.get('reference_probability_sha_exact') is computed[sha_match]
             and r.get('probability_sha256') == computed[sha_value]
             and r.get('reference_probability_sha256') == reference['checks']['probability_sha256'][branch], 'recorded reference comparison')
    historical = trace.get('historical_eight')
    expected_rows = [dict(point_id=i, reference=int(reference['pred'][2, i]), historical=int(failed[i]),
                          probe=int(probe['final']['pred'][i]),
                          probe_matches_historical=bool(probe['final']['pred'][i] == failed[i])) for i in HISTORICAL_ROWS]
    need(isinstance(historical, dict) and historical.get('sha256') == FAILED_SHA
         and historical.get('rows') == expected_rows, 'recorded eight historical points')
    reference_ok = all(refs[branch][key] for branch in refs for key in
                       ('reference_prediction_exact', 'reference_sample_exact', 'reference_probability_sha_exact'))
    expected_parity = bool(reference_ok and (score is None or score <= 1e-8))
    need(probe['seal']['parity_passed'] is expected_parity, 'recorded parity flag')


def history_comparison(probe, reference, failed):
    src = probe['source']['prob']; final = probe['final']; p0 = recorded_prob_sha(src); fp = recorded_prob_sha(final['prob'])
    ref = reference['pred']; samples = reference['sample']; hashes = reference['checks']['probability_sha256']
    return dict(source_label=compare_array(src.argmax(1).astype(np.uint8), ref[0]),
                source_sample=compare_array(src[:16], samples[0]), source_probability_sha256=p0,
                source_sha_matches_recorded_reference=p0 == hashes['source'],
                raw_label=compare_array(final['pred'], ref[2]), raw_sample=compare_array(final['prob'][:16], samples[2]),
                raw_probability_sha256=fp, raw_sha_matches_recorded_reference=fp == hashes['original_linear'],
                versus_failed_label=compare_array(final['pred'], failed))


def report(result):
    layers = (('源特征', 'source_feature'), ('源概率', 'source_probability'), ('有效掩码', 'valid_mask'),
              ('共同有效分数', 'common_valid_scores'), ('最终概率', 'final_probability'), ('最终标签', 'final_prediction'))
    lines = ['# 双进程定位：保存结果比较', '', '## 两次诊断',
             '| 层 | 字节完全相等 | 不同元素数 | 不同原点行数 | 有限最大绝对差 | 前 32 个不同行 |',
             '|---|---|---:|---:|---:|---|']
    for title, key in layers:
        x = result['between_probes'][key]
        lines.append('| {} | {} | {} | {} | {:.9g} | {} |'.format(title, '是' if x['exact_bytes'] else '否',
            x['byte_mismatch_elements'], x['byte_mismatch_rows'], x['max_abs_finite'], ', '.join(map(str, x['first_mismatched_rows'])) or '无'))
    lines += ['', '共同有效行分数只比较两次均有效的行；无效占位及有效掩码另行记录，数值和字节比较可能因有符号零等不同。',
              '最早可观察差异：{}。'.format(result['earliest_observable']), '', '## 与历史保存参考比较']
    for name, item in result['reference_comparison'].items():
        lines.append('{}：对 full06 源标签差 {} 行、raw 标签差 {} 行；源/最终完整概率哈希匹配记录为 {}/{}；对历史失败标签差 {} 行。'.format(
            name, item['source_label']['byte_mismatch_rows'], item['raw_label']['byte_mismatch_rows'],
            item['source_sha_matches_recorded_reference'], item['raw_sha_matches_recorded_reference'], item['versus_failed_label']['byte_mismatch_rows']))
    lines += ['', '历史失败预测相对 full06 raw 的差异为 {} 行；详细索引、样本及哈希见 comparison.json。'.format(
        result['failed_vs_reference']['byte_mismatch_rows']),
        '两次 trace 全字段比较共 {} 处不同，具体路径和原始值见 comparison.json；这本身不证明差异原因。'.format(len(result['trace_differences'])),
        '', '## 边界',
        '原费用 raw 失败并未保存完整源特征、源概率或分数，因此不能定位历史失败最早发生层，也不能用新实验结果证明或排除其根因。',
        '如果两次 probe 完全一致，只能说本次未复现，不代表历史偶发问题不存在。诊断插桩的耗时不作为合法单臂费用。',
        '本报告仅对 14 个 probe 封存成员及当前参考场景所需成员做本地核验；未读 GT、加载 checkpoint、执行模型、GPU 或拟合。full06 未保存全概率，摘要只能比较当前完整概率的哈希与历史记录，无法恢复历史概率。']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('first-dir', 'first-seal-sha256', 'second-dir', 'second-seal-sha256', 'reference-dir', 'failed-prediction', 'out-dir'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    first, second, refdir, failed_path, out = (Path(x).resolve() for x in
        (args.first_dir, args.second_dir, args.reference_dir, args.failed_prediction, args.out_dir))
    need(not out.exists() and all(not overlaps(out, x) for x in (first, second, refdir, failed_path))
         and not overlaps(first, second), 'fresh non-overlapping output required')
    seals = (sealed_probe(first, args.first_seal_sha256, 1), sealed_probe(second, args.second_seal_sha256, 2))
    need(seals[0]['inputs'] == seals[1]['inputs'], 'probe inputs differ')
    probes = (load_probe(first, seals[0]), load_probe(second, seals[1]))
    reference = reference_load(refdir); failed = failed_load(failed_path)
    need(all(probe['seal']['inputs'][key] == reference['inputs'][key]
             for probe in probes for key in ('selection_files', 'selection_inputs')), 'reference selection mismatch')
    failed_vs_reference = compare_array(failed, reference['pred'][2])
    need(failed_vs_reference['first_mismatched_rows'] == list(HISTORICAL_ROWS)
         and failed_vs_reference['byte_mismatch_rows'] == 8, 'historical eight labels')
    a, b = probes
    common = a['raw']['valid'] & b['raw']['valid']
    comparisons = dict(source_feature=compare_array(a['source']['feat'], b['source']['feat']),
        source_probability=compare_array(a['source']['prob'], b['source']['prob']),
        valid_mask=compare_array(a['raw']['valid'], b['raw']['valid']),
        common_valid_scores=compare_array(a['raw']['scores'], b['raw']['scores'], common),
        both_invalid_scores=compare_array(a['raw']['scores'], b['raw']['scores'], ~a['raw']['valid'] & ~b['raw']['valid']),
        final_probability=compare_array(a['final']['prob'], b['final']['prob']),
        final_prediction=compare_array(a['final']['pred'], b['final']['pred']))
    first_diff = next((label for key, label in (('source_feature', '源特征'), ('source_probability', '源概率'),
        ('valid_mask', '有效掩码'), ('common_valid_scores', '共同有效分数'), ('final_probability', '最终概率'),
        ('final_prediction', '最终标签')) if not comparisons[key]['exact_bytes']), '未发现，未复现可观察数组差异')
    history = {name: history_comparison(probe, reference, failed) for name, probe in zip(('probe1', 'probe2'), probes)}
    for name, probe in zip(('probe1', 'probe2'), probes):
        validate_probe_trace(probe, reference, failed, history[name])
    result = dict(schema_version=1, probe_seal_sha256=[args.first_seal_sha256, args.second_seal_sha256],
        sealed_member_count=14, member_sha256_passed=True, reference_seal_sha256=REFERENCE_SHA,
        reference_member_count=len(reference['members']), failed_prediction_sha256=FAILED_SHA,
        between_probes=comparisons, valid_rows=[int(x['raw']['valid'].sum()) for x in probes],
        common_valid_count=int(common.sum()), both_invalid_count=int((~a['raw']['valid'] & ~b['raw']['valid']).sum()),
        only_first_valid_count=int((a['raw']['valid'] & ~b['raw']['valid']).sum()),
        only_second_valid_count=int((~a['raw']['valid'] & b['raw']['valid']).sum()),
        probe_parity_passed=[x['seal']['parity_passed'] for x in probes], earliest_observable=first_diff,
        reference_comparison=history, failed_vs_reference=failed_vs_reference,
        trace_differences=trace_differences(a['trace'], b['trace']),
        trace_first=a['trace'], trace_second=b['trace'],
        reference_full_probability_independently_reconstructed=False,
        query_gt_read=False, checkpoint_loaded=False, model_forward_executed=False, refit_performed=False)
    body = report(result)
    need(len(body) < 240000 and body.startswith(b'# ') and body.endswith(b'\n'), 'report size')
    sealed_probe(first, args.first_seal_sha256, 1); sealed_probe(second, args.second_seal_sha256, 2)
    bind(refdir / 'prediction_seal.json', REFERENCE_SHA)
    for name, value in reference['members'].items():
        bind(refdir / name, value)
    bind(failed_path, FAILED_SHA)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'report.md').open('xb') as f:
        f.write(body)
    with (out / 'comparison.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(report=str(out / 'report.md'), comparison=str(out / 'comparison.json'),
                          report_bytes=len(body), sealed_member_count=14), ensure_ascii=False))


if __name__ == '__main__':
    main()
