#!/usr/bin/env python3
"""Report six sealed single-arm costs, without GT, GPU, forward or fitting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE = ROOT / '实验记录' / '20261108_feature_preprocess_full' / 'full_seed20261106_attempt1_fetch1' / 'artifacts'
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)
ARMS = ('source_with_features', 'raw', 'cl2')
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
BRANCH = dict(source_with_features='source', raw='original_linear', cl2='support_selected')
ORDER = ((1, ARMS[0]), (1, ARMS[1]), (1, ARMS[2]), (2, ARMS[2]), (2, ARMS[1]), (2, ARMS[0]))
SEED = 20261106
REFERENCE_SHA = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
SELECTION_JSON_SHA = '8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27'
MODELS_SHA = 'dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
FIXED = dict(plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='9c7b6901d7753eecbb70e4a97b0770d26a65629a8efe7f1770a5fcf6a86d50f9',
    fee_reference='5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    full_worker='4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    selection_seal=SELECTION_SHA, reference_prediction=REFERENCE_SHA)
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and HEX.fullmatch(digest) and path.is_file() and not path.is_symlink()
         and sha(path) == digest, 'missing file or SHA mismatch: ' + str(path))


def read(path):
    def unique(pairs):
        result = {}
        for k, value in pairs:
            need(k not in result, 'duplicate JSON key: ' + k)
            result[k] = value
        return result
    with path.open(encoding='utf-8') as f:
        return json.load(f, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON constant: ' + x)))


def name_of(round_no, arm):
    return 'cost_round{}_{}_attempt1'.format(round_no, arm)


def paths_for(scene):
    return dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                checks='checks_' + scene + '.json')


def expected_files():
    return {'input_identity.json', 'runtime.json', 'cost.json'} | {
        name for scene in SCENES for name in paths_for(scene).values()}


def reference_load(directory):
    seal_path = directory / 'prediction_seal.json'
    bind(seal_path, REFERENCE_SHA)
    seal = read(seal_path)
    inputs, files, rows, scenes = (seal.get(k) for k in ('inputs', 'files', 'scene_predictions', 'scenes'))
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and tuple(seal.get('branches', ())) == BRANCHES
         and seal.get('selection_seal') == SELECTION_SHA and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and isinstance(inputs, dict) and isinstance(files, dict) and len(files) == 939
         and isinstance(scenes, list) and len(scenes) == len(set(scenes)) == 312
         and isinstance(rows, list) and [r.get('scene') for r in rows] == scenes, 'reference seal identity')
    for key in ('plan', 'full_reference', 'adapter_worker', 'core', 'cache_worker', 'extractor', 'config', 'checkpoint', 'selection_seal'):
        need(inputs.get(key) == FIXED[key], 'reference input ' + key)
    need(inputs.get('worker') == FIXED['full_worker'] and inputs.get('selection_files', {}).get('selection.json') == SELECTION_JSON_SHA
         and inputs.get('selection_files', {}).get('models.npz') == MODELS_SHA, 'reference selection identity')
    selected = {row['scene']: row for row in rows}
    verified = {}
    for name in ('input_identity.json', 'runtime.json', 'cost.json'):
        bind(directory / name, files.get(name)); verified[name] = files[name]
    identity = read(directory / 'input_identity.json')
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == SEED
         and identity.get('source_model_state_sha256') == MODEL_SHA and identity.get('query_labels_read') is False,
         'reference metadata')
    values = {}
    for scene, n in zip(SCENES, POINTS):
        row = selected.get(scene, {}); paths = paths_for(scene)
        need(row.get('points') == n and row.get('paths') == paths and set(row.get('sha256', {})) == set(paths)
             and all(files.get(name) == row['sha256'][k] for k, name in paths.items()), 'reference scene binding')
        for name in paths.values():
            bind(directory / name, files[name]); verified[name] = files[name]
        with np.load(directory / paths['prediction'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'pred', 'branches'} and d['scene'].shape == ()
                 and d['scene'].dtype.kind == 'U' and str(d['scene']) == scene
                 and d['branches'].dtype.kind == 'U' and tuple(d['branches']) == BRANCHES
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], np.arange(n))
                 and d['pred'].dtype == np.uint8 and d['pred'].shape == (6, n) and np.all(d['pred'] < 57)
                 and np.array_equal(d['pred'][4], d['pred'][5]), 'reference labels')
            pred = d['pred'].copy()
        with np.load(directory / paths['sample'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'prob', 'branches'} and d['scene'].shape == ()
                 and str(d['scene']) == scene and d['scene'].dtype.kind == 'U'
                 and d['branches'].dtype.kind == 'U' and tuple(d['branches']) == BRANCHES
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], np.arange(16))
                 and d['prob'].dtype == np.float32 and d['prob'].shape == (6, 16, 57)
                 and np.isfinite(d['prob']).all() and np.array_equal(d['prob'].argmax(2), pred[:, :16])
                 and d['prob'][4].tobytes() == d['prob'][5].tobytes(), 'reference sample')
            sample = d['prob'].copy()
        checks = read(directory / paths['checks'])
        hashes, geometry = checks.get('probability_sha256'), checks.get('geometry_sha256')
        need(checks.get('full_probability_saved') is False and isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(x, str) and HEX.fullmatch(x) for x in hashes.values())
             and hashes['cl2_linear'] == hashes['support_selected']
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and isinstance(geometry, dict) and set(geometry) == {'coord', 'color', 'normal'}
             and all(isinstance(x, str) and HEX.fullmatch(x) for x in geometry.values()), 'reference checks')
        values[scene] = dict(pred=pred, sample=sample, checks=checks)
    bind(seal_path, REFERENCE_SHA)
    return values, verified, inputs


def seal_load(root, run_name, expected):
    directory = root / (run_name + '_fetch1') / 'artifacts'
    need(not directory.is_symlink(), 'symlink artifacts')
    path = directory / 'cost_seal.json'; bind(path, expected)
    seal = read(path); files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and isinstance(files, dict) and set(files) == expected_files() and len(files) == 12, run_name + ': inventory')
    for name, digest in files.items():
        need(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', name) and name not in ('.', '..'), 'unsafe member')
        bind(directory / name, digest)
    bind(path, expected)
    return directory, seal


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def require_times(obj, keys, where):
    for key in keys:
        need(number(obj.get(key)), where + ': missing or invalid ' + key)


def display_time(obj, key):
    value = obj.get(key)
    return '{:.6f}'.format(value) if number(value) else '未提供'


def check_optional_times(obj, keys, where):
    for key in keys:
        if key in obj:
            need(number(obj[key]), where + ': invalid ' + key)


def audit_run(directory, seal, expected_sha, arm, round_no, reference, ref_inputs):
    need(seal.get('arm') == arm and seal.get('round') == round_no and seal.get('seed') == SEED
         and seal.get('query_labels_read') is False and seal.get('full_probability_saved') is False, 'run seal identity')
    inputs = seal.get('inputs', {})
    need(all(inputs.get(k) == v for k, v in FIXED.items()) and isinstance(inputs.get('worker'), str)
         and HEX.fullmatch(inputs['worker']) and inputs.get('selection_files') == ref_inputs.get('selection_files')
         and inputs.get('selection_inputs') == ref_inputs.get('selection_inputs'), 'run input binding')
    identity, cost, runtime = (read(directory / name) for name in ('input_identity.json', 'cost.json', 'runtime.json'))
    summary = read(directory / 'summary.json')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('cost_seal_sha256') == expected_sha
         and summary.get('arm') == arm and summary.get('round') == round_no and summary.get('seed') == SEED
         and summary.get('scene_count') == 3 and summary.get('source_model_forward_executed') is True
         and summary.get('query_labels_read') is False and summary.get('automatic_next_stage') is False
         and all(type(summary.get(k)) is int and summary[k] == 0
                 for k in ('fit_count', 'temperature_fit_count', 'source_model_update_count')), 'unsealed completion summary')
    need(identity.get('inputs') == inputs and identity.get('arm') == arm and identity.get('round') == round_no
         and identity.get('inference_seed') == SEED and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('query_labels_read') is False and identity.get('support_point_labels_read') is False, 'run identity')
    need(cost.get('arm') == arm and cost.get('round') == round_no and cost.get('inference_seed') == SEED
         and cost.get('fit_count') == cost.get('temperature_fit_count') == cost.get('source_model_update_count') == 0
         and cost.get('query_labels_read') is False and cost.get('source_model_forward_executed') is True
         and cost.get('historical_support_solve_count') == 1148
         and cost.get('historical_support_temperature_fit_count') == 6
         and cost.get('full_probability_saved') is False and runtime.get('physical_gpu') == 7, 'cost scope')
    require_times(cost, ('elapsed_before_seal_seconds', 'input_validation_seconds', 'model_load_and_hash_seconds',
                         'dataset_initialization_seconds', 'final_model_hash_seconds', 'final_input_verification_seconds'), 'process cost')
    require_times(summary, ('elapsed_seconds', 'final_seal_verification_seconds'), 'completion summary')
    rows, costs = seal.get('scene_records'), cost.get('scenes')
    need(isinstance(rows, list) and len(rows) == 3 and isinstance(costs, list) and len(costs) == 3
         and tuple(r.get('scene') for r in rows) == tuple(r.get('scene') for r in costs) == SCENES, 'scene order')
    for scene, n, record, row in zip(SCENES, POINTS, rows, costs):
        paths = paths_for(scene); ref = reference[scene]; idx = BRANCHES.index(BRANCH[arm])
        need(record.get('points') == row.get('points') == n and record.get('paths') == paths
             and record.get('sha256') == {k: seal['files'].get(v) for k, v in paths.items()}, 'scene binding')
        with np.load(directory / paths['prediction'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'pred', 'arm'} and d['scene'].shape == d['arm'].shape == ()
                 and d['scene'].dtype.kind == d['arm'].dtype.kind == 'U' and str(d['scene']) == scene and str(d['arm']) == arm
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], np.arange(n))
                 and d['pred'].dtype == np.uint8 and d['pred'].shape == (n,)
                 and np.array_equal(d['pred'], ref['pred'][idx]), 'full label/reference mismatch')
            pred = d['pred'].copy()
        with np.load(directory / paths['sample'], allow_pickle=False) as d:
            need(set(d.files) == {'scene', 'point_id', 'prob', 'arm'} and d['scene'].shape == d['arm'].shape == ()
                 and d['scene'].dtype.kind == d['arm'].dtype.kind == 'U' and str(d['scene']) == scene and str(d['arm']) == arm
                 and d['point_id'].dtype == np.int64 and np.array_equal(d['point_id'], np.arange(16))
                 and d['prob'].dtype == np.float32 and d['prob'].shape == (16, 57) and np.isfinite(d['prob']).all()
                 and np.all((d['prob'] >= 0) & (d['prob'] <= 1))
                 and np.allclose(d['prob'].sum(1, dtype=np.float64), 1, atol=1e-5, rtol=0)
                 and np.array_equal(d['prob'].argmax(1), pred[:16])
                 and d['prob'].tobytes() == ref['sample'][idx].tobytes(), 'sample/reference mismatch')
        checks = read(directory / paths['checks']); source, adapter = checks.get('source_extraction', {}), checks.get('arm_checks', {})
        need(checks.get('scene') == scene and checks.get('arm') == arm and checks.get('round') == round_no
             and checks.get('inference_seed') == SEED and checks.get('reference_branch') == BRANCH[arm]
             and checks.get('reference_prediction_exact') is True and checks.get('reference_sample_exact') is True
             and checks.get('reference_probability_sha_exact') is True
             and checks.get('source_model_forward_executed') is True and checks.get('query_labels_read') is False
             and checks.get('full_probability_saved') is False and checks.get('source_model_state_before') == MODEL_SHA
             and checks.get('source_model_state_after') == MODEL_SHA and checks.get('geometry_sha256') == ref['checks']['geometry_sha256']
             and checks.get('probability_sha256') == ref['checks']['probability_sha256'][BRANCH[arm]]
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, 57])
             and source.get('same_forward') is True and source.get('query_gt_loaded') is False
             and source.get('point_id_is_raw_row') is True and source.get('raw_points') == n
             and adapter.get('source_model_forward_executed') is False and adapter.get('source_model_update_count') == 0
             and adapter.get('query_labels_read') is False, 'source/arm/reference checks')
        require_times(row, ('online_wall_seconds', 'extraction_seconds', 'score_seconds', 'mix_seconds',
                            'save_prediction_seconds', 'geometry_before_seconds', 'model_before_seconds',
                            'scene_total_seconds'), 'scene cost')
        need(number(row.get('reference_comparison_seconds')) or number(row.get('verification_seconds')),
             'scene cost: missing reference verification time')
        check_optional_times(row, ('validity_seconds', 'validation_seconds', 'geometry_after_seconds',
                                  'model_after_seconds', 'sample_checks_save_seconds'), 'scene cost')
        need(row['online_wall_seconds'] > 0 and type(row.get('fragments')) is int and row['fragments'] > 0
             and row.get('source_forward_attempted') == row.get('source_forward_fragment_calls') == row['fragments'], 'forward accounting')
        for k in ('allocated_baseline_bytes', 'reserved_baseline_bytes', 'peak_allocated_bytes',
                  'peak_reserved_bytes', 'cpu_process_max_rss_bytes', 'blocks'):
            need(type(row.get(k)) is int and row[k] >= 0, 'memory or blocks: ' + k)
        need(row['peak_allocated_bytes'] >= row['allocated_baseline_bytes']
             and row['peak_reserved_bytes'] >= row['reserved_baseline_bytes'], 'GPU peaks')
        if arm == 'source_with_features':
            need(row['score_seconds'] == row['mix_seconds'] == row['blocks'] == 0
                 and ('validity_seconds' not in row or row['validity_seconds'] == 0),
                 'source branch should not execute adapter')
    need(cost.get('source_forward_fragment_calls') == sum(x['fragments'] for x in costs), 'forward total')
    return dict(cost=cost, summary=summary, inputs=inputs)


def make_report(runs):
    lines = ['# 中心化 L2：独立费用保存复核', '',
             '三场景为 scene0552_01（91,978 点）、scene0088_01（145,650 点）、scene0549_01（200,947 点）。'
             '每臂每轮独立进程，RNG 20261106，GPU7；结果不能外推至完整 312 场景。',
             '', '## 逐场景在线时间',
             '| 轮次 | 单臂 | 场景 | online 秒 | 提取秒 | 有效性秒 | score 秒 | mix 秒 | 预测写盘秒 | 参考比对秒 | CPU/GPU 验证秒 |',
             '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r, arm in ORDER:
        for x in runs[(r, arm)]['cost']['scenes']:
            verification = x.get('reference_comparison_seconds', x.get('verification_seconds'))
            lines.append('| {} | {} | {} | {:.6f} | {:.6f} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} |'.format(
                r, arm, x['scene'], x['online_wall_seconds'], x['extraction_seconds'], display_time(x, 'validity_seconds'),
                x['score_seconds'], x['mix_seconds'], x['save_prediction_seconds'], verification, display_time(x, 'validation_seconds')))
    lines += ['', '## 同轮三场景总和及倍率',
              '| 轮次 | source_with_features 秒 | raw 秒 | cl2 秒 | raw / source_with_features | cl2 / source_with_features | cl2 / raw |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for r in (1, 2):
        totals = {a: sum(x['online_wall_seconds'] for x in runs[(r, a)]['cost']['scenes']) for a in ARMS}
        lines.append('| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |'.format(
            r, totals[ARMS[0]], totals['raw'], totals['cl2'], totals['raw']/totals[ARMS[0]],
            totals['cl2']/totals[ARMS[0]], totals['cl2']/totals['raw']))
    lines += ['', '## 场景配对倍率', '| 轮次 | 场景 | raw / source_with_features | cl2 / source_with_features | cl2 / raw |',
              '|---:|---|---:|---:|---:|']
    for r in (1, 2):
        by_arm = {a: runs[(r, a)]['cost']['scenes'] for a in ARMS}
        for i, scene in enumerate(SCENES):
            s, raw, cl2 = (by_arm[a][i]['online_wall_seconds'] for a in ARMS)
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} |'.format(r, scene, raw/s, cl2/s, cl2/raw))
    lines += ['', '## 初始化、验证与内存',
              '| 轮次 | 单臂 | 输入验证秒 | 模型加载哈希秒 | 数据集初始化秒 | 末模型哈希秒 | 末输入验证秒 | 封存前秒 | 封存校验秒 | 进程总秒 |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r, arm in ORDER:
        run = runs[(r, arm)]; c = run['cost']
        lines.append('| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |'.format(
            r, arm, c['input_validation_seconds'], c['model_load_and_hash_seconds'], c['dataset_initialization_seconds'],
            c['final_model_hash_seconds'], c['final_input_verification_seconds'], c['elapsed_before_seal_seconds'],
            run['summary']['final_seal_verification_seconds'], run['summary']['elapsed_seconds']))
    lines += ['', '| 轮次 | 单臂 | 场景 | 几何前/后秒 | 模型前/后秒 | 样本检查写盘秒 | 场景总秒 | GPU allocated 基线/峰值（字节） | GPU reserved 基线/峰值（字节） | 累计最大 RSS（字节） | blocks |',
              '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r, arm in ORDER:
        for x in runs[(r, arm)]['cost']['scenes']:
            lines.append('| {} | {} | {} | {}/{} | {}/{} | {} | {:.6f} | {}/{} | {}/{} | {} | {} |'.format(
                r, arm, x['scene'], display_time(x, 'geometry_before_seconds'), display_time(x, 'geometry_after_seconds'),
                display_time(x, 'model_before_seconds'), display_time(x, 'model_after_seconds'),
                display_time(x, 'sample_checks_save_seconds'), x['scene_total_seconds'],
                x['allocated_baseline_bytes'], x['peak_allocated_bytes'], x['reserved_baseline_bytes'], x['peak_reserved_bytes'],
                x['cpu_process_max_rss_bytes'], x['blocks']))
    lines += ['', '## 可信范围',
              '六个外部 cost seal 和 72 个封存成员已核验。18 组保存的全标签及前 16 点概率与固定 full06 参考逐项相同；即时完整概率 SHA 与参考记录相同，原执行记录亦通过同输出门。',
              '完整概率未保存，后置只能复核记录的摘要与样本，不能独立重算完整概率或声称重新逐元素复核。未使用 GT、加载 checkpoint、执行 GPU/模型或拟合。',
              'source_with_features 包含源概率与同次 256 维特征提取，不是纯源最小成本。各臂各自实测，未从联合多臂时间相减。在线时间与其子项互相包含，不应重复相加。',
              '源 checkpoint 是第一工作完整双教师最终学生；HOP3D 是代码/架构来源。两轮是同一模型、支持注册及推理 RNG 的重复，不是独立训练。',
              '新求解及温度拟合为零；此前支持选择已有 1148 次解和 6 次温度拟合，raw 的更早历史成本也未计入本轮，并非零成本。',
              'GPU 基线与峰值为绝对字节，不应相加；RSS 为进程累计最大值。封存校验耗时和进程总时间来自未封存的完成 summary，不能作为 seal 成员信任；逐场景费用取封存 cost.json。']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seals-json', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    root, out, seals_path, reference_dir = (p.resolve() for p in (args.root, args.out_dir, args.seals_json, args.reference_dir))
    need(not out.exists() and out != root and out not in root.parents and not overlap(out, seals_path)
         and not overlap(out, reference_dir), 'fresh output must not overlap inputs')
    names = [name_of(r, arm) for r, arm in ORDER]
    for name in names:
        need(not overlap(out, (root / (name + '_fetch1')).resolve()), 'output overlaps run archive')
    seals = read(seals_path)
    need(isinstance(seals, dict) and set(seals) == set(names)
         and all(isinstance(x, str) and HEX.fullmatch(x) for x in seals.values()), 'six external run-name SHAs required')
    audited = {name: seal_load(root, name, seals[name]) for name in names}
    reference, ref_members, ref_inputs = reference_load(reference_dir)
    runs = {(r, arm): audit_run(*audited[name_of(r, arm)], seals[name_of(r, arm)], arm, r, reference, ref_inputs)
            for r, arm in ORDER}
    need(all(run['inputs'] == next(iter(runs.values()))['inputs'] for run in runs.values()), 'six runs differ in fixed inputs')
    for name in names:
        seal_load(root, name, seals[name])
    bind(reference_dir / 'prediction_seal.json', REFERENCE_SHA)
    for name, digest in ref_members.items():
        bind(reference_dir / name, digest)
    counts = {name: len(audited[name][1]['files']) for name in names}
    need(sum(counts.values()) == 72, 'sealed member count')
    body = make_report(runs)
    need(body.startswith(b'# ') and body.endswith(b'\n') and len(body) < 240000, 'report size')
    audit = dict(schema_version=1, sealed_member_count=72, members_by_run=counts, member_sha256_passed=True,
                 external_cost_seal_sha256=seals, reference_seal_sha256=REFERENCE_SHA,
                 reference_member_count=len(ref_members), prediction_and_sample_parity_passed=18,
                 recorded_probability_sha_parity_passed=18, full_probability_independently_rechecked=False,
                 query_gt_read=False, checkpoint_loaded=False, gpu_used=False, model_forward_executed=False, refit_performed=False)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'report.md').open('xb') as f:
        f.write(body)
    with (out / 'saved_audit.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(report=str(out / 'report.md'), audit=str(out / 'saved_audit.json'),
                          report_bytes=len(body), **audit), ensure_ascii=False))


if __name__ == '__main__':
    main()
