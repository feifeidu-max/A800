#!/usr/bin/env python3
"""Audit saved dual-representation artifacts and generate a small Chinese report."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'original_relu', 'support_single', 'dual_mixture')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
SELECT_SHA = 'cc4961b6dcb1a799d506b5099ac07fb4211f96ca20254ed5729a6a25c71ed1e7'
FIXED = {
    'select': ('selection_seal.json', 5, SELECT_SHA),
    'smoke': ('prediction_seal.json', 6, '86d2ebb97858c7de54763e3e90724aeec8a625f708374f35d3aef4b261a06969'),
    'dev12': ('prediction_seal.json', 39, '96d03fd2213a6f1218bcde86df110ff620d0354557470ea5b10248a48c5907b1'),
    'evaluate12': ('evaluation_seal.json', 5, '480d350394426deb363b035d700be47473a52884092b451f95be1a214814a33f'),
}
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / '实验记录' / '20261108_dual_representation'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def audit_seal(root, stage, name, count, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') is not None, stage + ': invalid external SHA')
    directory = root / (stage + '_attempt1_fetch1') / 'artifacts'
    path = directory / name
    need(not path.is_symlink() and sha(path) == expected, stage + ': seal SHA mismatch')
    seal = read(path)
    files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and isinstance(files, dict) and len(files) == count, stage + ': seal inventory')
    for member, digest in files.items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', member) is not None and member not in ('.', '..')
             and isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
             stage + ': invalid member')
        p = directory / member
        need(p.is_file() and not p.is_symlink() and sha(p) == digest, stage + ': member SHA mismatch: ' + member)
    need(sha(path) == expected, stage + ': seal changed')
    return directory, seal, len(files)


def summarize(cm):
    intersection, target, output = np.diag(cm), cm.sum(1), cm.sum(0)
    union = target + output - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    present = target > 0
    def present_mean(start, end):
        chosen = present[start:end]
        return float(100 * iou[start:end][chosen].mean()) if chosen.any() else None
    points, correct = int(target.sum()), int(intersection.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                mean_iou=float(100 * iou.mean()), accuracy=float(100 * correct / points) if points else None,
                present_target_base_iou=present_mean(0, 12), present_target_novel_iou=present_mean(12, 57),
                present_target_mean_iou=present_mean(0, 57), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), intersection=intersection.tolist(),
                target=target.tolist(), union=union.tolist(), iou=(100 * iou).tolist(),
                evaluated_points=points, correct_points=correct)


def coverage(cm, total_points):
    present = np.flatnonzero(cm.sum(1) > 0).tolist()
    count, base = int(cm.sum()), sum(i < 12 for i in present)
    return dict(total_points=total_points, evaluated_points=count, ignored_points=total_points - count,
                base_present_count=base, novel_present_count=len(present) - base,
                base_coverage=base / 12, novel_coverage=(len(present) - base) / 45,
                present_class_indices=present)


def compare(actual, saved, where, maximum):
    if isinstance(actual, dict):
        need(isinstance(saved, dict) and set(actual) == set(saved), where + ': keys differ')
        for key in actual:
            compare(actual[key], saved[key], where + '.' + key, maximum)
    elif isinstance(actual, list):
        need(isinstance(saved, list) and len(actual) == len(saved), where + ': length differs')
        for index, value in enumerate(actual):
            compare(value, saved[index], where + '[' + str(index) + ']', maximum)
    elif actual is None or isinstance(actual, (str, bool)):
        need(type(actual) is type(saved) and actual == saved, where + ': value differs')
    else:
        need(not isinstance(saved, bool) and isinstance(saved, (int, float)) and math.isfinite(saved), where + ': invalid number')
        difference = abs(actual - saved)
        maximum[0] = max(maximum[0], difference)
        need(difference <= 1e-9, where + ': difference exceeds 1e-9')


def audit_predictions(directory, seal, stage, selection):
    scenes, rows = seal.get('scenes'), seal.get('scene_predictions')
    count = {'smoke': 1, 'dev12': 12, 'dev24': 24}[stage]
    need(seal.get('stage') == stage and seal.get('selection_seal') == SELECT_SHA
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and isinstance(scenes, list) and len(scenes) == count and len(set(scenes)) == count
         and isinstance(rows, list) and len(rows) == count, stage + ': prediction identity')
    need(selection['mix_tuple'] == selection['single_tuple'] == [0.4, 0.0], 'unexpected selected tuple')
    expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
    for scene, row in zip(scenes, rows):
        need(isinstance(scene, str) and re.fullmatch(r'scene\d{4}_\d{2}', scene) is not None
             and row.get('scene') == scene and type(row.get('points')) is int and row['points'] > 0,
             stage + ': scene identity')
        n = row['points']
        paths = {'prediction': 'predictions_' + scene + '.npz', 'sample': 'sample_' + scene + '.npz',
                 'checks': 'checks_' + scene + '.json'}
        expected_files.update(paths.values())
        need(row.get('paths') == paths and row.get('sha256') == {k: seal['files'].get(v) for k, v in paths.items()},
             stage + ': scene file identity')
        with np.load(directory / paths['prediction'], allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction fields')
            ids, pred = data['point_id'], data['pred']
            need(data['scene'].shape == () and str(data['scene']) == scene and tuple(data['branches']) == BRANCHES
                 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n)) and pred.dtype == np.uint8
                 and pred.shape == (6, n) and np.all(pred < 57), 'prediction arrays')
            need(np.array_equal(pred[0], pred[1]) and np.array_equal(pred[2], pred[4])
                 and np.array_equal(pred[2], pred[5]), stage + ': full label equality')
            with np.load(directory / paths['sample'], allow_pickle=False) as sample:
                m = min(16, n)
                need(set(sample.files) == {'scene', 'point_id', 'prob', 'branches'}
                     and sample['scene'].shape == () and str(sample['scene']) == scene
                     and tuple(sample['branches']) == BRANCHES and sample['point_id'].dtype == np.int64
                     and np.array_equal(sample['point_id'], ids[:m]), 'sample identity')
                prob = sample['prob']
                need(prob.dtype == np.float32 and prob.shape == (6, m, 57) and np.isfinite(prob).all()
                     and np.all((prob >= 0) & (prob <= 1))
                     and np.allclose(prob.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-5)
                     and np.array_equal(prob.argmax(axis=2), pred[:, :m])
                     and prob[0].tobytes() == prob[1].tobytes()
                     and prob[2].tobytes() == prob[4].tobytes() == prob[5].tobytes(), 'sample equality')
        checks = read(directory / paths['checks'])
        hashes = checks.get('probability_sha256')
        need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is False
             and checks.get('source_model_update_count') == 0 and checks.get('full_probability_saved') is False
             and checks.get('source_zero_exact') is True and checks.get('identical_single_mixture') is True
             and isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
             and all(isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) for x in hashes.values())
             and hashes['source'] == hashes['zero_update']
             and hashes['original_linear'] == hashes['support_single'] == hashes['dual_mixture']
             and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32',
                  byte_order='little', order='C', shape=[n, 57]), 'recorded probability hashes')
    need(set(seal['files']) == expected_files, stage + ': prediction inventory')
    cost = read(directory / 'cost.json')
    need(cost.get('fit_count') == 0 and cost.get('temperature_fit_count') == 0
         and cost.get('source_model_forward_executed') is False, stage + ': cost scope')
    return scenes, cost


def delta(a, b):
    return {key: None if a[key] is None or b[key] is None else a[key] - b[key] for key in METRICS}


def comparison_indices(index):
    return {'vs_source': 0, **({'vs_support_single': 4, 'vs_original_linear': 2,
                                'vs_original_relu': 3} if index == 5 else {})}


def audit_evaluation(directory, seal, stage, pred_sha, scenes):
    need(seal.get('stage') == 'dual_representation_' + stage
         and seal.get('selection_seal_sha256') == SELECT_SHA and seal.get('prediction_seal_sha256') == pred_sha
         and set(seal['files']) == {'evaluation.json', 'confusion.npz', 'input_identity.json',
                                    'cost.json', 'results_summary.json'}, stage + ': evaluation binding')
    result, summary, identity = (read(directory / x) for x in ('evaluation.json', 'results_summary.json', 'input_identity.json'))
    need(result.get('status') == 'completed' and result.get('stage') == 'dual_representation_' + stage
         and result.get('prediction_seal_sha256') == pred_sha and result.get('selection_seal_sha256') == SELECT_SHA
         and identity.get('prediction_seal_sha256') == pred_sha and identity.get('selection_seal_sha256') == SELECT_SHA
         and result.get('scenes') == scenes and tuple(result.get('branches', ())) == BRANCHES
         and result.get('zero_union_policy') == 'zero_iou_in_all_class_macro'
         and result.get('predictions_fully_sealed_before_target_read') is True, stage + ': evaluation identity')
    with np.load(directory / 'confusion.npz', allow_pickle=False) as data:
        need(set(data.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'confusion fields')
        cm, total = data['scene_confusion'], data['confusion']
        need(cm.shape == (len(scenes), 6, 57, 57) and total.shape == (6, 57, 57)
             and cm.dtype == np.int64 and total.dtype == np.int64 and np.all(cm >= 0)
             and np.array_equal(cm.sum(axis=0), total) and list(data['scenes']) == scenes
             and tuple(data['branches']) == BRANCHES, stage + ': confusion structure')
    need(np.all(cm.sum(axis=3) == cm[:, :1].sum(axis=3)), stage + ': target counts differ')
    need(np.array_equal(cm[:, 0], cm[:, 1]) and np.array_equal(cm[:, 2], cm[:, 4])
         and np.array_equal(cm[:, 2], cm[:, 5]), stage + ': confusion differs for identical predictions')
    maximum = [0.0]
    metrics = [summarize(total[i]) for i in range(6)]
    agg = result['aggregate']
    compare(agg, summary['aggregate'], stage + '.summary.aggregate', maximum)
    compare(result['target_coverage'], summary['target_coverage'], stage + '.summary.coverage', maximum)
    need(summary.get('status') == 'completed' and summary.get('stage') == result['stage'], 'summary identity')
    total_points, transitions = 0, {}
    for si, scene in enumerate(scenes):
        record = result['per_scene'][scene]
        total_points += record['n_points']
        compare(coverage(cm[si, 0], record['n_points']), record['target_coverage'], scene + '.coverage', maximum)
        per_metrics = [summarize(cm[si, i]) for i in range(6)]
        leave_metrics = [summarize(total[i] - cm[si, i]) for i in range(6)]
        for i, branch in enumerate(BRANCHES):
            item = record['branches'][branch]
            compare(per_metrics[i], item['metrics'], scene + '.' + branch, maximum)
            leave = result['leave_one_scan'][scene][branch]
            compare(leave_metrics[i], leave['metrics'], scene + '.leave.' + branch, maximum)
            compare(delta(leave_metrics[i], leave_metrics[0]), leave['delta_pp_vs_source'], scene + '.leave.delta', maximum)
            need(set(item['comparisons']) == set(comparison_indices(i)), 'scene comparison inventory')
            for name, j in comparison_indices(i).items():
                comp = item['comparisons'][name]
                need(comp['reference_branch'] == BRANCHES[j], 'scene comparison reference')
                compare(delta(per_metrics[i], per_metrics[j]), comp['delta_pp'], scene + '.delta', maximum)
                trans = comp['transition']
                need(all(type(x) is int and x >= 0 for k, x in trans.items() if k != 'net_corrected')
                     and type(trans.get('net_corrected')) is int
                     and trans['net_corrected'] == trans['corrected'] - trans['damaged']
                     and trans['net_corrected'] == int(np.trace(cm[si, i]) - np.trace(cm[si, j]))
                     and trans['total_points'] == record['n_points']
                     and trans['evaluated_points'] == int(cm[si, i].sum()), 'saved transition mismatch')
                key = (branch, name)
                if key not in transitions:
                    transitions[key] = {k: 0 for k in trans}
                need(set(transitions[key]) == set(trans), 'transition schema mismatch')
                for k, v in trans.items():
                    transitions[key][k] += v
    compare(coverage(total[0], total_points), result['target_coverage'], stage + '.coverage', maximum)
    need(set(result['per_scene']) == set(scenes) and set(result['leave_one_scan']) == set(scenes)
         and set(agg) == set(BRANCHES), 'evaluation inventory')
    for i, branch in enumerate(BRANCHES):
        compare(metrics[i], agg[branch]['metrics'], stage + '.aggregate.' + branch, maximum)
        compare(delta(metrics[i], metrics[4]), agg[branch]['delta_pp_vs_support_single'], stage + '.single.delta', maximum)
        need(set(agg[branch]['comparisons']) == set(comparison_indices(i)), 'aggregate comparisons')
        for name, j in comparison_indices(i).items():
            comp = agg[branch]['comparisons'][name]
            need(comp['reference_branch'] == BRANCHES[j], 'aggregate reference')
            compare(delta(metrics[i], metrics[j]), comp['delta_pp'], stage + '.aggregate.delta', maximum)
            compare(transitions[(branch, name)], comp['transition'], stage + '.transition', maximum)
            need(comp['transition']['net_corrected'] == int(np.trace(total[i]) - np.trace(total[j])),
                 'aggregate transition net versus diagonal')
    need(len(result['class_names']) == 57 and len(result['raw_class_ids']) == 57, 'class metadata')
    return result, metrics, maximum[0]


def make_report(selection, predictions, evaluations, counts):
    lines = ['# 固定双表示实验小报告', '', '## 范围与选择',
             '仅使用已封存的选择、smoke、预测与评估产物；本报告未读取目标标签、运行模型或重新拟合。',
             f"支持集选择 NLL：基线 {selection['baseline_nll']:.9f}，单表示 {selection['single_nll']:.9f}，混合 {selection['mix_nll']:.9f}；改善 {selection['mix_improvement']:.9f}。",
             f"单表示 tuple（α, β）={selection['single_tuple']}；混合 tuple（α, β）={selection['mix_tuple']}。"]
    for key in ('linear', 'random_relu'):
        old = selection['old_variants'][key]
        lines.append(f"原 {key}：λ_rel={old['lambda_rel']}，T={old['temperature']:.12g}，α={old['alpha']}。")
    lines += ['', '## 累计混淆矩阵指标', '单位：百分点；B/N 为 base/novel IoU，H 为调和均值，Acc 为准确率。零并集类别按零计入宏平均。',
              '| 集合 | 分支 | B | N | H | Acc | 对 source ΔH | 对 single ΔH |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    transition_lines = []
    for stage in ('dev12', 'dev24'):
        result, metrics, maximum = evaluations[stage]
        for i, branch in enumerate(BRANCHES):
            x = metrics[i]
            lines.append(f"| {stage} | {branch} | {x['base_iou']:.6f} | {x['novel_iou']:.6f} | {x['hm']:.6f} | {x['accuracy']:.6f} | {x['hm']-metrics[0]['hm']:+.6f} | {x['hm']-metrics[4]['hm']:+.6f} |")
        t = result['aggregate']['dual_mixture']['comparisons']['vs_source']['transition']
        transition_lines.append(f"{stage} 原始配对转移（混合相对 source）：纠正 {t['corrected']}，损害 {t['damaged']}，净纠正 {t['net_corrected']}，已与混淆矩阵对角线差核对；统计最大绝对差 {maximum:.3g}。")
    lines += [''] + transition_lines + ['', '## 每类 IoU', '类别顺序与封存结果一致，逐类值单位为百分点。']
    for stage in ('dev12', 'dev24'):
        result, metrics, _ = evaluations[stage]
        lines += [f'### {stage}', '| 类别 | ' + ' | '.join(BRANCHES) + ' |', '|---|' + '---:|' * 6]
        for i, name in enumerate(result['class_names']):
            lines.append(f"| {i} {name} | " + ' | '.join(f"{x['iou'][i]:.6f}" for x in metrics) + ' |')
    lines += ['', '## 成本与审计',
              f"逐成员 SHA-256 实核：选择、smoke、dev12、eval12、dev24、eval24 分别为 {' + '.join(str(x) for x in counts)} = {sum(counts)} 个；各封存文件另以外部 SHA 绑定。未封存的 summary、run、progress 不计入成员信任范围。",
              '逐场景核对 source/zero 全部预测标签与概率样本；原线性、single、混合的全部标签与概率样本一致，记录中的完整概率 SHA 亦一致。完整概率未保存，无法独立逐元素复读或重新计算其 SHA。',
              '由已保存混淆矩阵复算累计、逐场景、留一场景、逐类统计及覆盖率，并与封存统计逐项比较；纠损来自保存的配对转移汇总，不由混淆矩阵重建。']
    for stage in ('smoke', 'dev12', 'dev24'):
        _, cost = predictions[stage]
        wall = sum(x.get('prediction_wall_seconds', 0) for x in cost['scenes'])
        lines.append(f"{stage}：预测场景墙钟时间之和 {wall:.3f}s，封存前经过 {cost['elapsed_before_seal_seconds']:.3f}s，新拟合 {cost['fit_count']}，新温度拟合 {cost['temperature_fit_count']}，本阶段源模型 forward 为 0。")
    lines += [f"选择阶段封存前经过 {selection['_cost']['elapsed_before_seal_seconds']:.3f}s，新拟合和新温度拟合均为 0。",
              '以上耗时仅为本次缓存复用范围，源缓存提取、既往支持集建模与温度拟合均有历史成本，不能当作零成本；评估和报告统计也不等同于完整端到端部署耗时。',
              '', '## 结论与边界',
              '在已实际完成并核对的 dev12、dev24 中，该固定混合与 single 的全量预测标签相同，累计 H 相同，因而没有额外收益；β=0 是支持集选择的固定结果，不依据 query 结果改 β。',
              '这一结论不否定五注册实验中 raw 的 +0.722374 成熟收益，两者是不同实验及比较口径。',
              '评估集合存在历史验证曝光，并非盲测或正式泛化证明；支持集既用于选择也存在既有建模曝光，选择 NLL 有选择偏差，不能视为无偏评估。完整概率未保存，上述记录哈希相等并非独立全量概率逐元素复验。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--dev24-seal-sha256', required=True, help='externally supplied prediction seal SHA-256')
    parser.add_argument('--evaluate24-seal-sha256', required=True, help='externally supplied evaluation seal SHA-256')
    parser.add_argument('--out-dir', type=Path, required=True, help='fresh output directory')
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out_dir.resolve()
    need(not out.exists() and out != root and out not in root.parents,
         'fresh output directory must not contain artifact root')
    for stage in ('select', 'smoke', 'dev12', 'evaluate12', 'dev24', 'evaluate24'):
        source = (root / (stage + '_attempt1_fetch1')).resolve()
        need(out != source and out not in source.parents and source not in out.parents,
             'output directory overlaps input archive')
    specs = dict(FIXED, dev24=('prediction_seal.json', 75, args.dev24_seal_sha256),
                 evaluate24=('evaluation_seal.json', 5, args.evaluate24_seal_sha256))
    audited = {stage: audit_seal(root, stage, *spec) for stage, spec in specs.items()}
    selection_dir, selection_seal, _ = audited['select']
    need(set(selection_seal['files']) == {'selection.json', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'},
         'selection inventory')
    selection = read(selection_dir / 'selection.json')
    selection['_cost'] = read(selection_dir / 'cost.json')
    need(selection['fit_count'] == selection['temperature_fit_count'] == 0
         and selection['_cost']['fit_count'] == selection['_cost']['temperature_fit_count'] == 0
         and selection['_cost']['source_model_forward_executed'] is False, 'selection cost scope')
    predictions = {stage: audit_predictions(audited[stage][0], audited[stage][1], stage, selection)
                   for stage in ('smoke', 'dev12', 'dev24')}
    evaluations = {stage: audit_evaluation(audited['evaluate' + stage[3:]][0],
                   audited['evaluate' + stage[3:]][1], stage, specs[stage][2], predictions[stage][0])
                   for stage in ('dev12', 'dev24')}
    counts = [audited[x][2] for x in ('select', 'smoke', 'dev12', 'evaluate12', 'dev24', 'evaluate24')]
    need(sum(counts) == 135, 'unexpected total inventory')
    report = make_report(selection, predictions, evaluations, counts).encode('utf-8')
    need(len(report) < 240000 and report.startswith(b'# ') and report.endswith(b'\n'), 'report format/size')
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'report.md').open('xb') as f:
        f.write(report)
    print(json.dumps({'report': str(out / 'report.md'), 'bytes': len(report), 'sealed_members': counts,
                      'maxdiff': {k: v[2] for k, v in evaluations.items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
