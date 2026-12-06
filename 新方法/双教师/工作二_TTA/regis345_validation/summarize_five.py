#!/usr/bin/env python3
"""Read sealed evaluation metrics only and summarize five registrations."""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = ('20261106', '20261107')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
EXPECTED = {
    1: '9d179d3f442cb7c7764339ed6e85b0a640923185e08f963b8f183dccc101cc18',
    2: 'a7797080f4b2d063141d0d1c9bf5e3b8a4545d4908adfbd406d2546a297c46ed',
    3: '2eedcae093c0537599cd21aeede0a78e10387961fb47ce21fda27ac9f59519d5',
    4: '76a01bd327135a758e1c1a3f2321f61f2cca36a44795021a99d138a189697e25',
}
DIRS = {
    1: ROOT / '实验记录/20261108_score_full/evaluate_attempt1_fetch1/artifacts',
    2: ROOT / '实验记录/20261108_regis2_validation/evaluate_attempt1_fetch1/artifacts',
    3: ROOT / '实验记录/20261108_regis345_validation/regis3_evaluate_attempt1_fetch1/artifacts',
    4: ROOT / '实验记录/20261108_regis345_validation/regis4_evaluate_attempt1_fetch1/artifacts',
}
REGIS1_EXPECTED_SOURCE = ROOT / 'regis2_validation/make_report.py'
REGIS1_GATE_SOURCE = ROOT / '实验记录/20261108_score_full/完整312双推理种子固定判别执行报告.md'


def require(value, message):
    if not value:
        raise ValueError(message)


def read_bound(path, expected):
    require(path.is_file() and not path.is_symlink(), f'缺少文件或文件是符号链接: {path}')
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    require(actual == expected, f'SHA 不匹配: {path}; expected={expected}; actual={actual}')
    return json.loads(data), actual


def load_registration(regis, directory, expected):
    require(re.fullmatch(r'[0-9a-f]{64}', expected or '') is not None, '必须提供小写 64 位外部 SHA-256')
    directory = directory.resolve(strict=True)
    seal_path = directory / 'evaluation_seal.json'
    seal, seal_sha = read_bound(seal_path, expected)
    stage = 'score_full_inference_rng2' if regis == 1 else f'regis{regis}_full_inference_rng2'
    require(seal.get('status') == 'sealed' and seal.get('schema_version') == 1
            and seal.get('stage') == stage, f'regis{regis} seal 状态或 stage 不符')
    if regis >= 3:
        require(seal.get('regis') == regis, f'regis{regis} 的身份不匹配')
    member = 'evaluation.json' if regis == 1 else 'results_summary.json'
    digest = seal['files'][member]
    require(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), '指标成员 SHA 格式错误')
    value, member_sha = read_bound(directory / member, digest)
    require(value.get('stage') == stage and value.get('inference_rng_seeds') == [int(s) for s in SEEDS],
            f'regis{regis} 推理 RNG 或 stage 不符')
    require(value.get('training_model_count') == 1 and value.get('historical_validation_exposure') is True
            and value.get('blind_test') is False, f'regis{regis} 评价范围不符')
    if regis == 1:
        require(len(value['scenes']) == len(set(value['scenes'])) == 312
                and value['support_registration_count'] == 1, 'regis1 范围不符')
        aggregate = {s: value['runs'][s]['aggregate'] for s in SEEDS}
        gates = {s: {'source_gate_pass': {b: True for b in BRANCHES[2:]},
                     'relu_extra_pass': False, 'strongest_linear_branch': 'linear',
                     'provenance': '已保存 regis1 执行报告及跨注册审计脚本'} for s in SEEDS}
    else:
        require(value.get('status') == 'completed' and value.get('completed') is True
                and value.get('scene_count') == 312, f'regis{regis} 未完成完整评价')
        if regis >= 3:
            require(value.get('regis') == regis, '摘要注册身份不符')
        aggregate, gates = value['aggregate'], value['gates']
    metrics = {}
    for seed in SEEDS:
        require(set(aggregate[seed]) == set(BRANCHES), f'regis{regis}/{seed} 分支不符')
        metrics[seed] = {}
        for branch in BRANCHES:
            row = aggregate[seed][branch]['metrics']
            require(all(isinstance(row.get(k), (int, float)) and not isinstance(row[k], bool)
                        and math.isfinite(row[k]) for k in METRICS), '指标缺失或不是有限数')
            metrics[seed][branch] = {k: row[k] for k in METRICS}
    source = {
        'regis': regis, 'directory': str(directory), 'seal_path': str(seal_path),
        'seal_expected_external_sha256': expected, 'seal_actual_sha256': seal_sha,
        'expected_origin': str(REGIS1_EXPECTED_SOURCE) + ':REGIS1_SEAL_SHA' if regis == 1
                           else ('命令行外部输入' if regis == 5 else '既有审计及任务给定'),
        'metric_path': str(directory / member), 'metric_sha256': member_sha,
        'metric_expected_from_seal_sha256': digest, 'stage': stage,
        'source_identity_from_seal': seal.get('inputs', seal.get('prediction_inputs')),
        'legacy_gate_report': str(REGIS1_GATE_SOURCE) if regis == 1 else None,
    }
    return {'metrics': metrics, 'historical_gates': gates, 'source': source}


def calculate(registrations):
    require(set(registrations) == {1, 2, 3, 4, 5}, '必须恰好有五个注册')
    means = {str(r): {b: {k: statistics.mean(registrations[r]['metrics'][s][b][k] for s in SEEDS)
                           for k in METRICS} for b in BRANCHES} for r in registrations}
    overall = {b: {k: statistics.mean(means[str(r)][b][k] for r in registrations)
                   for k in METRICS} for b in BRANCHES}
    per_rng = {s: {b: {k: statistics.mean(registrations[r]['metrics'][s][b][k] for r in registrations)
                        for k in METRICS} for b in BRANCHES} for s in SEEDS}
    pair_deltas = {str(r): {s: {b: {k: registrations[r]['metrics'][s][b][k] -
                                          registrations[r]['metrics'][s]['source'][k] for k in METRICS}
                                 for b in BRANCHES} for s in SEEDS} for r in registrations}
    delta_stats = {}
    for b in BRANCHES:
        rows = [pair_deltas[str(r)][s][b]['hm'] for r in registrations for s in SEEDS]
        reg = [means[str(r)][b]['hm'] - means[str(r)]['source']['hm'] for r in registrations]
        delta_stats[b] = {'hm_positive_count_10_pairs': sum(x > 0 for x in rows),
                          'hm_at_least_0_5_count_10_pairs': sum(x >= .5 for x in rows),
                          'per_registration_mean_hm_delta_range': [min(reg), max(reg)],
                          'per_registration_mean_hm_delta_population_std': statistics.pstdev(reg),
                          'per_rng_within_registration_hm_delta_range': [min(rows), max(rows)],
                          'mean_metric_delta': {k: overall[b][k] - overall['source'][k] for k in METRICS}}
    return {'per_registration_rng': {str(r): registrations[r]['metrics'] for r in registrations},
            'per_registration_means': means, 'overall_equal_registration_means': overall,
            'per_rng_equal_registration_means': per_rng, 'pair_deltas_vs_source': pair_deltas,
            'delta_statistics': delta_stats,
            'historical_gates': {str(r): registrations[r]['historical_gates'] for r in registrations}}


def render(result):
    lines = ['# 五注册完整评价总览', '', '## 范围与口径', '',
             '五个支持注册各对应一份已训练学生，均在相同的完整 312 扫描、两组推理 RNG 上评价。'
             '先对每注册两 RNG 的已保存指标取算术均值，再对五注册等权平均；不合并混淆矩阵，不逐注册择优。'
             '10 对是 5 注册 × 2 推理 RNG 的配对，不是 10 个训练种子；验证范围有历史曝光，不是盲测。',
             '最终研究口径关注相对同注册同 RNG source 的 HM 提升，同时如实呈现 Base、Novel 和准确率取舍；'
             '历史 HM/Base 门及 ReLU 附加门另列，历史失败不改判。下列 pp 均为百分点，统计仅作描述，不作显著性推断。',
             '', '## 五注册等权均值', '',
             '| 固定分支 | Base | Novel | HM | mIoU | Acc | ΔBase | ΔNovel | ΔHM | ΔAcc | HM > 0 次数 | HM ≥ 0.5 次数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for b in BRANCHES:
        m, stat = result['overall_equal_registration_means'][b], result['delta_statistics'][b]
        d = stat['mean_metric_delta']
        lines.append(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['mean_iou']:.6f} | {m['accuracy']:.6f} | {d['base_iou']:+.6f} | {d['novel_iou']:+.6f} | {d['hm']:+.6f} | {d['accuracy']:+.6f} | {stat['hm_positive_count_10_pairs']}/10 | {stat['hm_at_least_0_5_count_10_pairs']}/10 |")
    lines += ['', '## 每个推理 RNG 的五注册均值', '', '| RNG | 分支 | Base | Novel | HM | mIoU | Acc | ΔHM |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        for b in BRANCHES:
            m = result['per_rng_equal_registration_means'][s][b]
            dh = m['hm'] - result['per_rng_equal_registration_means'][s]['source']['hm']
            lines.append(f"| {s} | {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['mean_iou']:.6f} | {m['accuracy']:.6f} | {dh:+.6f} |")
    lines += ['', '## 十对 HM 增量', '', '| 注册 | RNG | zero | linear | random_linear | random_relu |',
              '|---|---|---:|---:|---:|---:|']
    for r in range(1, 6):
        for s in SEEDS:
            d = result['pair_deltas_vs_source'][str(r)][s]
            lines.append(f"| regis{r} | {s} | " + ' | '.join(f"{d[b]['hm']:+.6f}" for b in BRANCHES[1:]) + ' |')
    lines += ['', '## 注册均值的 ΔHM 范围与标准差', '',
              '先对各注册两 RNG 的配对 ΔHM 求均值；范围和总体标准差均基于这五个注册值。', '',
              '| 分支 | 五注册均值范围 | 总体标准差 | 十对范围 |', '|---|---:|---:|---:|']
    for b in BRANCHES:
        x = result['delta_statistics'][b]
        a, z = x['per_registration_mean_hm_delta_range']
        c, d = x['per_rng_within_registration_hm_delta_range']
        lines.append(f"| {b} | [{a:+.6f}, {z:+.6f}] | {x['per_registration_mean_hm_delta_population_std']:.6f} | [{c:+.6f}, {d:+.6f}] |")
    lines += ['', '## 历史门结果，与最终 HM 口径分开', '',
              '原源门要求 ΔHM ≥ +0.5 且 ΔBase ≥ −0.3；ReLU 附加门要求相对原定义的最强线性控制 ΔHM ≥ +0.3。'
              '最强控制仅用于还原历史附加门，不用于构造任何汇总分支。regis1 旧评价格式未封存门对象，'
              '其门结果来自既有执行报告与跨注册审计脚本；其余注册直接保留评价摘要中的完整原始门对象于 JSON。', '',
              '| 注册 | RNG | linear 源门 | random_linear 源门 | random_relu 源门 | ReLU 附加门 | 历史最强线性控制 |',
              '|---|---|---|---|---|---|---|']
    def yn(value):
        return '通过' if value else '未通过'
    for r in range(1, 6):
        for s in SEEDS:
            g = result['historical_gates'][str(r)][s]
            if r == 1:
                a = [g['source_gate_pass'][b] for b in BRANCHES[2:]]
                extra, strong = g['relu_extra_pass'], g['strongest_linear_branch']
            else:
                a = [g[b]['overall_pass'] for b in BRANCHES[2:]]
                extra, strong = g['random_relu_extra']['extra_pass'], g['random_relu_extra']['strongest_linear_branch']
            lines.append(f"| regis{r} | {s} | {' | '.join(yn(v) for v in a)} | {yn(extra)} | {strong} |")
    lines += ['', '## 来源与边界', '',
              '仅核对各评价 seal 的外部 SHA 和本汇总所用的已封存指标文件 SHA；未重读预测、支持成员、模型或 GT，未重新拟合或重做 1895 成员审计。'
              '指标来源路径、外部预期、实际 SHA 及封存身份见来源索引；原始指标和各项完整历史门对象见机器可读 JSON。',
              '各注册的独立保存复算由各自报告另行记录；本汇总没有重复该审计。', '',
              '文件：`summary.json`、`source_index.json`。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='只读取封存指标，按固定分支汇总五注册')
    parser.add_argument('--verify-first-four', action='store_true', help='只验证并列出前四注册指标来源，不输出汇总')
    parser.add_argument('--regis5-dir', type=Path, help='regis5 评价 artifacts 目录')
    parser.add_argument('--regis5-eval-sha256', help='独立外部提供的 regis5 evaluation seal SHA-256')
    parser.add_argument('--out-dir', type=Path, help='必须不存在的输出目录')
    args = parser.parse_args()
    if args.verify_first_four:
        if args.regis5_dir or args.regis5_eval_sha256 or args.out_dir:
            parser.error('--verify-first-four 不能与汇总参数一起使用')
    elif not (args.regis5_dir and args.regis5_eval_sha256 and args.out_dir):
        parser.error('最终汇总必须同时提供 --regis5-dir、--regis5-eval-sha256 和 --out-dir')
    regs = {r: load_registration(r, DIRS[r], EXPECTED[r]) for r in range(1, 5)}
    if args.verify_first_four:
        print(json.dumps([regs[r]['source'] for r in regs], ensure_ascii=False, indent=2))
        return
    regs[5] = load_registration(5, args.regis5_dir, args.regis5_eval_sha256)
    data = calculate(regs)
    sources = [regs[r]['source'] for r in range(1, 6)]
    report = render(data).encode('utf-8')
    require(len(report) < 240000, '中文总览超出 240000 字节')
    out = args.out_dir.absolute()
    require(not out.exists(), f'输出目录已存在，拒绝覆盖: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    files = {'中文五注册总览.md': report,
             'summary.json': (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'),
             'source_index.json': (json.dumps(sources, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')}
    for name, payload in files.items():
        with (out / name).open('xb') as stream:
            stream.write(payload)
    print(json.dumps({'output': str(out), 'files': {n: {'bytes': len(p), 'sha256': hashlib.sha256(p).hexdigest()}
                                                     for n, p in files.items()}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
