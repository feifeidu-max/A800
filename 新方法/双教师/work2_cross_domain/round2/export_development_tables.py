"""Export every completed support-development candidate without query selection."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


SEEDS = (20261106, 20261107)
PROTOTYPES = ('B1', 'A1', 'B2_ORTH', 'B3_COPY', 'B4_IMPRINT', 'D1_DISTILL', 'R1_BALANCED', 'R2_AWARE')
LINEAR = ('LF0', 'LF01', 'LF1', 'LR0', 'LR01', 'LR1')
FIELDS = ('macro_positive_accuracy', 'macro_positive_ce', 'proxy_mass_loss', 'proxy_takeover',
          'proxy_entry_coverage', 'proxy_valid_entries', 'proxy_points', 'positive_points', 'unlabelled_points')
FAILURES = {
    'implementation': '实现/隔离检查',
    'both_seeds_accuracy_ge_B1': '两种子正确率均不劣于B1',
    'mean_accuracy_strict_gain': '平均正确率严格提升',
    'both_seeds_ce_le_B1': '两种子CE均不劣于B1',
    'minimum_nonnegative_folds': '至少4/6折种子组合不劣',
    'proxy_coverage': '代理覆盖充分',
    'both_seeds_mass_loss_le_B1': '两种子代理质量损失均不劣',
    'both_seeds_takeover_le_B1': '两种子代理接管率均不劣',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode('utf-8'))
    require(value['summary_sha256'] == canonical({k: v for k, v in value.items() if k != 'summary_sha256'}),
            'Development summary self hash differs')
    require(value['status'] == 'complete', 'Development is not complete')
    return value, dict(path=str(Path(path).resolve()), file_sha256=hashlib.sha256(raw).hexdigest(),
                       summary_sha256=value['summary_sha256'])


def metrics(value):
    result = {field: value[field] for field in FIELDS}
    require(all(v is None or (type(v) in (float, int) and math.isfinite(v)) for v in result.values()),
            'Invalid development metric')
    require(0 <= result['macro_positive_accuracy'] <= 1 and result['macro_positive_ce'] >= 0,
            'Invalid accuracy/CE')
    require((result['proxy_mass_loss'] is None) == (result['proxy_takeover'] is None), 'Partial missing proxy result')
    if result['proxy_valid_entries'] == 0:
        require(result['proxy_mass_loss'] is None, 'Zero proxy coverage cannot report zero loss as evidence')
    return result


def pair(row, field, factor=1, decimals=4):
    values = [row['by_seed'][str(seed)][field] for seed in SEEDS]
    return ' / '.join('不适用' if v is None else format(v * factor, '.' + str(decimals) + 'f') for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prototype', required=True)
    parser.add_argument('--linear', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    require(not output.exists(), 'Use a new output directory')
    p, pmeta = read(args.prototype)
    l, lmeta = read(args.linear)
    require(p['schema'] == 'cross_domain_development_summary_v1' and
            l['schema'] == 'cross_domain_linear_development_result_v1', 'Unexpected result schema')
    require(l['binding']['reference_summary_sha256'] == p['summary_sha256'] and
            l['binding']['cache_identity_sha256'] == p['binding']['cache_identity_sha256'] and
            l['binding']['folds_sha256'] == p['binding']['folds_canonical_sha256'], 'Development provenance differs')
    require(set(p['candidates']) == set(PROTOTYPES) and set(l['candidates']) == set(LINEAR) | {'B1'},
            'Missing/extra registered candidates')
    require(l['candidates']['B1'] == p['candidates']['B1'], 'Linear reference B1 differs from original development')
    oof, folds = [], []
    for label, report, candidates in [('原型开发', p, PROTOTYPES), ('线性开发', l, LINEAR)]:
        expected = {(candidate, seed, fold) for candidate in candidates for seed in SEEDS for fold in (1, 2, 3)}
        runs = report['runs']
        require(len(runs) == len(expected) and {(r['candidate'], r['seed'], r['fold_id']) for r in runs} == expected,
                'Incomplete fold/seed runs')
        for candidate in candidates:
            values = report['candidates'][candidate]['oof_by_seed']
            require(set(values) == {str(s) for s in SEEDS}, 'Incomplete OOF seeds')
            selected = report['selection']['checks_by_candidate'][candidate]
            require(set(selected['checks']) == set(FAILURES), 'Selection rule changed')
            require(selected['passed'] == all(selected['checks'].values()) and
                    set(selected['failed_checks']) == {k for k, v in selected['checks'].items() if not v},
                    'Selection checks internally inconsistent')
            oof.append(dict(round=label, candidate=candidate, by_seed={str(s): metrics(values[str(s)]) for s in SEEDS},
                passed=selected['passed'], nonnegative_folds=selected['nonnegative_folds'],
                failed_checks=selected['failed_checks'], checks=selected['checks']))
        for run in runs:
            folds.append(dict(round=label, candidate=run['candidate'], seed=run['seed'], fold=run['fold_id'],
                              metrics=metrics(run['metrics'])))
    require([r['candidate'] for r in oof if r['passed']] == ['LF0'], 'Unexpected fixed selection result')
    report = dict(schema='cross_domain_complete_development_tables_v1', sources=dict(prototype=pmeta, linear=lmeta),
        candidates=14, fold_seed_runs=84, selected='LF0', oof=oof, folds=folds,
        scope=['5-shot第1次支持试验，按父场景三折；仅已授权留出正点和源高置信未标注代理',
               '正确率和CE按同类条目平均再18类等权，采用完整OOF汇总，非三折均值简单替代',
               '未标注代理不是base GT，质量损失/接管率不是真实精度或全场景HM',
               '选型已使用这些结果；不作为独立测试，LF01仅预指定保护机制对照',
               '两种子逐一呈现；84条折种子结果全部保留，不删失败项'])
    report['report_sha256'] = canonical(report)
    lines = ['# 支持内部开发：完整候选与失败记录', '',
             '所有结果均来自已完成的支持内部开发。下表每格依次为训练种子20261106 / 20261107。正确率与接管率单位为%，质量损失和CE为原始数值。代理指标不等于真实基类精度。', '',
             '| 轮次 | 候选 | 留出正点正确率 | 留出CE | 代理质量损失 | 代理接管率 | 不劣折/种子数 | 选择结果 |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for row in oof:
        verdict = '参照，不参与优胜' if row['candidate'] == 'B1' else ('通过' if row['passed'] else '未通过')
        lines.append('| %s | %s | %s | %s | %s | %s | %d/6 | %s |' %
            (row['round'], row['candidate'], pair(row, 'macro_positive_accuracy', 100, 2),
             pair(row, 'macro_positive_ce'), pair(row, 'proxy_mass_loss'), pair(row, 'proxy_takeover', 100, 2),
             row['nonnegative_folds'], verdict))
    lines += ['', '## 未通过条件与代理覆盖', '',
              '| 候选 | 代理有效条目数（两种子） | 代理点数（两种子） | 未通过条件 |', '|---|---:|---:|---|']
    for row in oof:
        failures = '；'.join(FAILURES[k] for k in row['failed_checks']) or '无'
        lines.append('| %s | %s | %s | %s |' % (row['candidate'], pair(row, 'proxy_valid_entries', decimals=0),
                     pair(row, 'proxy_points', decimals=0), failures))
    lines += ['', '## 全部折与种子结果', '',
              '下列84行用于检查波动，不将折视为独立测试集，不从中挑最好一折报告。', '',
              '| 轮次 | 候选 | 折 | 种子 | 正点正确率（%） | CE | 代理接管率（%） | 代理有效条目 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in folds:
        m = row['metrics']
        takeover = '不适用' if m['proxy_takeover'] is None else '%.2f' % (m['proxy_takeover'] * 100)
        lines.append('| %s | %s | %d | %d | %.2f | %.4f | %s | %d |' %
            (row['round'], row['candidate'], row['fold'], row['seed'], 100*m['macro_positive_accuracy'],
             m['macro_positive_ce'], takeover, m['proxy_valid_entries']))
    lines += ['', '## 证据范围', ''] + ['- ' + text for text in report['scope']]
    lines += ['', '源文件字节哈希及规范JSON自哈希分别保存在配套JSON，二者不混用。正式查询确认另见完整主表。', '']
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'development_tables.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    (output / '支持内部开发完整表.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(candidates=14, fold_seed_runs=84, selected='LF0', out=str(output),
                          report_sha256=report['report_sha256']), ensure_ascii=False))


if __name__ == '__main__':
    main()
