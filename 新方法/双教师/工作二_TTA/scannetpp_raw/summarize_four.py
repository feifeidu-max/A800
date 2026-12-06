"""Aggregate four-setting evaluation seals into one report; read-only."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109')
OUT = ROOT / 'summary' / 'four_settings_attempt1'
SETTINGS = (('sc200', 1, 'ScanNet200 1-shot'), ('sc200', 5, 'ScanNet200 5-shot'),
            ('scpp', 1, 'ScanNet++ 1-shot'), ('scpp', 5, 'ScanNet++ 5-shot'))
METRICS = ('base_iou', 'novel_iou', 'hm', 'miou', 'accuracy')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def main():
    ledger = load(ROOT / 'plans_v1/source_ledger.json')['entries']
    result = {}
    for dataset, shot, label in SETTINGS:
        rows = {}
        for regis in range(1, 6):
            key = '%s_k%d_r%d' % (dataset, shot, regis)
            if ledger[key].get('already_completed'):
                rows[regis] = dict(reference='completed_in_20261108_five_registrations')
                continue
            job = ROOT / 'jobs' / ('%s_evaluate_s20261106_a1' % key)
            run = ROOT / 'runs' / ('%s_evaluate_s20261106_a1' % key)
            if not (job / 'state.json').is_file():
                rows[regis] = dict(status='pending')
                continue
            state = load(job / 'state.json')
            if state.get('status') != 'complete':
                rows[regis] = dict(status=state.get('status'), error=state.get('error'))
                continue
            metrics = load(run / 'metrics.json')
            selection = None
            select_job = ROOT / 'jobs' / ('%s_select_s20261106_a1' % key)
            if (select_job / 'state.json').is_file():
                select_state = load(select_job / 'state.json')
                if select_state.get('status') == 'complete':
                    selection = load(ROOT / 'runs' / ('%s_select_s20261106_a1' % key) / 'selection.json')
            mean = metrics['equal_seed_mean']
            row = dict(status='complete', seal_sha256=state['seal_sha256'],
                       metrics={branch: {name: mean[branch][name] for name in METRICS} for branch in ('source', 'raw')},
                       delta={name: mean['raw'][name] - mean['source'][name] for name in METRICS},
                       per_seed=[{branch: {name: seed[branch][name] for name in METRICS} for branch in ('source', 'raw')}
                                 for seed in metrics['per_seed']])
            if selection:
                row['selection'] = dict(lambda_rel=selection.get('lambda_rel'), temperature=selection.get('temperature'),
                                        alpha=selection.get('alpha'), fold_strategy=selection.get('fold_strategy'),
                                        fold_count=selection.get('fold_count'), fit_count=selection.get('fit_count'))
            rows[regis] = row
        complete = [row for row in rows.values() if row.get('status') == 'complete']
        aggregate = None
        if complete:
            aggregate = {}
            for branch in ('source', 'raw'):
                aggregate[branch] = {name: sum(row['metrics'][branch][name] for row in complete) / len(complete)
                                     for name in METRICS}
            aggregate['delta'] = {name: aggregate['raw'][name] - aggregate['source'][name] for name in METRICS}
            aggregate['registrations'] = len(complete)
        result['%s_k%d' % (dataset, shot)] = dict(label=label, rows=rows, aggregate=aggregate)
    OUT.mkdir(parents=True, exist_ok=True)
    value = dict(schema_version=1, settings=result,
                 policy='per-seed pooled confusion; seed mean; then equal-weight registrations; percentages')
    with (OUT / 'summary.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    lines = ['# 四设置成熟 raw 汇总', '',
             '本文件由封存评价件自动汇总；每注册先平均两个推理 RNG，再跨注册等权。未完成的注册明确标注。', '',
             '| 设置 | 注册 | source HM | raw HM | ΔHM | ΔBase | ΔNovel | ΔmIoU | ΔAcc |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, block in result.items():
        for regis, row in sorted(block['rows'].items()):
            if row.get('status') != 'complete':
                lines.append('| %s | %d | — | — | — | — | — | — | — |' % (block['label'], regis))
                continue
            m, d = row['metrics'], row['delta']
            lines.append('| %s | %d | %.6f | %.6f | %+.6f | %+.6f | %+.6f | %+.6f | %+.6f |' % (
                block['label'], regis, m['source']['hm'], m['raw']['hm'], d['hm'], d['base_iou'],
                d['novel_iou'], d['miou'], d['accuracy']))
        if block['aggregate']:
            a = block['aggregate']
            lines.append('| **%s 均值** | %d | %.6f | %.6f | %+.6f | %+.6f | %+.6f | %+.6f | %+.6f |' % (
                block['label'], a['registrations'], a['source']['hm'], a['raw']['hm'], a['delta']['hm'],
                a['delta']['base_iou'], a['delta']['novel_iou'], a['delta']['miou'], a['delta']['accuracy']))
    lines += ['', 'ScanNet200 5-shot 为既有封存结果（+0.722374pp），不重跑。', '']
    with (OUT / 'report.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(out=str(OUT), summary_sha256=sha(OUT / 'summary.json'),
                          report_sha256=sha(OUT / 'report.md')), ensure_ascii=False))


if __name__ == '__main__':
    main()
