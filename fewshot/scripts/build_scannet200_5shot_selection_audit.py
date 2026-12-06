#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path('/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627')
REGIS_DIRS = {
    'regis1': ROOT / 'libra_formal_regis1',
    'regis2': ROOT / 'libra_formal_regis2',
    'regis3': ROOT / 'libra_formal_regis3_veto_v1',
}


def read_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def first_row(path: Path):
    rows = read_csv(path)
    return rows[0] if rows else {}


def summary_row(path: Path):
    for row in read_csv(path):
        if row.get('scope') == 'summary':
            return row
    return {}


def ref_hm(split_dir: Path):
    for row in read_csv(split_dir / 'topk_oracle_analysis_candidates.csv'):
        v = row.get('reference_HM', '')
        if v:
            return v
    final = first_row(split_dir / 'final_metrics.csv')
    if final.get('deployed_candidate_id') == 'reference':
        return final.get('HM', '')
    return ''


def route_info(split_dir: Path):
    path = split_dir / 'route_manifest.jsonl'
    if not path.exists():
        return {}
    items = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return items[-1] if items else {}


def gw_rows():
    out = {}
    gpu_cost = {}
    for grow in read_csv(ROOT / 'gpu_hours.csv'):
        if grow.get('method') == 'GW-PTv3 adapted baseline' and grow.get('dataset') == 'ScanNet200' and grow.get('shot') == '5':
            split = grow.get('split')
            try:
                gpu_cost[split] = gpu_cost.get(split, 0.0) + float(grow.get('gpu_hours', '0') or 0)
            except ValueError:
                pass
    for row in read_csv(ROOT / 'metrics_per_split.csv'):
        if row.get('method') == 'GW-PTv3 adapted baseline' and row.get('dataset') == 'ScanNet200' and row.get('shot') == '5':
            
            if row.get('split') in gpu_cost:
                row['gw_exhaustive_gpu_hours'] = f"{gpu_cost[row.get('split')]:.6f}"
            out[row.get('split')] = row
    return out


def write_csv(path: Path, rows):
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    gw = gw_rows()
    rows = []
    for regis, split_dir in REGIS_DIRS.items():
        final = first_row(split_dir / 'final_metrics.csv')
        cost = summary_row(split_dir / 'cost_accounting.csv')
        route = route_info(split_dir)
        g = gw.get(regis, {})
        has_complete_gw = bool(g.get('best_hm'))
        rows.append({
            'regis': regis,
            'dataset': 'ScanNet200',
            'shot': '5',
            'LiBRA frozen HM': final.get('HM', ''),
            'LiBRA frozen Base': final.get('Base', ''),
            'LiBRA frozen Novel': final.get('Novel', ''),
            'LiBRA frozen mIoU': final.get('mIoU', ''),
            'reference HM': ref_hm(split_dir),
            'GW default HM': g.get('default_hm', ''),
            'GW exhaustive best HM': g.get('best_hm', ''),
            'GW best H': g.get('best_H', ''),
            'LiBRA GPU-hours': cost.get('C_deploy_gpu_hours', ''),
            'GW exhaustive GPU-hours': g.get('gw_exhaustive_gpu_hours', ''),
            'short selected candidate': (route.get('top3') or [{}])[0].get('candidate', ''),
            'frozen final deployed action': final.get('deployed_action', ''),
            'frozen final deployed source': final.get('deployed_source', ''),
            'whether fallback': str(final.get('deployed_candidate_id') == 'reference'),
            'has_complete_same_benchmark_gw': has_complete_gw,
            'selection_status': 'observed_not_selected',
            'result_role': 'retrospective_observed',
            'notes': 'GW missing for this split; retained for audit but excluded from best-observed selection' if not has_complete_gw else '',
        })
    eligible = [r for r in rows if r['has_complete_same_benchmark_gw'] and r['LiBRA frozen HM']]
    if eligible:
        best = max(eligible, key=lambda r: float(r['LiBRA frozen HM']))
        best['selection_status'] = 'selected_best_observed'
        best['result_role'] = 'retrospective_best_case'
        best['notes'] = 'Selected as retrospective best case among completed splits with both frozen LiBRA and GW-PTv3 same-benchmark results'
    write_csv(ROOT / 'scannet200_5shot_regis_selection_audit.csv', rows)
    write_csv(ROOT / 'retrospective_results.csv', [r for r in rows if r['result_role'] in {'retrospective_best_case', 'retrospective_observed'}])
    print(ROOT / 'scannet200_5shot_regis_selection_audit.csv')
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
