"""Render the scoped PDCAT extension figures from frozen diagnostic receipts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parent / 'evidence'
E1_FILE = EVIDENCE / 'week1_equal_budget_cpu_v1/E1_equal_budget_label_audit_sc200_k5_week1.json'
E1_SHA256 = '6defac05be41975dc2d0c2d6a4bfaf8306a7e003ece9d1bdf2090fa51f819070'
E3_ROOT = EVIDENCE / 'delivery_initial_v1'
SETTINGS = (
    ('ScanNet200', 1, 'delivery_sc200_k1_r2_original_v2'),
    ('ScanNet200', 5, 'delivery_sc200_k5_r2_original_v2'),
    ('ScanNet++', 1, 'delivery_scpp_k1_r2_original_v3'),
    ('ScanNet++', 5, 'delivery_scpp_k5_r2_original_v3'),
)
TEACHERS = {'semantic': 'Semantic teacher', 'instance': 'Instance teacher', 'consensus': 'Dual-teacher consensus'}


def verified_json(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Frozen input digest mismatch: {}'.format(path))
    return json.loads(data)


def load_teacher_audit():
    audit = verified_json(E1_FILE, E1_SHA256)
    assert audit['cpu_only'] and audit['optimizer_updates'] == 0
    scenes = audit['scenes']
    assert len(scenes) == len({row['scene'] for row in scenes}) == 32
    assert all(len({row['modes'][mode]['selected'] for mode in TEACHERS}) == 1 for row in scenes)
    assert sum(all(row['modes'][m]['scorable'] > 0 for m in TEACHERS) for row in scenes) == 29
    for mode in TEACHERS:
        row = audit['totals'][mode]
        for key in ('selected', 'scorable', 'correct'):
            assert row[key] == sum(scene['modes'][mode][key] for scene in scenes)
        assert row['selected'] == 108063 and 0 <= row['correct'] <= row['scorable'] <= row['selected']
        assert math.isclose(row['precision_pct'], 100 * row['correct'] / row['scorable'])
    return audit


def load_delivery():
    receipt = json.loads((E3_ROOT / 'receipt.json').read_bytes())
    assert receipt['benchmark_score_eligible'] is False
    rows = []
    for dataset, shot, run in SETTINGS:
        hashes = receipt['files'][run]
        data = {name: verified_json(E3_ROOT / run / name, sha) for name, sha in hashes.items()}
        proof = data['verification.json']
        assert data['state.json']['status'] == 'completed' and proof['optimizer_updates'] == 0
        assert proof['checks'] and all(proof['checks'].values())
        for batch in (1, 2):
            entry = data['batch_{:02d}.json'.format(batch)]
            assert entry['batch_index'] + 1 == batch and entry['optimizer_updates'] == 0
            assert entry['loss_agrees'] and entry['max_loss_difference'] == 0
            assert entry['target_replay_equal'] and entry['pseudo_mask_replay_equal']
            assert entry['weighted_ce_is_gradient_fraction'] is False
            delivery = entry['delivery']
            sources = delivery['sources']
            anchor, valid = sources['anchor']['count'], delivery['counts']['valid_points']
            ce = entry['original_seg_loss']
            assert sources['anchor']['available'] and 0 <= anchor <= valid and ce > 0 and valid > 0
            assert anchor == delivery['counts']['anchor']
            assert sum(x['count'] for x in sources.values()) == valid
            weighted = {k: value['weighted_CE_contribution'] for k, value in sources.items()}
            assert math.isclose(sum(weighted.values()), ce, abs_tol=1e-6, rel_tol=1e-6)
            assert 0 <= weighted['anchor'] <= ce
            trace = entry.get('pre_sampling_trace')
            cached = gated = None
            if trace is not None:
                cached = sum(trace['candidate_anchor_points'])
                gated = sum(trace['anchor_points_after_native_gate'])
                assert 0 <= anchor <= gated <= cached
            rows.append(dict(dataset=dataset, shot=shot, micro_batch=batch, valid_targets=valid,
                             final_anchor_targets=anchor, anchor_target_share_pct=100 * anchor / valid,
                             anchor_weighted_CE=weighted['anchor'], total_segmentation_CE=ce,
                             anchor_loss_share_pct=100 * weighted['anchor'] / ce,
                             cached_anchors=cached, after_native_gate=gated))
    assert len(rows) == 8
    return rows


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_teacher_table(folder, audit):
    teacher_rows = [{'mode': key, **audit['totals'][key]} for key in TEACHERS]
    write_csv(folder / 'equal_budget_teacher_audit.csv', teacher_rows)
    row_end = ' ' + chr(92) * 2
    lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{Equal-budget anchor label accuracy on 32 fixed ScanNet200 5-shot training scenes. '
             r'Each mode selects 108,063 anchors with identical per-scene and per-class quotas. '
             r'Accuracy is measured only on selected points with known training-set annotations.}',
             r'\label{tab:equal-budget-anchor-audit}', r'\begin{tabular}{lrrr}', r'\hline',
             r'Teacher & Scorable & Correct & Accuracy (\%)' + row_end, r'\hline']
    for row in teacher_rows:
        values = [TEACHERS[row['mode']], '{:,}'.format(row['scorable']), '{:,}'.format(row['correct']),
                  '{:.2f}'.format(row['precision_pct'])]
        if row['mode'] == 'consensus':
            values[-1] = r'\textbf{' + values[-1] + '}'
        lines.append(' & '.join(values) + row_end)
    lines.extend((r'\hline', r'\end{tabular}', r'\end{table}'))
    with (folder / 'equal_budget_teacher_audit.tex').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')


def render_delivery(folder, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.2, 'axes.labelsize': 8.6,
                         'axes.titlesize': 10.0, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.7, 'pdf.fonttype': 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.25, 3.65), gridspec_kw={'width_ratios': [1.17, 1]})
    fig.subplots_adjust(left=0.222, right=0.970, top=0.790, bottom=0.218, wspace=0.56)
    ys = [7.0, 6.28, 5.22, 4.50, 3.44, 2.72, 1.66, 0.94]
    targets = [row['anchor_target_share_pct'] for row in rows]
    loss = [row['anchor_loss_share_pct'] for row in rows]
    for y, a, b in zip(ys, targets, loss):
        left.hlines(y, min(a, b), max(a, b), color='#AEBAC1', linewidth=1.35, zorder=2)
    left.scatter(targets, ys, s=34, facecolors='white', edgecolors='#1E5F87', linewidths=1.1,
                 clip_on=False, label='Supervised points', zorder=3)
    left.scatter(loss, ys, s=14, color='#B35428', marker='D', linewidths=0, clip_on=False,
                 label='Weighted seg. CE', zorder=4)
    left.set_yticks(ys, ['{} {}-shot / B{}'.format(r['dataset'], r['shot'], r['micro_batch']) for r in rows])
    left.set(ylim=(0.55, 7.40), xlim=(-0.18, 6.48), xticks=[0, 2, 4, 6], xlabel='Share attributed to anchors (%)')
    left.tick_params(axis='y', length=0, pad=5)
    left.grid(axis='x', color='#DDE3E7', linewidth=0.7)
    left.set_title('(a) Anchors in the training loss', loc='left', pad=27, fontweight='bold')
    left.legend(loc='lower left', bbox_to_anchor=(-0.03, 1.005), ncol=2, frameon=False, fontsize=7.7,
                handletextpad=0.4, columnspacing=1.0, borderaxespad=0)

    traced = [r for r in rows if r['dataset'] == 'ScanNet++' and r['shot'] == 5]
    assert len(traced) == 2 and all(row['cached_anchors'] is not None for row in traced)
    for index, (row, color, marker) in enumerate(zip(traced, ['#32495B', '#28776B'], ['o', 's'])):
        counts = [row[k] for k in ('cached_anchors', 'after_native_gate', 'final_anchor_targets')]
        right.plot(range(3), counts, color=color, marker=marker, markersize=4.4, linewidth=1.5,
                   label='Micro-batch {}'.format(row['micro_batch']))
        for stage, count in enumerate(counts):
            final_zero = stage == 2 and index == 0
            offset = (7, 0) if final_zero else (0, 7)
            right.annotate('{:,}'.format(count), (stage, count), xytext=offset, textcoords='offset points',
                           ha='left' if final_zero else 'center', va='center' if final_zero else 'bottom',
                           fontsize=8.1, color=color)
    right.set(ylim=(-145, 2150), xlim=(-0.18, 2.21), yticks=[0, 500, 1000, 1500, 2000], ylabel='Anchor points')
    right.set_xticks(range(3), ['Cached\ncandidates', 'After native\nlabel gate', 'In final\ntargets'])
    right.grid(axis='y', color='#DDE3E7', linewidth=0.7)
    right.set_title('(b) ScanNet++ 5-shot', loc='left', pad=27, fontweight='bold')
    right.legend(loc='lower left', bbox_to_anchor=(-0.03, 1.005), ncol=2, frameon=False, fontsize=7.7,
                 handletextpad=0.45, columnspacing=1.1, borderaxespad=0)
    fig.text(0.222, 0.019, 'Zero-update initialization audit; two micro-batches per setting. Loss share is not gradient share.',
             fontsize=7.5, color='#44525C')
    fig.savefig(folder / 'anchor_supervision_delivery.pdf')
    fig.savefig(folder / 'anchor_supervision_delivery.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EVIDENCE / 'week1_extension_figures_v2')
    args = parser.parse_args()
    audit, rows = load_teacher_audit(), load_delivery()
    args.out.mkdir(parents=True, exist_ok=False)
    write_teacher_table(args.out, audit)
    write_csv(args.out / 'anchor_supervision_delivery_data.csv', rows)
    render_delivery(args.out, rows)
    print('Verified 32 teacher-audit scenes and 8 zero-update micro-batches.')


if __name__ == '__main__':
    main()
