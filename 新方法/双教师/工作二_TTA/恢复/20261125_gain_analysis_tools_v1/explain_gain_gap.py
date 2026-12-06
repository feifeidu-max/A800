"""Explain why ScanNet++ gains exceed ScanNet200 using sealed confusion matrices."""
import json
import numpy as np
from pathlib import Path

ARCH = Path(r'C:\Ai\a800\新方法\双教师\工作二_TTA\实验记录\20261123_hop3d_transfer\final_artifact_archive_a1\extracted')
RUNS = ARCH / 'runs'
SETTINGS = [('sc200_k1', 57), ('sc200_k5', 57), ('scpp_k1', 30), ('scpp_k5', 30)]
BASE = 12


def class_iou(cm):
    diag = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    union = row + col - diag
    out = np.zeros_like(diag)
    nz = union > 0
    out[nz] = 100.0 * diag[nz] / union[nz]
    return out


def hm(b, n):
    return 0.0 if b + n == 0 else 2 * b * n / (b + n)


def main():
    report = {}
    for key, classes in SETTINGS:
        src, raw = [], []
        nll_base, nll_sel = [], []
        for reg in range(1, 6):
            folder = RUNS / ('%s_r%d_evaluate_s20261106_a1' % (key, reg))
            with np.load(str(folder / 'confusion.npz'), allow_pickle=False) as z:
                cm = z['confusion'].copy()
                branches = [str(v) for v in z['branches']]
            assert cm.shape[0] == 2 and len(branches) == 3 or cm.shape[0] in (2, 3)
            i_src = branches.index('source')
            i_raw = branches.index('raw')
            # confusion layout: (seeds, branches, C, C)
            if cm.ndim == 4:
                per_seed_src = cm[:, i_src]
                per_seed_raw = cm[:, i_raw]
            else:
                per_seed_src = cm[i_src][None]
                per_seed_raw = cm[i_raw][None]
            for a, b in zip(per_seed_src, per_seed_raw):
                src.append(class_iou(a))
                raw.append(class_iou(b))
            sel = json.loads((RUNS / ('%s_r%d_select_s20261106_a1' % (key, reg)) / 'selection.json').read_text(encoding='utf-8'))
            nll_base.append(sel['baseline_nll'])
            nll_sel.append(sel['selected_nll'])
        src = np.array(src)
        raw = np.array(raw)
        assert src.shape[1] == classes, (key, src.shape)
        ms = src.mean(axis=0)
        mr = raw.mean(axis=0)
        delta = mr - ms
        b_s, n_s = ms[:BASE].mean(), ms[BASE:].mean()
        b_r, n_r = mr[:BASE].mean(), mr[BASE:].mean()
        # HM sensitivity at the mean operating point
        dh_dn = 2 * b_s ** 2 / (b_s + n_s) ** 2
        dh_db = 2 * n_s ** 2 / (b_s + n_s) ** 2
        row = {
            'classes': classes,
            'source_base': b_s, 'source_novel': n_s,
            'raw_base': b_r, 'raw_novel': n_r,
            'source_hm': hm(b_s, n_s), 'raw_hm': hm(b_r, n_r),
            'delta_base': b_r - b_s, 'delta_novel': n_r - n_s,
            'delta_hm': hm(b_r, n_r) - hm(b_s, n_s),
            'headroom_novel': 100 - n_s,
            'headroom_base': 100 - b_s,
            'delta_novel_per_headroom': (n_r - n_s) / max(1e-9, 100 - n_s),
            'hm_sensitivity_dN': float(dh_dn),
            'hm_sensitivity_dB': float(dh_db),
            'classes_improved': int((delta > 0).sum()),
            'novel_classes_improved': int((delta[BASE:] > 0).sum()),
            'base_classes_improved': int((delta[:BASE] > 0).sum()),
            'dead_classes_source_lt5': int((ms < 5).sum()),
            'pearson_source_vs_delta': float(np.corrcoef(ms, delta)[0, 1]),
            'pearson_novel_only': float(np.corrcoef(ms[BASE:], delta[BASE:])[0, 1]),
            'nll_baseline_mean': float(np.mean(nll_base)),
            'nll_selected_mean': float(np.mean(nll_sel)),
            'nll_relative_reduction_pct': float(100 * (1 - np.mean(nll_sel) / np.mean(nll_base))),
            'worst5_classes': [[int(c), round(float(ms[c]), 2), round(float(delta[c]), 2)]
                               for c in np.argsort(ms)[:5]],
            'best5_gain_classes': [[int(c), round(float(ms[c]), 2), round(float(delta[c]), 2)]
                                   for c in np.argsort(-delta)[:5]],
        }
        report[key] = row
    for key, row in report.items():
        print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in row.items() if k not in ('worst5_classes', 'best5_gain_classes')},
                              ensure_ascii=False))
        print('   worst-source classes [idx, srcIoU, dIoU]:', row['worst5_classes'])
        print('   largest-gain classes [idx, srcIoU, dIoU]:', row['best5_gain_classes'])
    out = Path(__file__).resolve().parents[1] / '20261125_why_scpp_gain_larger_a1.json'
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
