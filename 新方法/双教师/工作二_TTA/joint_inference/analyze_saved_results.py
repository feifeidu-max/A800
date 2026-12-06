#!/usr/bin/env python
"""Read-only post-evaluation statistics from saved predictions; no model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ARMS = ('baseline', 'knn', 'graph', 'no_structure', 'fixed', 'joint', 'shuffled')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metric(cm):
    cm = np.asarray(cm, dtype=np.int64)
    inter = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(axis=-2) + cm.sum(axis=-1) - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0) * 100
    base, novel = iou[..., :12].mean(axis=-1), iou[..., 12:].mean(axis=-1)
    hm = np.divide(2 * base * novel, base + novel, out=np.zeros_like(base), where=base + novel > 0)
    return dict(base=np.asarray(base).tolist(), novel=np.asarray(novel).tolist(),
                hm=np.asarray(hm).tolist(), miou=iou.mean(axis=-1).tolist(), iou=iou.tolist())


def pair_counts(before, after, mask, names, maximum=8):
    c = len(names)
    counts = np.bincount(before[mask] * c + after[mask], minlength=c * c).reshape(c, c)
    order = np.argsort(-counts.ravel(), kind='stable')
    return [dict(before=names[int(k // c)], after=names[int(k % c)], points=int(counts.ravel()[k]))
            for k in order[:maximum] if counts.ravel()[k] > 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    root, data = Path(args.runs_root), Path(args.data_root)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Do not replace an existing post-evaluation report: ' + str(out))
    run = load(root / 'test/run.json')
    frozen = load(root / 'frozen_settings.json')
    manifest = load(root / 'bank_k5r1/manifest.json')
    gates = load(root / 'gates.json')
    assert run['status'] == 'completed' and run['model_unchanged']
    names, scenes, seeds = run['class_names'], run['scenes'], run['seeds']
    c = len(names)
    lookup = np.full(201, -1, dtype=np.int64)
    for item in manifest['classes']:
        lookup[item['raw_class_id']] = item['class_id']
    rows = [load(p) for p in sorted((root / 'test/scenes').glob('*.json'))]
    bykey = {(r['scene'], r['seed'], r['tag']): r for r in rows}
    expected = {(sc, sd, cfg['name']) for sc in scenes for sd in seeds for cfg in frozen['configs']}
    assert len(rows) == len(bykey) and set(bykey) == expected
    assert len(scenes) == len(set(scenes)) == 312
    chosen = frozen['chosen']
    chosen_rows = {sd: {arm: [bykey[(sc, sd, chosen[arm])] for sc in scenes] for arm in ARMS}
                   for sd in seeds}
    main_metrics, same_metrics, time_report, class_report = {}, {}, {}, {}
    bootstrap_cms = {}
    for sd in seeds:
        main_metrics[sd], same_metrics[sd], time_report[sd], class_report[sd] = {}, {}, {}, []
        bootstrap_cms[sd] = {}
        for arm in ARMS:
            selected = chosen_rows[sd][arm]
            cm = np.asarray([r['confusion'][arm] for r in selected], dtype=np.int64)
            bootstrap_cms[sd][arm] = cm
            m = metric(cm.sum(axis=0))
            for field in ('base', 'novel', 'hm', 'miou'):
                assert abs(m[field] - gates['seeds'][str(sd)]['metrics'][arm][field]) < 1e-10
            main_metrics[sd][arm] = m
            same = [bykey[(sc, sd, chosen['joint'])] for sc in scenes]
            same_metrics[sd][arm] = metric(np.asarray([r['confusion'][arm] for r in same]).sum(axis=0))
            stages = {}
            for field in ('prepare_s', 'forward_s', 'aggregate_s', 'total_s'):
                vals = np.asarray([r['extraction']['timings'][field] for r in selected])
                stages['extract_' + field] = dict(sum=float(vals.sum()), mean=float(vals.mean()),
                                                p50=float(np.quantile(vals, .5)), p95=float(np.quantile(vals, .95)))
            for field in ('shared', 'geometry', 'solve', 'decode'):
                vals = np.asarray([r['diagnostics'][arm].get('timing_seconds', {}).get(field, 0) for r in selected])
                stages[field] = dict(sum=float(vals.sum()), mean=float(vals.mean()),
                                     p50=float(np.quantile(vals, .5)), p95=float(np.quantile(vals, .95)))
            encoding = np.asarray([r['extraction']['seconds'] for r in selected])
            module = np.asarray([r['timings'][arm] for r in selected])
            total = encoding + module
            time_report[sd][arm] = dict(stages=stages, encoding_sum=float(encoding.sum()),
                                      module_sum=float(module.sum()), total_sum=float(total.sum()),
                                      total_mean=float(total.mean()), p50=float(np.quantile(total, .5)),
                                      p95=float(np.quantile(total, .95)),
                                      feature_reference_ratio=float(total.sum() / encoding.sum()))
        for idx, name in enumerate(names):
            delta = main_metrics[sd]['joint']['iou'][idx] - main_metrics[sd]['baseline']['iou'][idx]
            class_report[sd].append(dict(class_id=idx, name=name, is_base=idx < 12,
                                        baseline=main_metrics[sd]['baseline']['iou'][idx],
                                        joint=main_metrics[sd]['joint']['iou'][idx], delta=delta))

    # Parent scans are resampled together. Both inference seeds share each draw.
    parents = sorted({sc.split('_')[0] for sc in scenes})
    parent_index = np.asarray([parents.index(sc.split('_')[0]) for sc in scenes])
    rng = np.random.default_rng(20261108)
    count_draws = rng.multinomial(len(parents), np.full(len(parents), 1 / len(parents)), size=args.bootstrap)
    stats = {}
    samples = {}
    for sd in seeds:
        samples[sd] = {}
        for arm in ARMS:
            cm = bootstrap_cms[sd][arm]
            # Keeping only inter/union is enough because both add exactly across scenes.
            inter = np.diagonal(cm, axis1=1, axis2=2)
            union = cm.sum(axis=1) + cm.sum(axis=2) - inter
            pi, pu = np.zeros((len(parents), c)), np.zeros((len(parents), c))
            np.add.at(pi, parent_index, inter)
            np.add.at(pu, parent_index, union)
            bi, bu = count_draws @ pi, count_draws @ pu
            iou = np.divide(bi, bu, out=np.zeros_like(bi), where=bu > 0) * 100
            b, n = iou[:, :12].mean(axis=1), iou[:, 12:].mean(axis=1)
            samples[sd][arm] = 2 * b * n / np.maximum(b + n, 1e-20)
        stats[sd] = {}
        for comparator in ('baseline', 'knn', 'no_structure', 'fixed', 'shuffled'):
            vals = samples[sd]['joint'] - samples[sd][comparator]
            stats[sd][comparator] = dict(point=main_metrics[sd]['joint']['hm'] - main_metrics[sd][comparator]['hm'],
                                         percentile95=np.quantile(vals, [.025, .975]).tolist())
    paired_mean_ci = {}
    for comparator in ('baseline', 'fixed', 'shuffled'):
        vals = np.mean([samples[sd]['joint'] - samples[sd][comparator] for sd in seeds], axis=0)
        paired_mean_ci[comparator] = dict(point=float(np.mean([stats[sd][comparator]['point'] for sd in seeds])),
                                          percentile95=np.quantile(vals, [.025, .975]).tolist())

    # Cases are chosen by saved net point corrections, without tuning any predictions.
    ranked = []
    for sc in scenes:
        net = []
        for sd in seeds:
            tr = bykey[(sc, sd, chosen['joint'])]['transitions']['joint']
            net.append(tr['corrected'] - tr['damaged'])
        ranked.append((float(np.mean(net)), sc))
    ranked.sort()
    case_scenes = [v[1] for v in ranked[:4]] + [v[1] for v in ranked[-2:][::-1]]
    cases, prediction_comparison = [], {}
    sums = {sd: {k: 0 for k in ('valid_points', 'raw_points', 'joint_shuffled_prediction_diff',
                                'joint_shuffled_accept_diff', 'joint_fixed_prediction_diff',
                                'joint_fixed_accept_diff')} for sd in seeds}
    for index, sc in enumerate(scenes):
        label_path = data / 'val' / sc / 'segment200.npy'
        raw = np.asarray(np.load(label_path, allow_pickle=False), dtype=np.int64).reshape(-1)
        assert np.all((raw >= -1) & (raw < len(lookup)))
        y = np.full(raw.shape, -1, dtype=np.int64)
        good = raw >= 0
        y[good] = lookup[raw[good]]
        valid = y >= 0
        for sd in seeds:
            row = bykey[(sc, sd, chosen['joint'])]
            pred_path = Path(row['prediction_path'])
            assert digest(pred_path) == row['prediction_sha256']
            with np.load(pred_path, allow_pickle=False) as z:
                preds = {arm: z[arm].astype(np.int64) for arm in ARMS}
                masks = {arm: z['accepted__' + arm].astype(bool) for arm in ARMS}
            assert len(y) == row['n_points']
            # Recompute every same-setting confusion directly from saved point predictions.
            for arm in ARMS:
                cm = np.bincount(y[valid] * c + preds[arm][valid], minlength=c * c).reshape(c, c)
                assert np.array_equal(cm, np.asarray(row['confusion'][arm]))
                assert np.array_equal(preds[arm][~masks[arm]], preds['baseline'][~masks[arm]])
            sums[sd]['valid_points'] += int(valid.sum())
            sums[sd]['raw_points'] += len(y)
            for other in ('shuffled', 'fixed'):
                sums[sd]['joint_' + other + '_prediction_diff'] += int(np.count_nonzero(valid & (preds['joint'] != preds[other])))
                sums[sd]['joint_' + other + '_accept_diff'] += int(np.count_nonzero(masks['joint'] != masks[other]))
            if sc in case_scenes:
                baseline, joint = preds['baseline'], preds['joint']
                damaged = valid & (baseline == y) & (joint != y)
                corrected = valid & (baseline != y) & (joint == y)
                changed = valid & (baseline != joint)
                ac = masks['joint'] & valid
                per_class = []
                for ci, name in enumerate(names):
                    gt = valid & (y == ci)
                    if gt.any():
                        per_class.append(dict(name=name, target=int(gt.sum()),
                                              damaged=int(np.count_nonzero(gt & damaged)),
                                              corrected=int(np.count_nonzero(gt & corrected)),
                                              accepted=int(np.count_nonzero(gt & ac))))
                per_class.sort(key=lambda item: item['corrected'] - item['damaged'])
                cases.append(dict(scene=sc, seed=sd, selection='four worst and two best by mean net correction over both seeds',
                                  raw_points=len(y), valid_points=int(valid.sum()),
                                  accepted_valid=int(ac.sum()), corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                                  changed=int(changed.sum()),
                                  accepted_accuracy_before=float(np.mean(baseline[ac] == y[ac])) if ac.any() else None,
                                  accepted_accuracy_after=float(np.mean(joint[ac] == y[ac])) if ac.any() else None,
                                  harmful_transitions=pair_counts(baseline, joint, damaged, names),
                                  helpful_transitions=pair_counts(baseline, joint, corrected, names),
                                  per_target_class=per_class,
                                  joint_vs_shuffled_valid_diff=int(np.count_nonzero(valid & (joint != preds['shuffled']))),
                                  joint_vs_fixed_valid_diff=int(np.count_nonzero(valid & (joint != preds['fixed']))),
                                  joint_diagnostics=row['diagnostics']['joint'],
                                  source_prediction_sha256=row['prediction_sha256'], label_sha256=digest(label_path)))
        if (index + 1) % 50 == 0 or index + 1 == len(scenes):
            print('verified saved predictions against labels: {}/{}'.format(index + 1, len(scenes)), flush=True)
    chosen_same = [bykey[(sc, sd, chosen['joint'])] for sd in seeds for sc in scenes]
    max_gpu = max(r['extraction']['peak_gpu_bytes'] for r in chosen_same)
    max_rss = max(r['extraction']['max_rss_kb'] for r in chosen_same)
    result = dict(created_unix=time.time(), script_sha256=digest(__file__),
                  inputs=dict(test_run_sha256=digest(root / 'test/run.json'), gates_sha256=digest(root / 'gates.json'),
                              frozen_sha256=digest(root / 'frozen_settings.json'), manifest_sha256=digest(root / 'bank_k5r1/manifest.json')),
                  checks=dict(exact_record_set=True, main_metrics_reproduced=True,
                              all_same_setting_confusions_recomputed_from_saved_predictions=True,
                              saved_prediction_hashes=True, null_identity=True,
                              model_inference_performed=False, parameters_changed=False),
                  main_metrics=main_metrics, same_settings_metrics=same_metrics, class_deltas=class_report,
                  timing=time_report, bank_timing=manifest['timings'], bank_bytes=manifest['memory_bytes'],
                  feature_capture_peak_gpu_bytes=max_gpu, observed_process_high_water_rss_kb=max_rss,
                  prediction_comparison=sums,
                  bootstrap=dict(replicates=args.bootstrap, seed=20261108, parent_groups=len(parents),
                                 unit='parent scene; same resampling indices across arms and inference seeds',
                                 missing_class_rule='zero IoU if resampled union is zero, matching implementation metric',
                                 per_seed=stats, two_seed_mean=paired_mean_ci,
                                 limitation='Post-evaluation descriptive intervals for this fixed registration/model; not new trials, not a selection rule.'),
                  case_selection=case_scenes, cases=cases,
                  limitation='Feature-reference timing includes feature hook download and aggregation; no claim of pure official baseline efficiency.')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(out), checks=result['checks'], case_selection=case_scenes,
                          bootstrap=result['bootstrap']['two_seed_mean']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
