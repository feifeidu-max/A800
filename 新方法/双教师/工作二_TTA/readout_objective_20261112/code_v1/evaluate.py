"""Stage evaluate: the only stage that opens query ground truth.

Both prediction seals are verified, including branch/scene identity and every
member SHA, before any val label is read. Confusions are accumulated per scene,
RNG and branch; only pooled C x C matrices are summarised. The two RNG metrics
are averaged after each RNG has its own HM.
"""
import hashlib
import importlib.util
import io
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
SEEDS = (20261106, 20261107)
EXPECTED_BRANCHES = ('source', 'zero_increment', 'raw13', 'raw22', 'uniform22', 'class22',
                     'source_ce_room', 'plain_ce_room', 'source_bias_room', 'source_ce_uniform')
LEGACY_NAMES = ('raw13', 'raw22', 'uniform22', 'class22')
NEW_NAMES = ('source_ce_room', 'plain_ce_room', 'source_bias_room', 'source_ce_uniform')
METRIC_KEYS = ('hm', 'base_iou', 'novel_iou', 'miou', 'accuracy')


def _feature_io(dataset):
    if dataset == 'sc200':
        base = BUNDLE / 'joint_inference'
    else:
        common.need(dataset == 'scpp', 'unknown dataset')
        base = RAW
    common.need((base / 'feature_io.py').is_file(), 'feature_io missing')
    for path in (base, RAW):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    spec = importlib.util.spec_from_file_location('_new_eval_feature_io_' + dataset,
                                                  str(base / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_prediction(ctx, folder_arg, sha_arg):
    common.need(folder_arg is not None and sha_arg is not None, 'sealed predictions required')
    folder = Path(folder_arg).resolve()
    seal = common.verify_seal(folder, sha_arg)
    common.need(seal.get('stage') == 'predict', 'prediction stage')
    common.need(seal.get('key') == ctx['key'], 'prediction key')
    common.need(seal.get('scope') == ctx['scope'], 'prediction scope')
    common.need(seal.get('manifest_sha256') == ctx['manifest_sha256'],
                'prediction manifest SHA')
    common.need(seal.get('inputs', {}).get('checkpoint_sha256')
                == ctx['entry']['checkpoint_sha256'], 'prediction checkpoint')
    common.need(seal.get('inputs', {}).get('query_gt_loaded') is False,
                'prediction seal claims GT was read')
    seed = int(seal.get('seed'))
    common.need(seed in SEEDS, 'prediction RNG')
    relative = 'branches.json'
    common.need(relative in seal['files'], 'branch table not sealed')
    common.need(common.sha(folder / relative) == seal['files'][relative],
                'branch table changed after seal')
    table = common.read_json(folder / relative)
    names = list(table.get('branches', []))
    common.need(tuple(names) == EXPECTED_BRANCHES, 'branch inventory')
    common.need(table.get('query_gt_loaded') is False, 'branch table claims GT was read')
    order = [row['scene'] for row in table.get('scenes', [])]
    common.need(order == ctx['scenes'], 'prediction scene list')
    common.need(table.get('fit_reused_across_inference_seeds') is True, 'fit reuse flag')
    return dict(folder=folder, seal=seal, sha256=sha_arg, names=names,
                table=table, order=order, seed=seed)


def _load_prediction(info, scene):
    relative = 'predictions/' + scene + '.npz'
    common.need(relative in info['seal']['files'], 'sealed prediction missing: ' + scene)
    raw = (info['folder'] / relative).read_bytes()
    common.need(hashlib.sha256(raw).hexdigest() == info['seal']['files'][relative],
                'prediction changed after seal: ' + scene)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        common.need('pred' in z.files and 'point_id' in z.files, 'prediction fields')
        pred = np.asarray(z['pred'])
        ids = np.asarray(z['point_id'])
    common.need(pred.dtype == np.int16 and pred.shape[0] == len(info['names']),
                'prediction dtype/shape')
    common.need(ids.dtype == np.int64
                and np.array_equal(ids, np.arange(len(ids), dtype=np.int64)),
                'prediction point axis')
    return pred, ids


def confusion(labels, pred, classes):
    labels, pred = np.asarray(labels), np.asarray(pred)
    common.need(labels.shape == pred.shape, 'GT/prediction shape')
    common.need(np.all((labels >= -1) & (labels < classes))
                and np.all((pred >= 0) & (pred < classes)), 'label range')
    valid = labels >= 0
    flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
    return np.bincount(flat, minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def summarize(matrix, num_base):
    cm = np.asarray(matrix, dtype=np.int64)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0, dtype=np.float64) + cm.sum(axis=1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base = float(iou[:num_base].mean() * 100) if num_base else 0.0
    novel = float(iou[num_base:].mean() * 100) if len(iou) > num_base else 0.0
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    total = float(cm.sum(dtype=np.float64))
    return dict(base_iou=base, novel_iou=novel, hm=hm,
                accuracy=float(tp.sum() / total * 100) if total else 0.0,
                miou=float(iou.mean() * 100), class_iou=(iou * 100).tolist())


def _deltas(results, reference):
    base = results[reference]
    return {name: {'delta_hm': row['hm'] - base['hm'],
                   'delta_base': row['base_iou'] - base['base_iou'],
                   'delta_novel': row['novel_iou'] - base['novel_iou'],
                   'delta_miou': row['miou'] - base['miou'],
                   'delta_accuracy': row['accuracy'] - base['accuracy']}
            for name, row in results.items()}


def _new_vs_legacy(results):
    return {new: {old: {'delta_hm': results[new]['hm'] - results[old]['hm'],
                        'delta_base': results[new]['base_iou'] - results[old]['base_iou'],
                        'delta_novel': results[new]['novel_iou'] - results[old]['novel_iou']}
                  for old in LEGACY_NAMES}
            for new in NEW_NAMES}


def _average(per_seed_results, names):
    average = {}
    for name in names:
        row = {}
        for key in METRIC_KEYS:
            row[key] = float(np.mean(np.asarray(
                [per_seed_results[seed][name][key] for seed in SEEDS], dtype=np.float64)))
        row['class_iou'] = [float(np.mean(np.asarray(
            [per_seed_results[seed][name]['class_iou'][index] for seed in SEEDS],
            dtype=np.float64))) for index in range(len(per_seed_results[SEEDS[0]][name]['class_iou']))]
        average[name] = row
    return average


def _recheck(confusion_path, metrics_path, names, scenes, rng_seeds, num_base):
    with np.load(str(confusion_path), allow_pickle=False) as z:
        pooled = np.asarray(z['pooled'])
        per_scene = np.asarray(z['per_scene'])
        common.need([str(v) for v in z['branches'].tolist()] == names, 'confusion branches')
        common.need([str(v) for v in z['scenes'].tolist()] == scenes, 'confusion scenes')
        common.need([int(v) for v in z['rng'].tolist()] == list(rng_seeds), 'confusion RNG')
    classes = len(pooled[0, 0])
    common.need(pooled.shape == (len(rng_seeds), len(names), classes, classes),
                'pooled confusion shape')
    common.need(per_scene.shape == (len(rng_seeds), len(scenes), len(names), classes, classes),
                'per-scene confusion shape')
    common.need(np.array_equal(per_scene.sum(axis=1), pooled), 'pooled confusion is not the sum')

    stored = common.read_json(metrics_path)
    per_seed = {}
    for index, seed in enumerate(rng_seeds):
        results = {name: summarize(pooled[index, slot], num_base)
                   for slot, name in enumerate(names)}
        per_seed[str(seed)] = dict(results=results,
                                   deltas_vs_source=_deltas(results, 'source'),
                                   new_vs_legacy=_new_vs_legacy(results))
    common.need(per_seed == stored['per_seed'], 'per-seed metrics do not recompute')
    average = _average({int(seed): per_seed[str(seed)]['results'] for seed in rng_seeds}, names)
    common.need(average == stored['average']['results'], 'average metrics do not recompute')
    common.need(_deltas(average, 'source') == stored['average']['deltas_vs_source'],
                'average source deltas do not recompute')
    common.need(_new_vs_legacy(average) == stored['average']['new_vs_legacy'],
                'average paired deltas do not recompute')
    return pooled.shape, per_scene.shape


def run(ctx, device):
    entry, out = ctx['entry'], ctx['out']
    classes, num_base = int(entry['num_classes']), int(entry['num_base'])
    infos = sorted([_verify_prediction(ctx, ctx['pred_dir_a'], ctx['pred_seal_a']),
                    _verify_prediction(ctx, ctx['pred_dir_b'], ctx['pred_seal_b'])],
                   key=lambda row: row['seed'])
    common.need(len(infos) == 2 and {row['seed'] for row in infos} == set(SEEDS),
                'two distinct declared RNGs required')
    first, second = infos
    common.need(first['names'] == second['names'] and first['order'] == second['order'],
                'prediction branch/scene lists differ')
    common.need(first['seal'].get('inputs', {}).get('fit_seal_sha256')
                == second['seal'].get('inputs', {}).get('fit_seal_sha256'),
                'prediction RNGs used different fits')
    common.need(first['seal'].get('inputs', {}).get('support_seal_sha256')
                == second['seal'].get('inputs', {}).get('support_seal_sha256'),
                'prediction RNGs used different supports')

    # Pass 1: every sealed prediction member is re-read and schema-checked before GT.
    for info in infos:
        for row in info['table']['scenes']:
            scene = row['scene']
            pred, ids = _load_prediction(info, scene)
            common.need(row['points'] == len(ids)
                        and row['branch_predictions'] == pred.shape[0],
                        'branch table point count')
    common.progress(ctx, 0, len(ctx['scenes']), 'prediction seals verified; start GT pass')

    fio = _feature_io(entry['dataset'])
    label_name = 'segment200.npy' if entry['dataset'] == 'sc200' else 'segment.npy'
    matrices = np.zeros((len(infos), len(infos[0]['names']), classes, classes),
                        dtype=np.int64)
    per_scene = np.zeros((len(infos), len(ctx['scenes']), len(infos[0]['names']),
                          classes, classes), dtype=np.int64)
    identities, source_zero = {}, {}
    for rng_index, info in enumerate(infos):
        checks = {}
        for scene_index, scene in enumerate(ctx['scenes']):
            pred, ids = _load_prediction(info, scene)
            gt_path = Path(entry['data_root']) / 'val' / scene / label_name
            gt_bytes = gt_path.read_bytes()
            labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_bytes), allow_pickle=False),
                                         range(classes), fio.RAW_CLASS_IDS)
            labels = np.asarray(labels)
            common.need(len(labels) == len(ids), 'GT/prediction point count differs')
            identities[scene] = dict(path=str(gt_path.resolve()),
                                     sha256=hashlib.sha256(gt_bytes).hexdigest(),
                                     raw_points=int(len(labels)),
                                     evaluated_points=int(np.count_nonzero(labels >= 0)))
            source_index = info['names'].index('source')
            zero_index = info['names'].index('zero_increment')
            checks[scene] = bool(np.array_equal(pred[source_index], pred[zero_index]))
            common.need(checks[scene], 'source/zero_increment mismatch: %s %d'
                        % (scene, info['seed']))
            for slot, name in enumerate(info['names']):
                per_scene[rng_index, scene_index, slot] = confusion(labels, pred[slot], classes)
            common.progress(ctx, rng_index * len(ctx['scenes']) + scene_index + 1,
                            2 * len(ctx['scenes']), 'evaluate RNG %d scene %s'
                            % (info['seed'], scene))
        source_zero[str(info['seed'])] = checks
        matrices[rng_index] = per_scene[rng_index].sum(axis=0)

    names = first['names']
    rng_seeds = [row['seed'] for row in infos]
    per_seed_results = {seed: {name: summarize(matrices[index, slot], num_base)
                               for slot, name in enumerate(names)}
                        for index, seed in enumerate(rng_seeds)}
    per_seed_block = {str(seed): dict(results=per_seed_results[seed],
                                      deltas_vs_source=_deltas(per_seed_results[seed], 'source'),
                                      new_vs_legacy=_new_vs_legacy(per_seed_results[seed]))
                      for seed in rng_seeds}
    average = _average(per_seed_results, names)
    metrics = dict(
        branches=names, legacy_branches=list(LEGACY_NAMES), new_branches=list(NEW_NAMES),
        rng_seeds=rng_seeds, num_classes=classes, num_base=num_base,
        per_seed=per_seed_block,
        average=dict(results=average, deltas_vs_source=_deltas(average, 'source'),
                     new_vs_legacy=_new_vs_legacy(average),
                     definition='equal-weight mean of the two per-seed metric values; '
                                'each HM is formed from its own Base/Novel pair before averaging'),
        source_zero_exact=dict(by_seed=source_zero,
                               all=all(all(v for v in row.values()) for row in source_zero.values())),
        gt_identity=identities,
        prediction_seals={str(row['seed']): dict(path=str(row['folder']),
                                                 seal_sha256=row['sha256'])
                          for row in infos},
        policy=dict(pooled_confusion_per_rng=True, union_zero_iou=0,
                    num_base=num_base, per_scene_hm_averaging=False,
                    source_zero_checked_exactly=True,
                    query_gt_read_after_both_seals=True),
        query_gt_loaded=True)

    common.write_npz(out / 'confusion.npz', pooled=matrices, per_scene=per_scene,
                     branches=np.asarray(names), scenes=np.asarray(ctx['scenes']),
                     rng=np.asarray(rng_seeds, dtype=np.int64))
    common.write_json(out / 'metrics.json', metrics)
    _recheck(out / 'confusion.npz', out / 'metrics.json', names, ctx['scenes'],
             rng_seeds, num_base)
    elapsed = time.time() - ctx['started']
    common.write_json(out / 'cost.json', dict(
        elapsed_seconds=elapsed, device=device, branches=len(names),
        scenes=len(ctx['scenes']), rng_seeds=rng_seeds,
        pooled_confusion='sum of per-scene confusion; no per-scene metric averaging'))
    common.seal(ctx, ['metrics.json', 'confusion.npz', 'cost.json'], dict(
        pred_seal_sha256=[row['sha256'] for row in infos],
        pred_seeds=rng_seeds,
        fit_seal_sha256=first['seal'].get('inputs', {}).get('fit_seal_sha256'),
        support_seal_sha256=first['seal'].get('inputs', {}).get('support_seal_sha256'),
        checkpoint_sha256=entry['checkpoint_sha256'],
        gt_identity={scene: row['sha256'] for scene, row in identities.items()},
        query_gt_loaded=True))
    print('evaluate complete branches=%d scenes=%d rng=%s seconds=%.1f'
          % (len(names), len(ctx['scenes']), rng_seeds, elapsed), flush=True)


def main():
    parser = common.parser('evaluate')
    parser.add_argument('--pred-dir-a', required=True)
    parser.add_argument('--pred-seal-a', required=True)
    parser.add_argument('--pred-dir-b', required=True)
    parser.add_argument('--pred-seal-b', required=True)
    args = parser.parse_args()
    ctx = common.build(args)
    ctx.update(pred_dir_a=args.pred_dir_a, pred_seal_a=args.pred_seal_a,
               pred_dir_b=args.pred_dir_b, pred_seal_b=args.pred_seal_b)
    try:
        run(ctx, 'cpu')
    except BaseException as error:
        common.failure(ctx, error)
        raise


if __name__ == '__main__':
    main()
