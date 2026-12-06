#!/usr/bin/env python3
"""One local saved-result audit for regis2 and a sealed regis1 summary comparison."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_regis2_validation'
REPORT = RECORD / '完整312跨注册双推理种子执行报告.md'
CROSS_REPORT = ROOT / '两支持注册完整验证汇总_20261108.md'
STAGES = {
    'support': ('support_full_attempt1_fetch1', 'support_seal.json',
                '923faa4176cae35d4dd54b3696897873333b0445af26b095f097a367f6151ac5', 6),
    'selection': ('select_attempt1_fetch1', 'selection_seal.json',
                  '413ba19fef2f5b05ec512a83b62bd14ede482dc6607ded8f4613131f07d1dd4f', 6),
    '20261106': ('full_seed20261106_attempt1_fetch1', 'prediction_seal.json',
                 'f86909b8d3dc80e044de003f9805a3393c2a56bb7fcf1c912b07b2f01485e74c', 939),
    '20261107': ('full_seed20261107_attempt1_fetch1', 'prediction_seal.json',
                 'f71d41209917c8280cad6e66ed1ff4c6d17e7c0e9c3e3815acfdb19b3df2de57', 939),
    'evaluation': ('evaluate_attempt1_fetch1', 'evaluation_seal.json',
                   'a7797080f4b2d063141d0d1c9bf5e3b8a4545d4908adfbd406d2546a297c46ed', 5),
}
REGIS1 = ROOT / '实验记录' / '20261108_score_full' / 'evaluate_attempt1_fetch1' / 'artifacts'
REGIS1_SEAL_SHA = '9d179d3f442cb7c7764339ed6e85b0a640923185e08f963b8f183dccc101cc18'
SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
CLASS_ZH = (
    '冰箱', '书桌', '窗帘', '书架', '床', '桌子', '窗户', '柜子', '门', '椅子', '地板', '墙',
    '垃圾桶', '天花板', '门框', '物体', '搁架', '水槽', '画', '背包', '沙发', '箱子', '枕头',
    '暖气片', '镜子', '白板', '灯', '马桶', '书', '显示器', '毛巾', '电视', '衣物', '茶几',
    '办公椅', '床头柜', '包', '梳妆柜', '卫生纸', '回收桶', '厨房橱柜', '浴缸', '电话', '植物',
    '凳子', '键盘', '鞋', '夹克', '浴帘', '扶手椅', '微波炉', '电脑主机', '浴室盥洗柜',
    '厨房台面', '淋浴间墙面', '纸巾分配器', '文件柜')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(path.is_file() and not path.is_symlink() and sha(path) == digest,
         'SHA mismatch or missing: ' + str(path))


def audit_stages():
    result = {}
    support_files = {'control_memory.npz', 'source_support.npz', 'manifest.json',
                     'input_identity.json', 'runtime.json', 'cost.json'}
    select_files = {'selection.json', 'support_oof.npz', 'models.npz',
                    'input_identity.json', 'runtime.json', 'cost.json'}
    eval_files = {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}
    for key, (folder, seal_name, expected_sha, expected_count) in STAGES.items():
        directory = RECORD / folder / 'artifacts'
        bind(directory / seal_name, expected_sha)
        seal = load(directory / seal_name)
        need(seal['schema_version'] == 1 and seal['status'] == 'sealed', key + ' seal status')
        files = seal['files']
        need(len(files) == expected_count, key + ' sealed count')
        if key == 'support':
            need(set(files) == support_files and seal['stage'] == 'full' and seal['same_pass'] is True,
                 'support inventory')
        elif key == 'selection':
            need(set(files) == select_files and seal['stage'] == 'select'
                 and seal['inputs']['support_seal'] == STAGES['support'][2], 'selection inventory')
        elif key == 'evaluation':
            need(set(files) == eval_files and seal['stage'] == 'regis2_full_inference_rng2',
                 'evaluation inventory')
        else:
            rows = seal['scene_predictions']
            scenes = tuple(row['scene'] for row in rows)
            expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
            expected_files |= {prefix + s + suffix for s in scenes for prefix, suffix in (
                ('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json'))}
            need(len(scenes) == 312 and len(set(scenes)) == 312 and list(scenes) == sorted(scenes)
                 and set(files) == expected_files and seal['stage'] == 'full' and seal['seed'] == int(key)
                 and seal['no_full_probability_saved'] is True and tuple(seal['branches']) == BRANCHES
                 and seal['inputs']['support_seal'] == STAGES['support'][2]
                 and seal['inputs']['selection_seal'] == STAGES['selection'][2], key + ' prediction inventory')
        for name, digest in files.items():
            need(Path(name).name == name and isinstance(digest, str) and len(digest) == 64,
                 key + ' unsafe member')
            bind(directory / name, digest)
        summary = load(directory / 'summary.json')
        need(summary['status'] == 'completed' and summary['completed'] is True, key + ' completed')
        result[key] = dict(path=directory, seal=seal, summary=summary, count=expected_count)
    need(sum(row['count'] for row in result.values()) == 1895, 'total sealed count')
    inputs = result['evaluation']['seal']['inputs']
    need(inputs['support_seal_sha256'] == STAGES['support'][2]
         and inputs['selection_seal_sha256'] == STAGES['selection'][2]
         and inputs['prediction_seal_sha256'] == {str(s): STAGES[str(s)][2] for s in SEEDS},
         'cross-stage seal bindings')
    for key in ('support', 'selection'):
        bind(result[key]['path'] / 'summary.json', inputs[key + '_summary_sha256'])
    for seed in SEEDS:
        key = str(seed)
        bind(result[key]['path'] / 'summary.json', inputs['prediction_summary_sha256'][key])
        need(result[key]['seal']['inputs'] == inputs['prediction_inputs'], key + ' prediction input binding')
    need(result['evaluation']['summary']['evaluation_seal_sha256'] == STAGES['evaluation'][2],
         'evaluation summary backlink')
    return result


def support_stats(stages):
    root = stages['support']['path']
    manifest = load(root / 'manifest.json')
    with np.load(root / 'control_memory.npz', allow_pickle=False) as m, \
         np.load(root / 'source_support.npz', allow_pickle=False) as s:
        need(set(m.files) == {'coord', 'feat', 'label', 'scene', 'point_id', 'patch'}
             and set(s.files) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'support fields')
        n = len(m['label'])
        need(n == 7177 and m['label'].dtype == np.int32 and s['row_index'].dtype == np.int64
             and np.array_equal(s['row_index'], np.arange(n))
             and np.array_equal(np.unique(m['label']), np.arange(57)), 'support labels and rows')
        for key in ('scene', 'point_id', 'coord', 'feat'):
            a, b = m[key], s[key]
            need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
                 'same-pass saved row identity ' + key)
        labels, scenes = m['label'].copy(), m['scene'].copy()
        need(s['prob'].dtype == np.float32 and s['prob'].shape == (n, 57), 'support probability shape')
    rooms = np.asarray([str(s)[:9] for s in scenes])
    per_class = [int(np.count_nonzero(labels == c)) for c in range(57)]
    per_room = [len(np.unique(rooms[labels == c])) for c in range(57)]
    need(len(np.unique(scenes)) == 236 and len(np.unique(rooms)) == 189
         and min(per_room) == 2 and max(per_room) == 5
         and [manifest['per_class_counts'][str(i)] for i in range(57)] == per_class
         and [manifest['physical_room_counts_by_class'][str(i)] for i in range(57)] == per_room,
         'support class/room counts')
    need(manifest['control_nodes'] == n and manifest['occurrence_count'] == 7296
         and manifest['duplicate_occurrences_removed'] == 119
         and manifest['occurrence_count']-manifest['duplicate_occurrences_removed'] == n
         and manifest['support_validation_physical_room_overlap'] == []
         and manifest['train_validation_physical_room_overlap'] == []
         and manifest['same_pass'] is True and manifest['source_model_saw_support'] is True,
         'support manifest scope')
    need(sum(per_class[:12]) == 1530 and sum(per_class[12:]) == 5647, 'base/novel support points')
    return dict(n=n, scans=236, rooms=189, base=sum(per_class[:12]), novel=sum(per_class[12:]),
                room_min=min(per_room), room_max=max(per_room), manifest=manifest)


def metrics(cm):
    target, intersection = cm.sum(axis=1), np.diag(cm)
    union = target + cm.sum(axis=0) - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    points = int(target.sum())
    return dict(base_iou=100*base, novel_iou=100*novel,
                hm=100*(2*base*novel/(base+novel) if base+novel else 0),
                mean_iou=100*float(iou.mean()),
                accuracy=100*int(intersection.sum())/points if points else None,
                target=target, intersection=intersection, union=union, iou=100*iou)


def compare_metrics(actual, saved, label):
    error = 0.
    for key in METRICS:
        if actual[key] is None:
            need(saved[key] is None, label + ' empty accuracy')
        else:
            delta = abs(actual[key] - saved[key])
            need(np.isfinite(delta) and delta <= 1e-9, label + ' ' + key)
            error = max(error, delta)
    return error


def audit_cm(stages):
    directory = stages['evaluation']['path']
    ev = load(directory / 'evaluation.json')
    results_summary = load(directory / 'results_summary.json')
    summary = stages['evaluation']['summary']
    with np.load(directory / 'confusion.npz', allow_pickle=False) as z:
        need(set(z.files) == {'scene_confusion', 'confusion', 'seeds', 'scenes', 'branches'}, 'CM fields')
        cm, total = z['scene_confusion'], z['confusion']
        scenes = tuple(str(x) for x in z['scenes'])
        need(cm.dtype == total.dtype == np.int64 and cm.shape == (2, 312, 5, 57, 57)
             and total.shape == (2, 5, 57, 57) and np.all(cm >= 0)
             and np.array_equal(cm.sum(axis=1), total) and tuple(z['seeds']) == SEEDS
             and tuple(z['branches']) == BRANCHES and scenes == tuple(ev['scenes']), 'CM axes or sum')
        cm, total = cm.copy(), total.copy()
    need(ev['branches'] == list(BRANCHES) and ev['inference_rng_seeds'] == list(SEEDS)
         and ev['zero_union_policy'] == 'zero_iou_in_all_class_macro'
         and len(ev['class_names']) == len(ev['raw_class_ids']) == len(CLASS_ZH) == 57
         and ev['training_model_count'] == 1 and ev['support_registration'] == 2
         and ev['historical_validation_exposure'] is True and ev['blind_test'] is False
         and ev['full_probability_saved'] is False and ev['full_probability_independently_verifiable'] is False,
         'evaluation scope')
    need(np.array_equal(total[0, 0].sum(axis=1), total[1, 0].sum(axis=1)), 'seed target counts')
    output, max_error = {}, 0.
    comparison_refs = [('linear', 'vs_source', 'source'), ('random_linear', 'vs_source', 'source'),
                       ('random_relu', 'vs_source', 'source'), ('random_relu', 'vs_zero_update', 'zero_update'),
                       ('random_relu', 'vs_linear', 'linear'), ('random_relu', 'vs_random_linear', 'random_linear')]
    for si, seed in enumerate(SEEDS):
        key = str(seed)
        run = ev['runs'][key]
        need(tuple(row['scene'] for row in stages[key]['seal']['scene_predictions']) == scenes,
             'prediction/evaluation scene axes')
        need(all(np.array_equal(x.sum(axis=1), total[si, 0].sum(axis=1)) for x in total[si]),
             'branch target count')
        aggregate = {b: metrics(total[si, i]) for i, b in enumerate(BRANCHES)}
        rooms = {s: {b: metrics(cm[si, j, i]) for i, b in enumerate(BRANCHES)} for j, s in enumerate(scenes)}
        loo = {s: {b: metrics(total[si, i]-cm[si, j, i]) for i, b in enumerate(BRANCHES)}
               for j, s in enumerate(scenes)}
        for scene in (None,) + scenes:
            calculated = aggregate if scene is None else rooms[scene]
            saved = run['aggregate'] if scene is None else run['per_scene'][scene]['branches']
            for b in BRANCHES:
                actual, reference = calculated[b], saved[b]['metrics']
                label = key + ' ' + str(scene) + ' ' + b
                max_error = max(max_error, compare_metrics(actual, reference, label))
                for field in ('target', 'union', 'intersection'):
                    need(np.array_equal(actual[field], reference[field]), label + ' ' + field)
                need(np.allclose(actual['iou'], reference['iou'], rtol=0, atol=1e-9), label + ' IoU')
        for scene in scenes:
            for b in BRANCHES:
                actual, saved = loo[scene][b], run['leave_one_scene'][scene][b]
                max_error = max(max_error, compare_metrics(actual, saved['metrics'], 'LOO ' + key + scene + b))
                for field in METRICS:
                    delta = None if actual[field] is None else actual[field]-loo[scene]['source'][field]
                    prior = saved['delta_pp_vs_source'][field]
                    need((delta is None and prior is None) or
                         (delta is not None and prior is not None and abs(delta-prior) <= 1e-9), 'LOO delta')
        for b in BRANCHES:
            max_error = max(max_error, compare_metrics(aggregate[b], results_summary['aggregate'][key][b]['metrics'],
                                                       'results summary ' + key + b))
        gates = run['gates']
        for b in VARIANTS:
            dh = aggregate[b]['hm']-aggregate['source']['hm']
            db = aggregate[b]['base_iou']-aggregate['source']['base_iou']
            g = gates[b]
            need(abs(g['hm_delta_pp']-dh) <= 1e-9 and abs(g['base_delta_pp']-db) <= 1e-9
                 and g['hm_pass'] == (dh >= .5) and g['base_pass'] == (db >= -.3)
                 and g['overall_pass'] == (dh >= .5 and db >= -.3), 'source gate ' + key + b)
        strong = max(('linear', 'random_linear'), key=lambda b: aggregate[b]['hm'])
        diff = aggregate['random_relu']['hm']-aggregate[strong]['hm']
        g = gates['random_relu_extra']
        need(g['strongest_linear_branch'] == strong and abs(g['strongest_linear_hm']-aggregate[strong]['hm']) <= 1e-9
             and abs(g['hm_delta_pp']-diff) <= 1e-9 and g['extra_pass'] == (diff >= .3)
             and g['overall_and_extra_pass'] == (gates['random_relu']['overall_pass'] and diff >= .3)
             and results_summary['gates'][key] == gates and summary['gates'][key] == gates,
             'extra gate ' + key)
        transitions = {}
        for branch, comparison, reference in comparison_refs:
            saved = run['aggregate'][branch]['comparisons'][comparison]['transition']
            for field, value in saved.items():
                need(sum(run['per_scene'][scene]['branches'][branch]['comparisons'][comparison]['transition'][field]
                         for scene in scenes) == value, 'transition sums')
            net = int(np.trace(total[si, BRANCHES.index(branch)]) - np.trace(total[si, BRANCHES.index(reference)]))
            need(saved['corrected'] - saved['damaged'] == saved['net_corrected'] == net, 'transition net')
            transitions[(branch, reference)] = saved
        cover = run['target_present']
        need((cover['total_points'], cover['evaluated_points'], cover['ignored_points'],
              cover['base_present_count'], cover['novel_present_count']) ==
             (49540568, 39214245, 10326323, 12, 45), 'target coverage')
        output[seed] = dict(aggregate=aggregate, rooms=rooms, loo=loo, gates=gates, transitions=transitions)
    means = {b: {field: sum(output[s]['aggregate'][b][field] for s in SEEDS)/2 for field in METRICS}
             for b in BRANCHES}
    for b in BRANCHES:
        max_error = max(max_error, compare_metrics(means[b], ev['mean_across_inference_rng_seeds'][b], 'RNG mean'))
    return ev, scenes, output, means, max_error, comparison_refs


def audit_predictions(stages, scenes, selection):
    counts = {'scans': 0, 'source_zero_exact': 0, 'sample_argmax': 0, 'digest_field': 0, 'invalid': 0}
    for seed in SEEDS:
        record = stages[str(seed)]
        root, seal = record['path'], record['seal']
        for row, scene in zip(seal['scene_predictions'], scenes):
            n = row['points']
            paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                         checks='checks_' + scene + '.json')
            need(row['paths'] == paths and all(seal['files'][p] == row['sha256'][kind]
                 for kind, p in paths.items()), 'scene seal binding')
            with np.load(root / paths['prediction'], allow_pickle=False) as z:
                need(set(z.files) == {'scene', 'point_id', 'pred', 'branches'} and str(z['scene']) == scene
                     and tuple(z['branches']) == BRANCHES and z['point_id'].dtype == np.int64
                     and z['point_id'].shape == (n,) and np.array_equal(z['point_id'], np.arange(n, dtype=np.int64))
                     and z['pred'].dtype == np.uint8 and z['pred'].shape == (5, n)
                     and np.all(z['pred'] < 57) and np.array_equal(z['pred'][0], z['pred'][1]), 'source/zero pred')
                first = z['pred'][:, :16].copy()
            with np.load(root / paths['sample'], allow_pickle=False) as z:
                need(set(z.files) == {'scene', 'point_id', 'prob', 'branches'} and str(z['scene']) == scene
                     and tuple(z['branches']) == BRANCHES and z['point_id'].dtype == np.int64
                     and np.array_equal(z['point_id'], np.arange(min(16, n), dtype=np.int64))
                     and z['prob'].dtype == np.float32 and z['prob'].shape == (5, min(16, n), 57)
                     and np.isfinite(z['prob']).all() and np.all((z['prob'] >= 0) & (z['prob'] <= 1))
                     and np.allclose(z['prob'].sum(axis=2, dtype=np.float64), 1., rtol=0, atol=1e-5)
                     and np.array_equal(z['prob'].argmax(axis=2), first)
                     and z['prob'][0].tobytes() == z['prob'][1].tobytes(), 'sample argmax or zero')
            checks = load(root / paths['checks'])
            digests, fmt, adapter = checks['probability_sha256'], checks['probability_hash_format'], checks['adapter_checks']
            need(set(digests) == set(BRANCHES) and all(isinstance(v, str) and len(v) == 64
                 and all(c in '0123456789abcdef' for c in v) for v in digests.values())
                 and digests['source'] == digests['zero_update']
                 and fmt['algorithm'] == 'sha256' and fmt['dtype'] == 'float32'
                 and fmt['byte_order'] == 'little' and fmt['order'] == 'C'
                 and fmt['shape'] == [n, 57] and tuple(fmt['branches']) == BRANCHES
                 and checks['full_probability_saved'] is False and checks['query_labels_read'] is False
                 and adapter['source_zero_exact'] is True and adapter['source_zero_argmax_equal'] is True
                 and adapter['selection'] == selection and adapter['invalid_feature_count'] == row['invalid_feature_count'],
                 'checks probability digest metadata')
            counts['scans'] += 1
            counts['source_zero_exact'] += 1
            counts['sample_argmax'] += 1
            counts['digest_field'] += 1
            counts['invalid'] += adapter['invalid_feature_count']
    return counts


def regis1_saved():
    bind(REGIS1 / 'evaluation_seal.json', REGIS1_SEAL_SHA)
    seal = load(REGIS1 / 'evaluation_seal.json')
    bind(REGIS1 / 'evaluation.json', seal['files']['evaluation.json'])
    ev = load(REGIS1 / 'evaluation.json')
    need(ev['training_model_count'] == ev['support_registration_count'] == 1
         and ev['inference_rng_seeds'] == list(SEEDS) and ev['historical_validation_exposure'] is True,
         'regis1 evaluation scope')
    return {seed: {b: {k: ev['runs'][str(seed)]['aggregate'][b]['metrics'][k] for k in METRICS}
                   for b in BRANCHES} for seed in SEEDS}


def generate():
    need(not REPORT.exists() and not CROSS_REPORT.exists(), 'report already exists; refusing overwrite')
    stages = audit_stages()
    support = support_stats(stages)
    selection_doc = load(stages['selection']['path'] / 'selection.json')
    selection = {v: {k: selection_doc['variants'][v][k] for k in ('alpha', 'lambda_rel', 'temperature')}
                 for v in VARIANTS}
    need(selection_doc['source_model_saw_support'] is True and selection_doc['selection_is_unbiased_evaluation'] is False
         and selection_doc['query_labels_read'] is False and all(v['lambda_rel'] == .01 for v in selection.values()),
         'selection provenance')
    select_cost = load(stages['selection']['path'] / 'cost.json')
    need(select_cost['oof_ridge_solve_count'] == 1701 and select_cost['final_model_count'] == 4
         and select_cost['closed_form_solve_count'] == select_cost['fit_count'] == 1705
         and select_cost['temperature_fit_count'] == 9 and len(select_cost['solve_events']) == 1701
         and len(select_cost['temperature_events']) == 9, 'saved selection costs')
    ev, scenes, result, means, max_error, comparisons = audit_cm(stages)
    need(ev['support_seal_sha256'] == STAGES['support'][2] and ev['selection_seal_sha256'] == STAGES['selection'][2],
         'evaluation support identity')
    pred_audit = audit_predictions(stages, scenes, selection)
    prior = regis1_saved()
    prior_means = {b: {k: sum(prior[s][b][k] for s in SEEDS)/2 for k in METRICS} for b in BRANCHES}
    need(all(prior[s][b]['hm']-prior[s]['source']['hm'] >= .5 and
             prior[s][b]['base_iou']-prior[s]['source']['base_iou'] >= -.3
             for s in SEEDS for b in ('linear', 'random_linear')), 'regis1 linear source gate')
    need(all(result[s]['gates'][b]['overall_pass'] for s in SEEDS for b in ('linear', 'random_linear'))
         and all(not result[s]['gates']['random_relu']['overall_pass'] and
                 not result[s]['gates']['random_relu_extra']['extra_pass'] for s in SEEDS), 'regis2 gate outcome')
    physical = {s[:9] for s in scenes}
    locked = {'scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533'}
    need(len(scenes) == 312 and len(physical) == 142 and not physical.intersection(locked), 'validation scene scope')
    labels = {'regis1': prior, 'regis2': {s: result[s]['aggregate'] for s in SEEDS}}
    registration_means = {'regis1': prior_means, 'regis2': means}
    reg_equal = {b: {k: (prior_means[b][k]+means[b][k])/2 for k in METRICS} for b in BRANCHES}
    lines = []
    add = lines.append
    add('# 完整312跨注册双推理种子执行报告')
    add('')
    add('## 一、研究结论')
    add('')
    add('在第二支持注册及其对应的冻结双教师学生上，linear 与 random_linear 的两个推理 RNG 均达到'
        '预定的相对 source HM ≥ +0.5 pp、Base ≥ −0.3 pp；原主 random_relu 两次均未达到 HM +0.5 pp，'
        '且低于最强线性控制，附加 +0.3 pp 贡献门也未通过。线性管线有效与原主 ReLU 失败必须分开报告，'
        '不能据查询结果更换原主臂或包装成所有目标成功。')
    add('与已有 regis1 一起，两个注册的两条线性支路在各自两个推理 RNG 下的四组配对均通过源门；'
        '这对应两份支持注册及其各自已训练的学生，每份只有两个推理 RNG，不是四个独立训练种子。'
        '没有验证五注册正式结果、新盲测或跨数据集泛化。')
    add('本次仅本地读取已封存结果并复算，不访问服务器、GPU、模型前向、查询 GT 或拟合；'
        '原支持和查询执行阶段做过源前向，原评价在两组完整预测封存后读取过查询标签。')
    add('')
    add('## 二、固定支持与选择')
    add('')
    add(f"regis2 授权支持共有 {support['n']:,} 唯一点、{support['scans']} 个训练扫描、"
        f"{support['rooms']} 个物理房间，Base {support['base']:,} 点、Novel {support['novel']:,} 点；"
        f"57 类各覆盖 {support['room_min']}–{support['room_max']} 个物理房间。"
        '原采样出现 7,296 次，去除重复 119 次。封存的支持特征和源概率来自同扫描的同次前向；'
        '源学生已见训练支持，支持 OOF 只隔离新增模块。')
    add('W 使用预先封存的独立投影，B、T、α 均按同一既定支持规则在 regis2 支持上新选，不是从 regis1 复制判别模型或参数。'
        '下表的 NLL 和温度均引用本次封存选择结果，本次未重算 NLL、重新拟合或搜索。')
    add('')
    add('| 分支 | λ_rel | T（完整精度） | α | 选中支持 OOF NLL |')
    add('|---|---:|---:|---:|---:|')
    for b in VARIANTS:
        v = selection_doc['variants'][b]
        add(f"| {b} | {v['lambda_rel']:g} | {v['temperature']!r} | {v['alpha']:g} | {v['selected_nll']:.9f} |")
    add(f"原源支持 OOF NLL 为 {selection_doc['variants']['linear']['baseline_nll']:.9f}；"
        '支持选择 NLL 改善不等同于查询 HM 或无偏泛化。')
    add('')
    add('## 三、regis2 累计结果及门槛')
    add('')
    add('每 RNG 对完整 312 个扫描的 57×57 混淆矩阵先累计再计算：12 Base、45 Novel 类固定宏平均 IoU；'
        'union=0 记 0。每 RNG 共 49,540,568 原始点、39,214,245 有效点、10,326,323 忽略点，'
        '目标覆盖 12/12 Base 与 45/45 Novel。312 扫描属于 142 个物理房间，不是 312 个独立房间。')
    add(f'两 RNG 的累计、312×5 逐扫描、逐类、留一扫描及 RNG 均值与封存评价一致，标量最大绝对差 {max_error:.3g}。')
    add('')
    add('| 推理 RNG | 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase 对源 | ΔNovel 对源 | ΔHM 对源 | Δ准确率对源 | 源门 |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for seed in SEEDS:
        agg = result[seed]['aggregate']; source = agg['source']
        for b in BRANCHES:
            m = agg[b]; gate = '—' if b not in VARIANTS else ('通过' if result[seed]['gates'][b]['overall_pass'] else '未通过')
            add(f"| {seed} | {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
                f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['base_iou']-source['base_iou']:+.6f} | "
                f"{m['novel_iou']-source['novel_iou']:+.6f} | {m['hm']-source['hm']:+.6f} | "
                f"{m['accuracy']-source['accuracy']:+.6f} | {gate} |")
    add('')
    for seed in SEEDS:
        g = result[seed]['gates']['random_relu_extra']
        add(f"- RNG {seed}：最强线性控制为 {g['strongest_linear_branch']}，"
            f"主 ReLU 相对该控制 HM {g['hm_delta_pp']:+.6f} pp；附加贡献门{'通过' if g['extra_pass'] else '未通过'}。")
    add('')
    add('| regis2 的两 RNG 算术均值 | Base | Novel | HM | mIoU | 准确率 | ΔHM 对源 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for b in BRANCHES:
        m = means[b]
        add(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
            f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['hm']-means['source']['hm']:+.6f} |")
    add('均值只描述同一注册下两次推理随机性，不替代逐 RNG 判门，也不是将两个混淆矩阵拼接后的指标。')
    add('')
    add('## 四、跨注册比较')
    add('')
    add('regis1 数据取其既有封存 evaluation.json 的累计值，核对评价 seal 和该成员 SHA；'
        '没有重复执行 regis1 的 939 成员审计。两个注册对应不同已训练学生及各自合法支持，'
        '在相同 312 扫描上使用两组同名推理 RNG，且所有指标均相对各自同次 source 配对。')
    add('')
    add('| 注册 | 推理 RNG | 分支 | source HM | 分支 HM | ΔHM 对源 | ΔBase 对源 | Δ准确率对源 | 源门 |')
    add('|---|---|---|---:|---:|---:|---:|---:|---|')
    for reg in ('regis1', 'regis2'):
        for seed in SEEDS:
            a = labels[reg][seed]; src = a['source']
            for b in VARIANTS:
                m = a[b]; dh, db = m['hm']-src['hm'], m['base_iou']-src['base_iou']
                add(f"| {reg} | {seed} | {b} | {src['hm']:.6f} | {m['hm']:.6f} | {dh:+.6f} | "
                    f"{db:+.6f} | {m['accuracy']-src['accuracy']:+.6f} | {'通过' if dh >= .5 and db >= -.3 else '未通过'} |")
    add('')
    add('| 汇总层级 | 分支 | source HM | 分支 HM | ΔHM 对源 | ΔBase 对源 | Δ准确率对源 |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for label, a in [('regis1：先平均两个 RNG', prior_means), ('regis2：先平均两个 RNG', means),
                     ('两注册等权平均', reg_equal)]:
        for b in VARIANTS:
            m, src = a[b], a['source']
            add(f"| {label} | {b} | {src['hm']:.6f} | {m['hm']:.6f} | {m['hm']-src['hm']:+.6f} | "
                f"{m['base_iou']-src['base_iou']:+.6f} | {m['accuracy']-src['accuracy']:+.6f} |")
    add('两注册等权平均先在每个注册内部对两个 RNG 求均值，再对两个注册求均值；'
        '不是四个独立训练样本的统计推断。regis1 两条线性控制准确率下降，regis2 的实际值见表，'
        '不应只展示有利的 HM。')
    add('')
    add('## 五、纠正与损伤')
    add('')
    add('纠正与损伤为原评价保存的逐点配对 transition，不是本次读取 GT 重新评价；'
        '逐扫描记录求和与累计一致，且纠正减损伤等于两个累计混淆矩阵对角线净差。'
        '各分支边际混淆矩阵无法单独恢复纠正和损伤数量。')
    add('')
    add('| RNG | 当前分支 | 对照 | 有效点改变 | 纠正 | 损伤 | 净正确变化 | 全部点改变 |')
    add('|---|---|---|---:|---:|---:|---:|---:|')
    for seed in SEEDS:
        for b, _, ref in comparisons:
            t = result[seed]['transitions'][(b, ref)]
            add(f"| {seed} | {b} | {ref} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | "
                f"{t['net_corrected']:+,} | {t['changed_all_points']:,} |")
    add('')
    add('## 六、封存、工程验证与成本')
    add('')
    add('以独立给定的预期 seal 为根，实际核验支持 6/6、选择 6/6、两 RNG 查询各 939/939、评价 5/5，'
        '共 1,895/1,895 个封存成员 SHA 一致；四个阶段 summary 的 SHA 与评价 seal 绑定。')
    add(f"两 RNG 共 {pred_audit['scans']} 个扫描已保存 source/zero 标签逐点相同、前 16 点 FP32 概率的 argmax "
        f"与各分支标签一致，source/zero 样本概率字节一致；{pred_audit['digest_field']} 份 checks 的"
        f"完整概率摘要字段格式及 source/zero 摘要一致，记录 invalid feature 合计 {pred_audit['invalid']}。")
    add('完整查询概率本来未保存；完整概率 SHA 只是运行时已记录的摘要，不能据此重构或独立逐元素复核'
        '全量概率、归一性或预测 argmax。源/zero 全量标签和前 16 点样本是本次独立读取封存数组核验；'
        'GT、模型参数真实前后状态、完整概率内容不在本次独立复核范围。')
    support_summary = stages['support']['summary']; select_summary = stages['selection']['summary']
    eval_summary = stages['evaluation']['summary']
    add(f"- 支持 same-pass 建库 summary {support_summary['elapsed_seconds']:.6f} 秒，"
        f"{support_summary['source_forward_fragment_calls']:,} 次源 fragment 前向；支持拟合 0。")
    add(f"- 支持选择 summary {select_summary['elapsed_seconds']:.6f} 秒；"
        f"{select_cost['oof_ridge_solve_count']:,} 次 OOF 岭解 + {select_cost['final_model_count']} 次全支持终解"
        f" = {select_cost['closed_form_solve_count']:,} 次闭式解，{select_cost['temperature_fit_count']} 次温度拟合。"
        '这些是原运行记录，本次没有重新执行；源参数更新为 0。')
    for seed in SEEDS:
        s = stages[str(seed)]['summary']
        add(f"- RNG {seed}：五支共源完整查询 summary {s['elapsed_seconds']:.6f} 秒，"
            f"{s['source_forward_fragment_calls']:,} 次源 fragment 前向；新增拟合/温度拟合/源参数更新均记录为 0。")
    add(f"- 两 RNG 后置评价 summary {eval_summary['elapsed_seconds']:.6f} 秒。上述阶段成本口径不同，"
        '五支联合查询墙钟不能相减冒充 regis2 的 source 或单臂实费。')
    add('regis2 没有单臂成本实测；regis1 既有三固定场景的 ReLU/纯源约 1.58–1.59 倍、'
        '线性单臂时间接近，仅可作为 regis1 特定场景参考，不能当作 regis2 的测量。')
    add('')
    add('## 七、逐扫描与留一扫描')
    add('')
    add('每格依次为 Base / Novel / HM（%）；每扫描仍以固定 12+45 类、union=0 计 0。'
        '留一扫描是累计矩阵减去一个扫描后重算，不是留一整个物理房间、重训练或独立新测试。')
    def triplet(m):
        return f"{m['base_iou']:.4f} / {m['novel_iou']:.4f} / {m['hm']:.4f}"
    for seed in SEEDS:
        for kind, title in [('rooms', '逐扫描'), ('loo', '留一扫描')]:
            add('')
            add(f'### RNG {seed}：{title}')
            add('')
            add('| 扫描 | source B/N/H | zero B/N/H | linear B/N/H | random_linear B/N/H | random_relu B/N/H | 主臂 ΔHM 对源 | 主臂 ΔHM 对随机线性 |')
            add('|---|---:|---:|---:|---:|---:|---:|---:|')
            for scene in scenes:
                row = result[seed][kind][scene]
                add('| ' + scene + ' | ' + ' | '.join(triplet(row[b]) for b in BRANCHES)
                    + f" | {row['random_relu']['hm']-row['source']['hm']:+.4f}"
                    + f" | {row['random_relu']['hm']-row['random_linear']['hm']:+.4f} |")
    add('')
    add('## 八、逐类累计')
    add('')
    add('各类为全扫描累计 IoU；主臂 Δ正确数为累计混淆矩阵对角线之差，不是可从边际矩阵重建的独立纠正/损伤。')
    for seed in SEEDS:
        a = result[seed]['aggregate']; src, relu = a['source'], a['random_relu']
        add('')
        add(f'### RNG {seed}')
        add('')
        add('| 类别 | 组 | 有效目标点 | source IoU | zero IoU | linear IoU | random_linear IoU | random_relu IoU | 主臂 ΔIoU | 主臂 Δ正确数 |')
        add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for i, name in enumerate(ev['class_names']):
            add(f"| {CLASS_ZH[i]}（{name}） | {'Base' if i < 12 else 'Novel'} | {int(src['target'][i]):,} | "
                + ' | '.join(f"{a[b]['iou'][i]:.4f}" for b in BRANCHES)
                + f" | {relu['iou'][i]-src['iou'][i]:+.4f} | {int(relu['intersection'][i]-src['intersection'][i]):+d} |")
    add('')
    add('## 九、范围与最终判断')
    add('')
    add('完整 312 扫描已有历史验证/开发曝光，不是盲测；历史锁定的 7 个物理房间与这 142 个物理房间交集为空，'
        '本轮未纳入、未读取，不能说其已通过。支持和验证物理房间无交集是已封存支持 manifest 的记录，'
        '本次没有重新访问数据集。')
    add('两注册下成熟线性管线均达到各自源门，值得保留这一范围内的证据；但原主 ReLU 在 regis2 '
        '两个推理 RNG 的源 HM 门和附加贡献门都未通过，regis1 的附加贡献门也未通过。'
        '不能由此声称全研究目标、五注册正式验证、未暴露测试、跨数据集或独立训练种子稳定性已完成。')
    add('')
    add('## 十、封存索引')
    add('')
    for key in ('support', 'selection', '20261106', '20261107', 'evaluation'):
        add(f"- {key}：`{STAGES[key][2]}`（{stages[key]['count']} 个成员）。")
    add(f'- regis1 对照评价 seal：`{REGIS1_SEAL_SHA}`；本次仅读取并核验其 evaluation.json。')
    add('')
    add('复算脚本：`python -I -B regis2_validation/make_report.py`；目标报告存在时拒绝覆盖。')

    cross = []
    put = cross.append
    put('# 两支持注册完整验证汇总')
    put('')
    put('两注册对应两份已训练的完整双教师学生及各自支持选择；每份仅有两个推理 RNG。'
        '以下按相同完整 312 扫描、各自同次 source 对照，属于已有历史曝光的验证，不是盲测。')
    put('')
    put('| 注册 | 推理 RNG | 分支 | source HM | 分支 HM | ΔHM 对源 | ΔBase 对源 | Δ准确率对源 | 源门 |')
    put('|---|---|---|---:|---:|---:|---:|---:|---|')
    for reg in ('regis1', 'regis2'):
        for seed in SEEDS:
            a = labels[reg][seed]; src = a['source']
            for b in VARIANTS:
                m = a[b]; dh = m['hm']-src['hm']; db = m['base_iou']-src['base_iou']
                put(f"| {reg} | {seed} | {b} | {src['hm']:.6f} | {m['hm']:.6f} | {dh:+.6f} | "
                    f"{db:+.6f} | {m['accuracy']-src['accuracy']:+.6f} | {'通过' if dh >= .5 and db >= -.3 else '未通过'} |")
    put('')
    put('| 汇总层级 | 分支 | source HM | 分支 HM | ΔHM 对源 | ΔBase 对源 | Δ准确率对源 |')
    put('|---|---|---:|---:|---:|---:|---:|')
    for label, a in [('regis1 内 RNG 均值', prior_means), ('regis2 内 RNG 均值', means), ('两注册等权均值', reg_equal)]:
        for b in VARIANTS:
            m, src = a[b], a['source']
            put(f"| {label} | {b} | {src['hm']:.6f} | {m['hm']:.6f} | {m['hm']-src['hm']:+.6f} | "
                f"{m['base_iou']-src['base_iou']:+.6f} | {m['accuracy']-src['accuracy']:+.6f} |")
    put('')
    put('两条线性支路在四个注册/RNG 配对均通过源 HM +0.5 pp 与 Base −0.3 pp 门；'
        'regis1 线性支路准确率下降需一并考虑。原主 ReLU 在 regis1 两 RNG 的相对最强 linear '
        '增量为 +0.114073/+0.203143 pp，未过 +0.3 pp 附加门；在 regis2 两 RNG 不但附加门未过，'
        '源 HM 门也未过。不能改选原主臂后声称所有目标通过。')
    put('两注册等权均值先分别平均各自两 RNG，再平均注册；不是四个训练种子的统计推断。'
        '7 个历史锁定房间未纳入，尚无五注册正式、未暴露或跨数据集结论。'
        'regis2 没有单臂成本实测，不用 regis1 的三场景成本代替。')
    put('')
    put('详细 regis2 支持、逐扫描、逐类、留一扫描、纠损和封存结果见 '
        '[完整312跨注册双推理种子执行报告](实验记录/20261108_regis2_validation/完整312跨注册双推理种子执行报告.md)。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    with CROSS_REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(cross) + '\n')
    print('SHA 6/6 + 6/6 + 939/939 + 939/939 + 5/5; prediction/sample/checks scans', pred_audit['scans'])
    print('CM/LOO/mean max scalar error %.17g' % max_error)
    for seed in SEEDS:
        a = result[seed]['aggregate']; g = result[seed]['gates']['random_relu_extra']
        print('regis2 %s source %.9f linear %.9f random_linear %.9f relu %.9f relu-source %+.9f relu-control %+.9f' %
              (seed, a['source']['hm'], a['linear']['hm'], a['random_linear']['hm'], a['random_relu']['hm'],
               a['random_relu']['hm']-a['source']['hm'], g['hm_delta_pp']))
    print('report:', REPORT)
    print('cross report:', CROSS_REPORT)


if __name__ == '__main__':
    generate()
