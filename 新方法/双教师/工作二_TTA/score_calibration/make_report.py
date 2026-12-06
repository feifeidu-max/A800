#!/usr/bin/env python3
"""Recalculate this fixed development result from local sealed artifacts only."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_score_calibration'
SELECT = RECORD / 'select_attempt1'
FULL = RECORD / 'full_attempt1'
EVALUATE = RECORD / 'evaluate_attempt1'
JOBS = RECORD / 'jobs'
REPORT = RECORD / '十二开发场景校准判别执行报告.md'
SELECTION_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
PREDICTION_SHA = '3fa83ad40807af30621874a27e2da02342ffe521e3636612066a37740644ae0c'
EVALUATION_SHA = '580bfabe04057733cb8e7cd0d6741ff9ed1763479a9d3c6ecbd4554fca039b13'
OLD_SELECTION_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
LAMBDAS = ((0.01, 'l0p01'), (0.1, 'l0p1'), (1.0, 'l1'))
ALPHAS = (0.05, 0.1, 0.2, 0.4)
SELECT_FILES = {'selection.json', 'support_oof.npz', 'models.npz',
                'input_identity.json', 'runtime.json', 'cost.json'}
EVALUATE_FILES = {'evaluation.json', 'confusion.npz'}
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


def close(actual, expected, message, tolerance=1e-10):
    need(math.isfinite(float(actual)) and math.isfinite(float(expected))
         and abs(float(actual) - float(expected)) <= tolerance, message)


def verify_members(root, seal, expected, absent=()):
    files = seal['files']
    need(set(files) == expected, 'sealed member inventory: ' + str(root))
    missing = set(absent)
    for name, digest in files.items():
        need(Path(name).name == name and isinstance(digest, str) and len(digest) == 64,
             'invalid sealed member: ' + name)
        path = root / name
        if name in missing:
            need(not path.exists(), 'unexpected local probability file: ' + name)
        else:
            need(path.is_file() and not path.is_symlink() and sha(path) == digest,
                 'sealed member SHA mismatch or missing: ' + str(path))
    return len(files) - len(missing)


def verify_seals(selection_seal, prediction_seal, evaluation_seal):
    for root, name, digest, seal, stage in (
        (SELECT, 'selection_seal.json', SELECTION_SHA, selection_seal, 'select'),
        (FULL, 'prediction_seal.json', PREDICTION_SHA, prediction_seal, 'full'),
        (EVALUATE, 'evaluation_seal.json', EVALUATION_SHA, evaluation_seal, 'score_calibration_dev12'),
    ):
        need(sha(root / name) == digest and seal.get('schema_version') == 1
             and seal.get('status') == 'sealed' and seal.get('stage') == stage,
             'seal identity: ' + name)
    need(selection_seal['query_labels_read'] is False and prediction_seal['query_labels_read'] is False,
         'selection/prediction query-label metadata')
    need(prediction_seal['inputs']['selection_seal'] == SELECTION_SHA
         and prediction_seal['inputs']['score_selection'] == OLD_SELECTION_SHA
         and selection_seal['inputs']['score_selection'] == OLD_SELECTION_SHA
         and all(prediction_seal['inputs'].get(k) == v for k, v in selection_seal['inputs'].items()),
         'prediction and selection input linkage')
    need(evaluation_seal['selection_seal_sha256'] == SELECTION_SHA
         and evaluation_seal['prediction_seal_sha256'] == PREDICTION_SHA
         and evaluation_seal['score_selection_seal_sha256'] == OLD_SELECTION_SHA
         and evaluation_seal['prediction_inputs'] == prediction_seal['inputs'],
         'evaluation linkage')
    need(tuple(prediction_seal['branches']) == BRANCHES
         and tuple(row['scene'] for row in prediction_seal['scene_predictions']) == SCENES,
         'prediction scene/branch inventory')
    full_files = {'cost.json', 'input_identity.json', 'runtime.json'}
    full_files |= {prefix + scene + suffix for scene in SCENES for prefix, suffix in (
        ('checks_', '.json'), ('predictions_', '.npz'), ('sample_', '.npz'), ('probabilities_', '.npz'))}
    missing = {'probabilities_' + scene + '.npz' for scene in SCENES}
    counts = (verify_members(SELECT, selection_seal, SELECT_FILES),
              verify_members(FULL, prediction_seal, full_files, missing),
              verify_members(EVALUATE, evaluation_seal, EVALUATE_FILES))
    need(counts == (6, 39, 2), 'local sealed member count')
    return counts


def oof_results(selection):
    with np.load(SELECT / 'support_oof.npz', allow_pickle=False) as z:
        required = {'row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'}
        required |= {v + '_score_' + suffix for v in VARIANTS for _, suffix in LAMBDAS}
        required |= {v + '_prob' for v in VARIANTS}
        need(len(z.files) == len(required) and set(z.files) == required, 'OOF inventory')
        ids, scenes, rooms, labels, weights, p0 = (z[k] for k in
            ('row_index', 'scene', 'room', 'label', 'weight', 'source_prob'))
        n = len(ids)
        need(n == 7135 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n))
             and scenes.shape == rooms.shape == labels.shape == weights.shape == (n,)
             and np.array_equal(np.unique(labels), np.arange(57))
             and len(np.unique(scenes)) == 237 and len(np.unique(rooms)) == 191,
             'OOF support dimensions')
        need(p0.dtype == np.float32 and p0.shape == (n, 57) and np.isfinite(p0).all()
             and np.all((p0 >= 0) & (p0 <= 1))
             and np.allclose(p0.sum(axis=1, dtype=np.float64), 1., rtol=0, atol=1e-5),
             'OOF source probabilities')
        expected_weights = np.empty(n, dtype=np.float64)
        for cls in range(57):
            mask = labels == cls
            class_rooms = np.unique(rooms[mask])
            need(len(class_rooms) >= 2, 'class room support')
            for room in class_rooms:
                selected = mask & (rooms == room)
                expected_weights[selected] = 1. / (57 * len(class_rooms) * int(selected.sum()))
        need(weights.dtype == np.float64 and np.allclose(weights, expected_weights, rtol=0, atol=1e-15)
             and abs(float(weights.sum(dtype=np.float64)) - 1.) <= 1e-12, 'OOF weight identity')
        p64 = p0.astype(np.float64)

        def nll(prob):
            target = prob[np.arange(n), labels].astype(np.float64)
            need(np.isfinite(target).all() and np.all(target > 0), 'OOF target probability')
            return float(np.sum(-np.log(target) * weights, dtype=np.float64))

        baseline = nll(p0)
        all_rows, temperatures, selected_results, max_error, max_prob_error = {}, {}, {}, 0., 0.
        for variant in VARIANTS:
            saved = selection['variants'][variant]
            need(saved['grid_declared'] == {'lambda_rel': [0.01, 0.1, 1.0],
                                           'alpha': [0.0, 0.05, 0.1, 0.2, 0.4]},
                 variant + ' fixed grid')
            recorded = {(row['lambda_rel'], row['alpha']): row for row in saved['grid']}
            need(len(saved['grid']) == len(recorded) == 13, variant + ' candidate count')
            rows = {(None, 0.): baseline}
            temperatures[variant] = {}
            selected_prob = None
            for ridge, suffix in LAMBDAS:
                scores = z[variant + '_score_' + suffix]
                temp = saved['temp_by_lambda'][str(float(ridge))]['temperature']
                need(scores.dtype == np.float64 and scores.shape == (n, 57)
                     and np.isfinite(scores).all() and math.isfinite(temp) and temp > 0,
                     variant + ' saved scores/temperature')
                temperatures[variant][ridge] = temp
                centered = scores - scores.max(axis=1, keepdims=True)
                exp = np.exp(centered / temp)
                q = exp / exp.sum(axis=1, keepdims=True, dtype=np.float64)
                for alpha in ALPHAS:
                    mixed = (1. - alpha) * p64 + alpha * q
                    mixed /= mixed.sum(axis=1, keepdims=True, dtype=np.float64)
                    rows[(ridge, alpha)] = nll(mixed)
                    if (ridge, alpha, temp) == (saved['lambda_rel'], saved['alpha'], saved['temperature']):
                        selected_prob = mixed
            need(set(rows) == set(recorded), variant + ' candidate identity')
            for key, value in rows.items():
                row = recorded[key]
                expected_temp = None if key[0] is None else temperatures[variant][key[0]]
                need(row['temperature'] == expected_temp, variant + ' saved candidate temperature')
                max_error = max(max_error, abs(value - row['nll']))
                close(value, row['nll'], variant + ' candidate NLL')
            chosen = (saved['lambda_rel'], saved['alpha'])
            need(chosen in rows and chosen != (None, 0.) and selected_prob is not None,
                 variant + ' chosen tuple')
            close(rows[chosen], saved['selected_nll'], variant + ' selected NLL')
            close(baseline, saved['baseline_nll'], variant + ' baseline NLL')
            close(baseline - rows[chosen], saved['improvement'], variant + ' NLL improvement')
            existing = z[variant + '_prob']
            need(existing.shape == (n, 57) and existing.dtype == np.float64, variant + ' selected OOF probability')
            prob_error = float(np.max(np.abs(existing - selected_prob)))
            max_prob_error = max(max_prob_error, prob_error)
            need(prob_error <= 1e-12, variant + ' selected OOF probability mismatch')
            all_rows[variant] = rows
            selected_results[variant] = dict(ridge=chosen[0], alpha=chosen[1],
                                             temperature=saved['temperature'], nll=rows[chosen])
        return dict(rows=all_rows, temperature=temperatures, selected=selected_results,
                    baseline=baseline, max_error=max_error, max_prob_error=max_prob_error,
                    base_points=int(np.count_nonzero(labels < 12)))


def metrics(cm):
    target = cm.sum(axis=1)
    intersection = np.diag(cm)
    union = target + cm.sum(axis=0) - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    points = int(target.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0.),
                mean_iou=100 * float(iou.mean()),
                accuracy=100 * int(intersection.sum()) / points if points else None,
                iou=100 * iou, target=target, union=union, intersection=intersection)


def cm_results(evaluation):
    with np.load(EVALUATE / 'confusion.npz', allow_pickle=False) as z:
        need(set(z.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'CM inventory')
        rooms, totals = z['scene_confusion'], z['confusion']
        need(rooms.dtype == totals.dtype == np.int64 and rooms.shape == (12, 5, 57, 57)
             and totals.shape == (5, 57, 57) and np.all(rooms >= 0)
             and np.array_equal(rooms.sum(axis=0), totals)
             and tuple(z['scenes']) == SCENES and tuple(z['branches']) == BRANCHES,
             'saved CM axes or sum')
        rooms, totals = rooms.copy(), totals.copy()
    need(evaluation['scenes'] == list(SCENES) and evaluation['branches'] == list(BRANCHES)
         and len(evaluation['class_names']) == len(evaluation['raw_class_ids']) == len(CLASS_ZH) == 57
         and evaluation['zero_union_policy'] == 'zero_iou_in_all_class_macro', 'evaluation conventions')
    need(all(np.array_equal(cm.sum(axis=1), totals[0].sum(axis=1)) for cm in totals),
         'branch target counts')
    aggregate = {b: metrics(totals[i]) for i, b in enumerate(BRANCHES)}
    per_room = {scene: {b: metrics(rooms[j, i]) for i, b in enumerate(BRANCHES)}
                for j, scene in enumerate(SCENES)}
    loo = {scene: {b: metrics(totals[i] - rooms[j, i]) for i, b in enumerate(BRANCHES)}
           for j, scene in enumerate(SCENES)}
    max_error = 0.
    for scene in (None,) + SCENES:
        computed = aggregate if scene is None else per_room[scene]
        stored = evaluation['aggregate'] if scene is None else evaluation['per_scene'][scene]['branches']
        for b in BRANCHES:
            saved = stored[b]['metrics']
            for key in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy'):
                if computed[b][key] is None:
                    need(saved[key] is None, 'empty CM accuracy')
                else:
                    error = abs(computed[b][key] - saved[key])
                    max_error = max(max_error, error)
                    close(computed[b][key], saved[key], str(scene) + ' ' + b + ' ' + key, 1e-9)
            need(np.array_equal(computed[b]['target'], saved['target'])
                 and np.array_equal(computed[b]['union'], saved['union'])
                 and np.array_equal(computed[b]['intersection'], saved['intersection'])
                 and np.allclose(computed[b]['iou'], saved['iou'], rtol=0, atol=1e-9),
                 str(scene) + ' ' + b + ' per-class CM')
    return dict(totals=totals, aggregate=aggregate, per_room=per_room, loo=loo, max_error=max_error)


def report():
    need(not REPORT.exists(), 'report already exists; refusing to overwrite')
    ss, ps, es = (load(path) for path in (SELECT / 'selection_seal.json', FULL / 'prediction_seal.json',
                                           EVALUATE / 'evaluation_seal.json'))
    counts = verify_seals(ss, ps, es)
    selection, selected_summary, select_cost = (load(SELECT / f) for f in ('selection.json', 'summary.json', 'cost.json'))
    full_summary, full_cost = (load(FULL / f) for f in ('summary.json', 'cost.json'))
    evaluation, eval_summary = (load(EVALUATE / f) for f in ('evaluation.json', 'summary.json'))
    need(sha(FULL / 'summary.json') == es['prediction_summary_sha256'] == evaluation['prediction_summary_sha256']
         and sha(SELECT / 'summary.json') == evaluation['selection_summary_sha256']
         and eval_summary['evaluation_seal_sha256'] == EVALUATION_SHA,
         'summary/seal linkage')
    need(evaluation['prediction_seal_sha256'] == PREDICTION_SHA
         and evaluation['selection_seal_sha256'] == SELECTION_SHA
         and evaluation['score_selection_seal_sha256'] == OLD_SELECTION_SHA
         and evaluation['source_definition'] == 'sealed frozen complete dual-teacher student cache'
         and evaluation['historical_validation_exposure'] is True and evaluation['formal_eligible'] is False,
         'evaluation source/exposure metadata')
    need(all(x['status'] == 'completed' and x['completed'] is True
             for x in (selected_summary, full_summary, eval_summary)), 'stage summary status')
    jobs = {stage: load(JOBS / (stage + '_attempt1.json')) for stage in ('select', 'smoke', 'full')}
    need(all(row['status'] == 'completed' and row['returncode'] == 0 for row in jobs.values()), 'job status')
    oof = oof_results(selection)
    cm = cm_results(evaluation)
    agg, per_room, loo = cm['aggregate'], cm['per_room'], cm['loo']
    records = [load(FULL / ('checks_' + scene + '.json')) for scene in SCENES]
    for scene, row in zip(SCENES, records):
        need(row['invalid_feature_count'] == len(row['invalid_feature_rows']), scene + ' invalid count record')
    transitions = evaluation['aggregate']['random_relu']['comparisons']['vs_source']['transition']
    for field in transitions:
        need(sum(evaluation['per_scene'][s]['branches']['random_relu']['comparisons']['vs_source']
                 ['transition'][field] for s in SCENES) == transitions[field], 'transition sum: ' + field)
    net = int(np.trace(cm['totals'][4]) - np.trace(cm['totals'][0]))
    need(transitions['corrected'] - transitions['damaged'] == transitions['net_corrected'] == net,
         'transition net versus confusion')
    need(selected_summary['chosen'] == {v: {'lambda_rel': oof['selected'][v]['ridge'],
                                            'temperature': oof['selected'][v]['temperature'],
                                            'alpha': oof['selected'][v]['alpha']} for v in VARIANTS},
         'selected summary binding')
    verify_seals(ss, ps, es)
    positive = sum(per_room[s]['random_relu']['hm'] > per_room[s]['source']['hm'] for s in SCENES)
    point_total = sum(row['points'] for row in ps['scene_predictions'])
    evaluated = int(cm['totals'][0].sum())
    coverage = int(np.count_nonzero(cm['totals'][0].sum(axis=1)))
    pred_sum = lambda key: sum(float(row['random_relu'][key]) for row in full_cost['scenes'])
    lines = []
    add = lines.append
    add('# 十二开发场景校准判别执行报告')
    add('')
    add('## 一、结论与边界')
    add('')
    delta_b = agg['random_relu']['base_iou'] - agg['source']['base_iou']
    delta_n = agg['random_relu']['novel_iou'] - agg['source']['novel_iou']
    delta_h = agg['random_relu']['hm'] - agg['source']['hm']
    add(f'主臂 random_relu 相对真实 source 的 Base、Novel 和 HM 分别变化 {delta_b:+.6f}、'
        f'{delta_n:+.6f}、{delta_h:+.6f} 个百分点，满足本次 12 开发场景的增量门 '
        '（HM 至少 +0.5 pp，Base 不低于 −0.3 pp）。这仅是开发结果，不是正式成功。')
    add('这 12 个场景已有历史暴露；支持选择使用的支持也被源模型见过。支持 OOF 只隔离新增判别模块，'
        '不构成无偏泛化评价。下一步为既定参数的 24 场景确认，本次未执行，也未据查询结果重新选择参数。'
        '正式双 seed、完整 312 场景、双教师原官方推理配方、同资源强控制与端到端成本均未由本报告证明通过。')
    add('本次仅在本地读取封存产物、摘要和作业记录，未读取查询 GT，未连接服务器、使用 GPU、加载模型、'
        '重新拟合温度或岭模型、搜索或额外选择参数。原独立评价阶段曾在全部预测封存后读取查询标签；'
        '本次是复算其已保存混淆矩阵，不是声称原评价也未读标签。')
    add('source 是第一工作完整双教师 5-shot regis1 的最终学生冻结源及其缓存，不是 HOP3D 源模型；'
        '源 checkpoint 约定为 `9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65`，'
        '运行记录的模型状态为 `a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b`。'
        '这些是既定身份和记录，不是本次读取 checkpoint 后的字节核验。')
    add('')
    add('## 二、封存完整性与可用性')
    add('')
    add(f'- 本地复算前后 SHA-256 核验：select {counts[0]}/6，full 小成员 {counts[1]}/39，'
        f'evaluate {counts[2]}/2，均一致；三份 seal 自身及跨阶段 seal、相关 summary 的摘要绑定一致。'
        'select 的 models.npz 仅按文件字节计算 SHA，未加载模型。')
    add('- full seal 共 51 成员，其中 12 个 `probabilities_scene*.npz` 未拉取到本地，本次 0/12 核验；'
        '它们的存在、全量概率内容和对应 SHA 均不能据本次本地检查确认。预测、抽样、检查及 cost 等其余 39 成员已核验。')
    add('- `summary.json` 和 `jobs/*.json` 不属于上述 sealed 成员；full summary 的 SHA 被 evaluation seal 绑定，'
        'select summary 的 SHA 被封存的 evaluation.json 绑定；evaluation summary 回指 evaluation seal。作业记录为未封存运行证据。')
    add(f'- select seal：`{SELECTION_SHA}`；full seal：`{PREDICTION_SHA}`；evaluate seal：`{EVALUATION_SHA}`。')
    add('')
    add('## 三、支持 OOF 固定温度复算')
    add('')
    add(f"已保存支持 OOF 为 7,135 点、237 扫描、191 物理房间、57 类，其中 Base {oof['base_points']:,} 点。"
        '支持权重按类别、类内物理房间、房间内点依次等权复算并与保存权重一致。'
        '9 组分数和对应已保存温度直接代入，未重新拟合或重新选择。')
    add('每臂固定 3 个 λ_rel × 4 个正 α，另有一条 α=0 基线，共 13 个；三臂共 39 项。'
        f"全部与封存 NLL 一致，最大绝对差 {oof['max_error']:.3g}；"
        f"所选支持概率与封存值最大绝对差 {oof['max_prob_error']:.3g}。")
    add('')
    add('| 分支 | λ_rel | α | 已保存温度 T | 源 NLL | 所选 NLL | NLL 改善 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for v in VARIANTS:
        item = oof['selected'][v]
        add(f"| {v} | {item['ridge']:g} | {item['alpha']:g} | {item['temperature']:.12f} | "
            f"{oof['baseline']:.9f} | {item['nll']:.9f} | {oof['baseline']-item['nll']:.9f} |")
    add('上表温度为展示值；固定参数应使用 selection.json 的完整精度：'
        + '；'.join(f"{v} T={oof['selected'][v]['temperature']!r}" for v in VARIANTS) + '。')
    add('')
    add('| λ_rel | linear 的 T | random_linear 的 T | random_relu 的 T |')
    add('|---:|---:|---:|---:|')
    for ridge, _ in LAMBDAS:
        add(f'| {ridge:g} | ' + ' | '.join(f"{oof['temperature'][v][ridge]:.12f}" for v in VARIANTS) + ' |')
    add('')
    add('| λ_rel | α | linear NLL | random_linear NLL | random_relu NLL |')
    add('|---:|---:|---:|---:|---:|')
    for ridge, alpha in [(None, 0.)] + [(r, a) for r, _ in LAMBDAS for a in ALPHAS]:
        add(f"| {'—' if ridge is None else format(ridge, 'g')} | {alpha:g} | "
            + ' | '.join(f"{oof['rows'][v][(ridge, alpha)]:.9f}" for v in VARIANTS) + ' |')
    add('')
    add('## 四、五分支累计结果')
    add('')
    add('从每个场景保存的 57×57 混淆矩阵求和，再计算前 12 个 Base 类与后 45 个 Novel 类的宏平均 IoU '
        '及其调和均值 HM；union=0 的类别 IoU 按 0 计入，而不是只对出现类别取均值。'
        f'总点数 {point_total:,}，有效评价点 {evaluated:,}，忽略 {point_total-evaluated:,}；'
        f'有效目标出现 {coverage}/57 类。')
    add('60 个分支×场景和 5 个累计结果的 B/N/H、mIoU、准确率及每类计数均与封存评价一致；'
        f"标量最大绝对差 {cm['max_error']:.3g}。下表单位为百分数，差值单位为百分点。")
    add('')
    add('| 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase 对 source | ΔNovel 对 source | ΔHM 对 source |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for b in BRANCHES:
        m, s = agg[b], agg['source']
        add(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
            f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['base_iou']-s['base_iou']:+.6f} | "
            f"{m['novel_iou']-s['novel_iou']:+.6f} | {m['hm']-s['hm']:+.6f} |")
    add(f"主臂 HM 对 random_linear 为 {agg['random_relu']['hm']-agg['random_linear']['hm']:+.6f} pp，"
        f"对 linear 为 {agg['random_relu']['hm']-agg['linear']['hm']:+.6f} pp。"
        'linear 和 random_linear 的 HM 均上升，但整体点准确率低于 source，不能仅凭 HM 忽略损伤。')
    add('')
    add('## 五、逐场景与留一场景')
    add('')
    add('每格为 Base / Novel / HM；各场景仍按固定 12+45 全类别及 zero-union=0 计算，'
        '不是只算该场景实际出现的类别。')
    add('')
    add('| 场景 | source | zero_update | linear | random_linear | random_relu | 主臂 ΔHM |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    def triplet(m):
        return f"{m['base_iou']:.4f} / {m['novel_iou']:.4f} / {m['hm']:.4f}"
    for scene in SCENES:
        row = per_room[scene]
        add(f'| {scene} | ' + ' | '.join(triplet(row[b]) for b in BRANCHES)
            + f" | {row['random_relu']['hm']-row['source']['hm']:+.4f} |")
    add(f'主臂逐场景 HM 为 {positive}/12 正增量。各场景点数和类别覆盖不同，不能把场景 HM 直接平均当作累计 HM。')
    add('')
    add('留一场景是在累计混淆矩阵中减去该场景后重新计算，并非重训练、重拟合或独立留出实验。'
        '下表为五臂剩余场景 HM，最后一列为主臂相对 source 的增量，单位均为百分数或百分点。')
    add('')
    add('| 排除场景 | source | zero_update | linear | random_linear | random_relu | 主臂 ΔHM |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for scene in SCENES:
        row = loo[scene]
        add(f'| {scene} | ' + ' | '.join(f"{row[b]['hm']:.6f}" for b in BRANCHES)
            + f" | {row['random_relu']['hm']-row['source']['hm']:+.6f} |")
    add('')
    add('## 六、逐类累计表现')
    add('')
    add('以下是保存混淆矩阵重算的 57 类累计 IoU。目标数为该类有效目标点数；'
        'Δ正确数仅是主臂与 source 的该目标类对角线之差，不是可单独还原的逐类纠错数或损伤数。'
        '原始类别名用于明确对应保存的类别映射。')
    add('')
    add('| 类别 | 组 | 目标点数 | source | zero_update | linear | random_linear | random_relu | ΔIoU | Δ正确数 |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, name in enumerate(evaluation['class_names']):
        s, r = agg['source'], agg['random_relu']
        add(f"| {CLASS_ZH[i]}（{name}） | {'Base' if i < 12 else 'Novel'} | {int(s['target'][i]):,} | "
            + ' | '.join(f"{agg[b]['iou'][i]:.4f}" for b in BRANCHES)
            + f" | {r['iou'][i]-s['iou'][i]:+.4f} | {int(r['intersection'][i]-s['intersection'][i]):+d} |")
    add('')
    add('## 七、纠错、损伤与运行证据')
    add('')
    add(f"封存评价记录主臂相对 source：有效点预测改变 {transitions['changed']:,}，"
        f"纠正 {transitions['corrected']:,}，损伤 {transitions['damaged']:,}，"
        f"净增加 {transitions['net_corrected']:,} 个正确点；全部点（含忽略点）预测改变 "
        f"{transitions['changed_all_points']:,}。逐场景转移记录求和与总记录一致，"
        f"且净增加与两个累计混淆矩阵对角线之差 {net:,} 一致。"
        '纠正和损伤各自无法仅从两个边际混淆矩阵推回；它们是原评价保存的配对转移统计，不是本次独立重做。')
    add('以下是已封存 checks、cost、summary 或作业记录的运行证据，不是重新执行模型或重新验证缺失概率。')
    add(f"- 12 份 checks 报告 source/zero 概率逐字节一致为 {sum(r['source_zero_exact'] is True for r in records)}/12，"
        f"argmax 一致为 {sum(r['source_zero_argmax_equal'] is True for r in records)}/12；"
        f"invalid feature 合计 {sum(r['invalid_feature_count'] for r in records)}。"
        '固定实现规定 invalid 回退 source；缺少全量概率和源缓存，本次无法独立复核全量逐字节等同性或 invalid 判定。')
    cpu_diffs = [float(r['cpu_gpu_score_max_abs'][v]) for r in records for v in VARIANTS
                 if r['cpu_gpu_score_max_abs'][v] is not None]
    cast_diffs = [float(r['fp64_to_fp32_max_abs'][v]) for r in records for v in VARIANTS]
    need(len(cpu_diffs) == len(cast_diffs) == 36, 'score metadata inventory')
    add(f'- checks 保存的 CPU/GPU 前 16 原始点中有效子集分数最大绝对差为 {max(cpu_diffs):.3g}，'
        f'FP64 转 FP32 的最大绝对差为 {max(cast_diffs):.3g}；它们是运行诊断，不是本次 CPU/GPU 对算。')
    add('- 固定实现对任意 α=0 直接复制 source 原 dtype 与字节，不先归一；此轮三个选中臂均为正 α，'
        'zero_update 是 α=0 工程控制。正 α 概率混合允许 source 的零概率列变正；'
        '不应错误要求正 α 保持零列或声称本次重新检验了全部概率。源 checkpoint/参数不得更新。')
    add(f"- select cost 记录 {select_cost['temperature_fit_count']} 次标量温度拟合、"
        f"{select_cost['closed_form_solve_count']} 次新全支持闭式解、复用旧 {select_cost['reused_old_ridge_solves']} 次岭解；"
        f"full cost 记录新温度拟合 {full_cost['temperature_fit_count']}、新闭式解 {full_cost['closed_form_solve_count']}。"
        f"源模型更新 select/full 分别为 {select_cost['source_model_update_count']}/{full_cost['source_model_update_count']}，"
        '均记录未执行源模型前向。这些次数为历史运行记录，本次没有拟合。')
    add(f"- select summary 耗时 {selected_summary['elapsed_seconds']:.6f} 秒，"
        f"select job 耗时 {jobs['select']['elapsed_seconds']:.6f} 秒；"
        f"full 预测 summary 耗时 {full_summary['elapsed_seconds']:.6f} 秒，"
        f"full job 耗时 {jobs['full']['elapsed_seconds']:.6f} 秒；"
        f"独立 CPU 评价 summary 耗时 {eval_summary['elapsed_seconds']:.6f} 秒。"
        'summary、job 与分项计时口径不同且可能重叠，不可直接相加为端到端成本。')
    add(f"- full cost 中主臂 12 场景 score 分项合计 {pred_sum('score_seconds'):.6f} 秒、"
        f"mix 分项合计 {pred_sum('mix_seconds'):.6f} 秒；"
        f"full 封存前记录 {full_cost['elapsed_before_seal_seconds']:.6f} 秒。"
        '这些不是含源提取、建库、旧 OOF、I/O 和所有开销的单方法端到端时间。'
        '源特征、支持 bank 和旧 1,720 次解均为复用资产，其历史成本不为零。')
    add('')
    add('## 八、可重复范围与不足')
    add('')
    add('本报告由 `python -I -B score_calibration/make_report.py` 从上述本地保存结果一次生成；'
        '报告已存在时脚本拒绝覆盖。仅复算已固定的 39 项融合 NLL、已保存混淆矩阵的累计/场景/类别/留一场景指标及必要一致性算术。'
        '封存和指标一致不证明原始预测或标签本身正确，也不使已暴露开发场景变成正式测试。')
    add('缺失的 12 份全量概率未读取、未哈希，因而无法本地独立复核 source/zero 全量概率、'
        '每点概率归一化、概率与预测 argmax 的全量一致性或正 α 的全部逐点行为。'
        '逐点配对标签未读取，无法从混淆矩阵独立重做纠错/损伤分解。'
        '对源 checkpoint 字节、真实模型前向和历史总成本也没有新增独立验证。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('SHA select 6/6, full local 39/39, evaluation 2/2; full probabilities absent 12/12')
    print('39 fixed OOF NLLs; maximum absolute error %.17g' % oof['max_error'])
    print('CM scalar maximum absolute error %.17g; room positive %d/12; net %d' % (cm['max_error'], positive, net))
    print('report:', REPORT)


if __name__ == '__main__':
    report()
