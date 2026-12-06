#!/usr/bin/env python3
"""Recompute a frozen-cache report from saved local artifacts only."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_frozen_cache'
SELECT, PRED, EVAL = (RECORD / name for name in ('select_attempt1', 'full_attempt1', 'evaluate_attempt1'))
REPORT = RECORD / '十二开发场景冻结缓存执行报告.md'
PROTOCOL = ROOT / '冻结双教师支持缓存_固定整房间选择协议_20261108.md'
MANIFEST = ROOT / 'frozen_cache' / 'code_manifest.json'
JOBS = RECORD / 'jobs'
BRANCHES = ('source', 'zero_update', 'point_kernel', 'prototype', 'room_kernel')
VARIANTS = ('room_kernel', 'point_kernel', 'prototype')
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00', 'scene0030_00', 'scene0046_00',
          'scene0050_00', 'scene0063_00', 'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
REFS = (('vs_source', 0), ('vs_zero_update', 1), ('vs_point_kernel', 2), ('vs_prototype', 3))
BETAS = ((1., 'b1'), (5.5, 'b5p5'), (10., 'b10'))
ALPHAS = (.25, .5, 1., 2., 4.)
ZH = ('冰箱', '书桌', '窗帘', '书架', '床', '桌子', '窗户', '柜子', '门', '椅子', '地板', '墙',
      '垃圾桶', '天花板', '门框', '物体', '架子', '水槽', '画', '背包', '沙发', '箱子', '枕头', '暖气片',
      '镜子', '白板', '灯', '马桶', '书', '显示器', '毛巾', '电视', '衣服', '咖啡桌', '办公椅', '床头柜',
      '包', '抽屉柜', '卫生纸', '回收桶', '厨房橱柜', '浴缸', '电话', '植物', '凳子', '键盘', '鞋', '夹克',
      '浴帘', '扶手椅', '微波炉', '电脑主机', '浴室洗手台柜', '厨房台面', '淋浴墙', '擦手纸分配器', '文件柜')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def close(a, b, label, tol=1e-8):
    if a is None or b is None:
        need(a is None and b is None, label + ' null mismatch')
    else:
        need(math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol), label + ': ' + str((a, b)))


def metrics(cm):
    intersection = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    union = target + cm.sum(axis=0) - intersection
    iou = np.divide(100 * intersection, union, out=np.zeros_like(intersection), where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    present = target > 0
    def present_mean(start, end):
        selected = present[start:end]
        return float(iou[start:end][selected].mean()) if selected.any() else None
    return dict(intersection=intersection, target=target, union=union, iou=iou,
                base_iou=base, novel_iou=novel, hm=2 * base * novel / (base + novel) if base + novel else 0.,
                mean_iou=float(iou.mean()), accuracy=float(100 * intersection.sum() / cm.sum()) if cm.sum() else None,
                present_target_base_iou=present_mean(0, 12), present_target_novel_iou=present_mean(12, 57),
                present_target_mean_iou=present_mean(0, 57), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), evaluated_points=int(cm.sum()),
                correct_points=int(intersection.sum()))


def verify_metrics(cm, stored, label):
    value = metrics(cm)
    for key in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy', 'present_target_base_iou',
                'present_target_novel_iou', 'present_target_mean_iou'):
        close(value[key], stored[key], label + ' ' + key)
    for key in ('intersection', 'target', 'union', 'iou'):
        need(np.allclose(value[key], stored[key], rtol=0, atol=1e-8), label + ' ' + key)
    for key in ('present_target_classes', 'zero_union_classes', 'evaluated_points', 'correct_points'):
        need(value[key] == stored[key], label + ' ' + key)
    return value


def verify_sealed(root, seal, missing_names, expected_local):
    files = seal['files']
    local, missing = 0, set()
    for name, digest in files.items():
        need(Path(name).name == name, 'unsafe member path')
        path = root / name
        if path.is_file():
            need(not path.is_symlink() and sha(path) == digest, 'member SHA: ' + name)
            local += 1
        else:
            missing.add(name)
    need(local == expected_local and missing == missing_names, 'local member inventory')


def recompute_oof(selection):
    with np.load(SELECT / 'support_oof.npz', allow_pickle=False) as z:
        names = {'row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'}
        names |= {variant + '_score_' + suffix for variant in VARIANTS for _, suffix in BETAS}
        names |= {variant + '_prob' for variant in VARIANTS}
        need(len(z.files) == len(names) and set(z.files) == names, 'OOF fields')
        ids, scans, points, rooms, labels, weight, p0 = (z[key] for key in
            ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'))
        n = len(ids)
        need(n == 7135 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n))
             and scans.shape == points.shape == rooms.shape == labels.shape == weight.shape == (n,)
             and labels.dtype.kind in 'iu' and np.array_equal(np.unique(labels), np.arange(57))
             and len(np.unique(scans)) == 237 and len(np.unique(rooms)) == 191
             and all(str(scene)[:9] == str(room) for scene, room in zip(scans, rooms)), 'OOF support axes')
        expected_weight = np.zeros(n, dtype=np.float64)
        for cls in range(57):
            mask = labels == cls
            class_rooms = np.unique(rooms[mask])
            need(len(class_rooms) >= 2, 'support class needs multiple rooms')
            for room in class_rooms:
                selected = mask & (rooms == room)
                expected_weight[selected] = 1. / (57 * len(class_rooms) * int(selected.sum()))
        need(weight.dtype == np.float64 and np.allclose(weight, expected_weight, atol=1e-15, rtol=0)
             and abs(weight.sum(dtype=np.float64) - 1.) < 1e-12, 'class/room/point weights')
        need(p0.dtype == np.float32 and p0.shape == (n, 57) and np.isfinite(p0).all()
             and np.all((p0 >= 0) & (p0 <= 1)) and np.allclose(p0.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0)
             and np.all(p0[np.arange(n), labels] > 0), 'OOF source probability')
        def nll(prob):
            selected = prob[np.arange(n), labels]
            need(np.isfinite(selected).all() and np.all(selected > 0), 'zero/nonfinite support target probability')
            return float(np.sum(-np.log(selected.astype(np.float64)) * weight, dtype=np.float64))
        baseline = nll(p0)
        grids, max_error = {}, 0.
        for variant in VARIANTS:
            scores_by_beta = {}
            rows = [(None, 0., baseline)]
            for beta, suffix in BETAS:
                score = z[variant + '_score_' + suffix]
                need(score.shape == (n, 57) and score.dtype.kind == 'f' and np.isfinite(score).all(), 'OOF score schema')
                score64 = score.astype(np.float64)
                scores_by_beta[beta] = score64
                for alpha in ALPHAS:
                    unnormalized = p0.astype(np.float64) * np.exp(alpha * (score64 - score64.max(axis=1, keepdims=True)))
                    normalizer = unnormalized.sum(axis=1, keepdims=True, dtype=np.float64)
                    need(np.isfinite(normalizer).all() and np.all(normalizer > 0), 'OOF normalization')
                    rows.append((beta, alpha, nll(unnormalized / normalizer)))
            stored = selection['variants'][variant]
            actual = {(row['beta'], row['alpha']): row['nll'] for row in stored['grid']}
            need(len(actual) == 16 and len(rows) == 16 and set(actual) == {(b, a) for b, a, _ in rows},
                 variant + ' candidate inventory')
            for beta, alpha, value in rows:
                diff = abs(value - actual[(beta, alpha)])
                max_error = max(max_error, diff)
                close(value, actual[(beta, alpha)], variant + ' OOF NLL', tol=1e-10)
            best = min(value for _, _, value in rows)
            candidates = [row for row in rows if row[2] <= best + 1e-12]
            winner = min(candidates, key=lambda row: (row[1], -1. if row[0] is None else row[0]))
            if baseline - winner[2] <= 1e-12:
                winner = rows[0]
            beta, alpha, value = winner
            need((stored['beta'], stored['alpha']) == (beta, alpha), variant + ' selection rule')
            close(stored['baseline_nll'], baseline, variant + ' baseline', tol=1e-10)
            close(stored['selected_nll'], value, variant + ' selected', tol=1e-10)
            close(stored['improvement'], baseline - value, variant + ' improvement', tol=1e-10)
            if alpha == 0:
                selected_prob = p0.astype(np.float64)
            else:
                score64 = scores_by_beta[beta]
                unnormalized = p0.astype(np.float64) * np.exp(alpha * (score64 - score64.max(axis=1, keepdims=True)))
                selected_prob = unnormalized / unnormalized.sum(axis=1, keepdims=True, dtype=np.float64)
            need(np.allclose(selected_prob, z[variant + '_prob'], atol=1e-12, rtol=0), variant + ' selected OOF prob')
            grids[variant] = rows
        return grids, max_error, n, len(np.unique(scans)), len(np.unique(rooms)), int((labels < 12).sum())


def fmt(value, places=6):
    return '无有效点' if value is None else f'{value:.{places}f}'


def main():
    need(not REPORT.exists(), '报告已存在，为避免覆盖而停止')
    ss, ps, es = (load(root / name) for root, name in ((SELECT, 'selection_seal.json'),
        (PRED, 'prediction_seal.json'), (EVAL, 'evaluation_seal.json')))
    select, pred_summary, select_summary, eval_summary, result = (load(path) for path in (
        SELECT / 'selection.json', PRED / 'summary.json', SELECT / 'summary.json',
        EVAL / 'summary.json', EVAL / 'evaluation.json'))
    select_cost, cost = load(SELECT / 'cost.json'), load(PRED / 'cost.json')
    manifest = load(MANIFEST)
    select_job, pred_job = load(JOBS / 'select_attempt1.json'), load(JOBS / 'full_attempt1.json')
    launch = load(JOBS / 'full_attempt1.launch.json')
    need(ss['status'] == ps['status'] == es['status'] == 'sealed' and ss['stage'] == 'select'
         and ps['stage'] == 'full' and es['stage'] == 'frozen_cache_dev12', 'seal status')
    need(len(ss['files']) == 5 and len(ps['files']) == 51 and len(es['files']) == 2, 'seal member counts')
    verify_sealed(SELECT, ss, set(), 5)
    verify_sealed(PRED, ps, {f'probabilities_{scene}.npz' for scene in SCENES}, 39)
    need(set(es['files']) == {'evaluation.json', 'confusion.npz'}, 'evaluation members')
    verify_sealed(EVAL, es, set(), 2)
    selection_sha, prediction_sha, evaluation_sha = (sha(root / name) for root, name in (
        (SELECT, 'selection_seal.json'), (PRED, 'prediction_seal.json'), (EVAL, 'evaluation_seal.json')))
    need(selection_sha == select_summary['selection_seal_sha256'] == pred_summary['selection_seal_sha256']
         == eval_summary['selection_seal_sha256'] == es['selection_seal_sha256'] == result['selection_seal_sha256'],
         'selection seal linkage')
    need(prediction_sha == pred_summary['prediction_seal_sha256'] == eval_summary['prediction_seal_sha256']
         == es['prediction_seal_sha256'] == result['prediction_seal_sha256'], 'prediction seal linkage')
    need(evaluation_sha == eval_summary['evaluation_seal_sha256'], 'evaluation seal linkage')
    need(sha(PRED / 'summary.json') == es['prediction_summary_sha256'] == result['prediction_summary_sha256']
         and sha(SELECT / 'summary.json') == result['selection_summary_sha256'], 'summary linkage')
    need(ps['inputs'] == es['prediction_inputs'] == result['prediction_inputs']
         and ps['inputs'] == dict(ss['inputs'], selection_seal=selection_sha), 'input binding')
    need(load(SELECT / 'input_identity.json')['inputs'] == ss['inputs']
         and load(PRED / 'input_identity.json')['inputs'] == ps['inputs'], 'input identity files')
    need(sha(PROTOCOL) == manifest['protocol_sha256'] == ss['inputs']['protocol']
         and sha(MANIFEST) == launch['manifest_sha256'], 'protocol/manifest binding')
    need(all(x['status'] == 'completed' and x.get('returncode', 0) == 0
             for x in (select_summary, pred_summary, eval_summary, select_job, pred_job)), 'stage completion')
    need(select_summary['engineering_passed'] is True and pred_summary['engineering_passed'] is True
         and select_summary['query_labels_read'] is False and pred_summary['query_labels_read'] is False
         and pred_summary['source_model_forward_executed'] is False and pred_summary['fit_count'] == 0
         and eval_summary['query_labels_read'] is True and result['predictions_fully_sealed_before_target_read'] is True
         and result['labels_used_only_for_evaluation'] is True, 'no-label/fit boundary')
    need(select['source_model_saw_support'] is True and select['selection_is_unbiased_evaluation'] is False
         and result['historical_validation_exposure'] is True and result['formal_eligible'] is False,
         'selection/development scope')
    need(tuple(result['scenes']) == SCENES and tuple(result['branches']) == tuple(ps['branches']) == BRANCHES,
         'scene/branch order')
    grids, nll_error, support_n, scans_n, rooms_n, base_n = recompute_oof(select)
    chosen = {name: dict(alpha=select['variants'][name]['alpha'], beta=select['variants'][name]['beta']) for name in VARIANTS}
    need(chosen == select_summary['chosen'] and result['selection'] == select, 'selection tuple binding')
    with np.load(EVAL / 'confusion.npz', allow_pickle=False) as z:
        need(set(z.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'confusion fields')
        per, total = z['scene_confusion'], z['confusion']
        need(tuple(z['scenes']) == SCENES and tuple(z['branches']) == BRANCHES, 'confusion order')
    need(per.shape == (12, 5, 57, 57) and total.shape == (5, 57, 57)
         and per.dtype.kind in 'iu' and total.dtype.kind in 'iu' and np.all(per >= 0)
         and np.array_equal(per.sum(axis=0), total) and np.all(per.sum(axis=3) == per.sum(axis=3)[:, :1, :])
         and np.array_equal(per[:, 0], per[:, 1]), 'confusion schema/aggregation')
    need(result['zero_union_policy'] == 'zero_iou_in_all_class_macro' and len(result['class_names']) == len(ZH) == 57,
         'class evaluation policy')
    aggregate = [verify_metrics(total[i], result['aggregate'][branch]['metrics'], branch) for i, branch in enumerate(BRANCHES)]
    room, leave, checks = [], [], []
    changed = {key: 0 for key, _ in REFS}
    sample_zero_max = 0.
    for i, entry in enumerate(ps['scene_predictions']):
        scene, n = entry['scene'], entry['points']
        need(scene == SCENES[i] and set(entry['paths']) == set(entry['sha256']) ==
             {'prediction', 'probability', 'sample', 'checks'}, 'prediction scene/member inventory')
        for kind, name in entry['paths'].items():
            need(ps['files'][name] == entry['sha256'][kind], scene + ' member binding')
        with np.load(PRED / entry['paths']['prediction'], allow_pickle=False) as z:
            pred, ids = z['pred'], z['point_id']
            need(z['scene'].item() == scene and tuple(z['branches']) == BRANCHES and pred.dtype == np.uint8
                 and pred.shape == (5, n) and np.all(pred < 57) and ids.dtype == np.int64
                 and np.array_equal(ids, np.arange(n, dtype=np.int64)) and np.array_equal(pred[0], pred[1]),
                 scene + ' raw axis/source zero')
            with np.load(PRED / entry['paths']['sample'], allow_pickle=False) as s:
                p, sample_ids = s['prob'], s['point_id']
                need(s['scene'].item() == scene and tuple(s['branches']) == BRANCHES
                     and p.shape == (5, min(16, n), 57) and np.array_equal(sample_ids, ids[:min(16, n)])
                     and np.isfinite(p).all() and np.array_equal(p.argmax(axis=2), pred[:, sample_ids]), scene + ' sample')
                sample_zero_max = max(sample_zero_max, float(np.max(np.abs(p[0] - p[1]))))
            for key, ref in REFS:
                t = result['per_scene'][scene]['branches']['room_kernel']['comparisons'][key]['transition']
                actual = int(np.count_nonzero(pred[4] != pred[ref]))
                need(actual == t['changed_all_points'] and t['corrected'] - t['damaged'] == t['net_corrected']
                     == int(np.trace(per[i, 4]) - np.trace(per[i, ref])), scene + ' transition ' + key)
                changed[key] += actual
        check = load(PRED / entry['paths']['checks'])
        need(check['query_labels_read'] is False and check['source_model_forward_executed'] is False
             and check['source_zero_exact'] is True and check['source_zero_argmax_equal'] is True
             and check['point_id_is_raw_row'] is True and check['probability_finite_normalized'] is True
             and check['selection'] == chosen and check['invalid_feature_count'] == entry['invalid_feature_count']
             and len(check['invalid_feature_rows']) == entry['invalid_feature_count'], scene + ' checks')
        checks.append(check)
        room.append([verify_metrics(per[i, j], result['per_scene'][scene]['branches'][branch]['metrics'],
                                    scene + ' ' + branch) for j, branch in enumerate(BRANCHES)])
        leave.append([metrics(total[j] - per[i, j]) for j in range(5)])
    comps = result['aggregate']['room_kernel']['comparisons']
    for key, ref in REFS:
        comp = comps[key]
        need(comp['reference_branch'] == BRANCHES[ref], key + ' branch')
        for field in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy'):
            close(aggregate[4][field] - aggregate[ref][field], comp['delta_pp'][field], key + ' ' + field)
        t = comp['transition']
        need(changed[key] == t['changed_all_points'], key + ' changed total')
        for field in t:
            need(sum(result['per_scene'][s]['branches']['room_kernel']['comparisons'][key]['transition'][field]
                     for s in SCENES) == t[field], key + ' transition total ' + field)
        need(t['net_corrected'] == int(np.trace(total[4]) - np.trace(total[ref])), key + ' net')
    need([row['scene'] for row in cost['scenes']] == list(SCENES), 'cost scene order')
    scores = [c['cpu_gpu_score_max_abs'][v] for c in checks for v in VARIANTS
              if c['cpu_gpu_score_max_abs'][v] is not None]
    casts = [c['fp64_to_fp32_max_abs'][v] for c in checks for v in VARIANTS]
    invalid = sum(c['invalid_feature_count'] for c in checks)
    need(scores and all(math.isfinite(x) and 0 <= x <= 1e-5 for x in scores), 'CPU/GPU score discrepancy')
    need(all(math.isfinite(x) and x >= 0 for x in casts), 'probability cast discrepancy')
    presence = result['target_present']
    delta = [aggregate[4][key] - aggregate[0][key] for key in ('base_iou', 'novel_iou', 'hm')]
    loo_delta = [row[4]['hm'] - row[0]['hm'] for row in leave]
    positive = sum(row[4]['hm'] > row[0]['hm'] for row in room)
    text = []
    def add(value=''):
        text.append(value)
    add('# 十二开发场景冻结缓存执行报告')
    add()
    add('## 一、问题与结论')
    add()
    add(f"**固定缓存配置未带来查询场景收益。** 主臂 room_kernel 的 Base/Novel/HM 为 {aggregate[4]['base_iou']:.6f}/{aggregate[4]['novel_iou']:.6f}/{aggregate[4]['hm']:.6f}，相对同运行 source 为 {delta[0]:+.6f}/{delta[1]:+.6f}/{delta[2]:+.6f} 个百分点。point_kernel 的 HM 为 {aggregate[2]['hm']:.6f}，prototype 为 {aggregate[3]['hm']:.6f}，均未改善 source。按既定结论停止此固定配置，不用查询结果扫描参数。")
    t = comps['vs_source']['transition']
    add(f"主臂 {positive}/12 个房间 HM 为正，但累计有效点纠正 {t['corrected']:,}、损伤 {t['damaged']:,}、净纠正 {t['net_corrected']:+,}；房间数不能替代累计类别宏平均。工程通过不等于研究成功。")
    add()
    add('本组为历史暴露的 12 场景、单源种子开发评价，不是盲测、正式双源种子或 312 场景/42-crop 完整评测。正式目标每源种子 HM 相对 source 至少 +0.5 个百分点且 Base 不低于 source 0.3 个百分点；本轮 HM 下降。')
    add()
    add('## 二、冻结模型与支持选择')
    add()
    add('source 是第一工作完整双教师训练得到的最终学生模型，查询阶段复用已封存的原点特征和概率，没有新模型前向或查询参数拟合。三种缓存分别为类内点均值 point_kernel、类内房间均衡原型 prototype、类内房间均衡多实例 room_kernel；正 α 在源概率上指数重权，零列保持零。')
    add(f'支持选择使用已授权的 {support_n:,} 个支持点、{scans_n} 个扫描、{rooms_n} 个物理房间，Base {base_n:,}、Novel {support_n-base_n:,} 个点；按完整物理房间留出，权重为类别、类内房间和房间内点依次等权。')
    add('本报告直接使用已保存的 OOF 分数、支持标签及权重，独立复算每臂 16 个固定候选 NLL 和既定 tie 规则，没有重新拟合或新检索。源模型训练已见这些支持；OOF 只隔离新增缓存模块，支持 NLL 改善不是查询泛化或无偏性能证据。')
    add()
    add('| 分支 | β | α | 源 NLL | 选中 NLL | NLL 改善 |')
    add('|---|---:|---:|---:|---:|---:|')
    for variant in VARIANTS:
        v = select['variants'][variant]
        add(f"| {variant} | {v['beta']} | {v['alpha']} | {v['baseline_nll']:.9f} | {v['selected_nll']:.9f} | {v['improvement']:.9f} |")
    add(f'三臂各 16 个候选共 48 项 NLL 与保存记录一致，最大绝对差 {nll_error:.3g}；选择 tuple 与封存 summary 和查询 checks 一致。')
    add()
    add('| β | α | room_kernel NLL | point_kernel NLL | prototype NLL |')
    add('|---:|---:|---:|---:|---:|')
    for i, (beta, alpha, _) in enumerate(grids['room_kernel']):
        add(f"| {'—' if beta is None else beta} | {alpha:g} | " + ' | '.join(f'{grids[v][i][2]:.9f}' for v in VARIANTS) + ' |')
    add()
    add('## 三、累计指标')
    add()
    add('12 场景先累计 57×57 cm；前 12 类 Base、后 45 类 Novel，union=0 计 0，HM 为两组均值的调和平均。数值为百分比，差值为百分点。')
    add('| 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase | ΔNovel | ΔHM |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for branch, value in zip(BRANCHES, aggregate):
        add(f"| {branch} | {value['base_iou']:.6f} | {value['novel_iou']:.6f} | {value['hm']:.6f} | {value['mean_iou']:.6f} | {fmt(value['accuracy'])} | {value['base_iou']-aggregate[0]['base_iou']:+.6f} | {value['novel_iou']-aggregate[0]['novel_iou']:+.6f} | {value['hm']-aggregate[0]['hm']:+.6f} |")
    add(f"目标出现覆盖 Base {presence['base_present_count']}/12、Novel {presence['novel_present_count']}/45；共 {presence['total_points']:,} 原点，有效 {presence['evaluated_points']:,}，忽略 {presence['ignored_points']:,}。")
    add()
    add('## 四、主臂纠损')
    add()
    add('全部点改变由本地标签逐点核对；纠正/损伤配对来自封存评价，净纠正已用 cm 对角线差复核。全部点包含忽略点，其余纠损只统计有效点。')
    add('| 对照 | 全部点改变 | 有效点改变 | 纠正 | 损伤 | 净纠正 | Novel→Base | Base→Novel |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for key, _ in REFS:
        t = comps[key]['transition']
        add(f"| {key[3:]} | {t['changed_all_points']:,} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} | {t['novel_to_base']:,} | {t['base_to_novel']:,} |")
    add()
    add('## 五、逐场景五支')
    add()
    add('逐房间 HM 使用固定类别分母，不能简单平均替代累计 cm 指标；Δ 为主臂相对同房间 source。')
    add('| 场景 | source | zero | point | prototype | room | ΔHM | 纠正/损伤/净纠正 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for scene, row in zip(SCENES, room):
        t = result['per_scene'][scene]['branches']['room_kernel']['comparisons']['vs_source']['transition']
        add(f'| {scene} | ' + ' | '.join(f"{v['hm']:.3f}" for v in row)
            + f" | {row[4]['hm']-row[0]['hm']:+.3f} | {t['corrected']:,}/{t['damaged']:,}/{t['net_corrected']:+,} |")
    add()
    add('## 六、逐类累计 IoU')
    add()
    add('目标点数由累计 cm 给出；目标为零的类别仍可能被误预测，原始类别编号是 segment200 连续索引而非 NYU ID。')
    add('| 索引 | 组 | 类别 | 目标点 | source | zero | point | prototype | room | room−source |')
    add('|---:|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for i, name in enumerate(result['class_names']):
        add(f"| {i} | {'Base' if i < 12 else 'Novel'} | {ZH[i]}（{name}） | {aggregate[0]['target'][i]:,} | "
            + ' | '.join(f"{m['iou'][i]:.3f}" for m in aggregate)
            + f" | {aggregate[4]['iou'][i]-aggregate[0]['iou'][i]:+.3f} |")
    add()
    add('## 七、去一房间累计复算')
    add()
    add('每行从各支累计 cm 减去同一场景再重算其余 11 场景；这只是同批已保存预测的敏感性描述，不是新 GT 评价、重新训练或参数选择。')
    add('| 去掉场景 | source | zero | point | prototype | room | ΔHM |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for scene, row in zip(SCENES, leave):
        add(f'| {scene} | ' + ' | '.join(f"{v['hm']:.6f}" for v in row) + f" | {row[4]['hm']-row[0]['hm']:+.6f} |")
    lo, hi = int(np.argmin(loo_delta)), int(np.argmax(loo_delta))
    add(f'去一房间后主臂相对 source 的 ΔHM 为正 {sum(d > 0 for d in loo_delta)}/12 次，范围 {loo_delta[lo]:+.6f}（去掉 {SCENES[lo]}）至 {loo_delta[hi]:+.6f}（去掉 {SCENES[hi]}）；不是单场景的因果贡献。')
    add()
    add('## 八、核验与费用')
    add()
    add(f'- 选择封存 **5/5**、查询预测本地成员 **39/39**、独立评价 **2/2** 的 SHA 均一致。预测 seal 共 51 项，其中 12 个完整概率文件留在远端，本次未读取、未本地核 SHA。选择/预测/评价 seal、summary 与输入身份相互绑定。')
    add(f'- 本地 12 场景 source/zero 标签逐点一致，前 16 点概率样本最大差 {sample_zero_max:.9g}；checks 记录完整 source/zero 概率精确一致。本地无完整概率，不能独立重算全概率零列保持或 fallback 的逐概率字节。')
    add(f'- checks 记录无效查询特征 {invalid:,} 行；CPU/GPU 前 16 原点有效子集分数最大误差 {max(scores):.9g}，FP64 重权转 FP32 最大绝对误差 {max(casts):.9g}。这些是封存运行记录，不是本次使用 GPU 的重测。')
    add(f"- 支持选择耗时 {select_summary['elapsed_seconds']:.6f} 秒，12 场景查询耗时 {pred_summary['elapsed_seconds']:.6f} 秒；独立评价 summary 为 {eval_summary['elapsed_seconds']:.6f} 秒（其内部计时 {result['elapsed_seconds']:.6f} 秒），不同阶段及包含范围应分开解释。")
    add(f"- 查询 GPU 峰值 allocated {cost['peak_allocated_bytes']:,} B（{cost['peak_allocated_bytes']/2**20:.2f} MiB）、reserved {cost['peak_reserved_bytes']:,} B（{cost['peak_reserved_bytes']/2**20:.2f} MiB），两者不可相加；支持选择峰值分别为 {select_cost['peak_allocated_bytes']:,}/{select_cost['peak_reserved_bytes']:,} B。")
    add(f"- 原查询运行记录共读取缓存 {sum(row['query_read_seconds'] for row in cost['scenes']):.3f} 秒；主 room 核计算 {sum(row['room_kernel']['score_seconds'] for row in cost['scenes']):.3f} 秒、重权 {sum(row['room_kernel']['reweight_seconds'] for row in cost['scenes']):.3f} 秒、{sum(row['room_kernel']['blocks'] for row in cost['scenes']):,} 块。分项不是独立单管线端到端实测，不能直接相加宣称部署耗时。")
    add('- 已有源模型提取和支持建库作为复用资产，其成本没有包含在本轮查询耗时中，不能当作零。')
    add(f'- 选择 seal SHA256：`{selection_sha}`；预测 seal SHA256：`{prediction_sha}`；评价 seal SHA256：`{evaluation_sha}`。')
    add('- 所有逐场景 cm 求和等于累计 cm；逐支累计及逐场景的交集、目标、并集、IoU 和指标均已与封存评价核对。')
    add()
    add('本地复算：`python -I -B frozen_cache/make_report.py`。脚本只读取已保存的本地文件；报告已存在时为避免覆盖会退出。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(text) + '\n')
    print('selection 5/5; prediction 39/39 local; 12 remote probabilities not checked; evaluation 2/2')
    print('OOF NLL 48/48; max abs error %.3g' % nll_error)
    print('HM: ' + ', '.join(f"{branch}={aggregate[i]['hm']:.6f}" for i, branch in enumerate(BRANCHES)))
    print('room vs source delta B/N/H=%+.6f/%+.6f/%+.6f; positive rooms=%d/12' % (*delta, positive))
    print('report: ' + str(REPORT))


if __name__ == '__main__':
    main()
