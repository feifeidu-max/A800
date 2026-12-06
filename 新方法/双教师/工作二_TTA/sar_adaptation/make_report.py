#!/usr/bin/env python3
"""Recompute a SAR development report from saved local artifacts, without GT or a model."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261107_sar_adaptation'
PRED = RECORD / 'full_attempt1'
EVAL = RECORD / 'evaluate_attempt1'
REPORT = RECORD / '十二开发场景SAR执行报告.md'
PROTOCOL = ROOT / 'SAR可靠熵与SAM_固定单步因子协议_20261107.md'
MANIFEST = ROOT / 'sar_adaptation' / 'code_manifest.json'
JOBS = RECORD / 'jobs'
BRANCHES = ('source', 'zero_update', 'adam_half', 'sgd_entropy', 'reliable_entropy', 'sam_entropy', 'sar')
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00', 'scene0030_00', 'scene0046_00',
          'scene0050_00', 'scene0063_00', 'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
REFS = (('vs_source', 0), ('vs_zero_update', 1), ('vs_adam_half', 2), ('vs_sgd_entropy', 3),
        ('vs_reliable_entropy', 4), ('vs_sam_entropy', 5))
ZH = ('冰箱', '书桌', '窗帘', '书架', '床', '桌子', '窗户', '柜子', '门', '椅子', '地板', '墙',
      '垃圾桶', '天花板', '门框', '物体', '架子', '水槽', '画', '背包', '沙发', '箱子', '枕头', '暖气片',
      '镜子', '白板', '灯', '马桶', '书', '显示器', '毛巾', '电视', '衣服', '咖啡桌', '办公椅', '床头柜',
      '包', '抽屉柜', '卫生纸', '回收桶', '厨房橱柜', '浴缸', '电话', '植物', '凳子', '键盘', '鞋', '夹克',
      '浴帘', '扶手椅', '微波炉', '电脑主机', '浴室洗手台柜', '厨房台面', '淋浴墙', '擦手纸分配器', '文件柜')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def close(a, b, label):
    if a is None or b is None:
        require(a is None and b is None, label + ' null mismatch')
    else:
        require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8), label + ' mismatch')


def metrics(cm):
    tp = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    union = target + cm.sum(axis=0) - tp
    iou = np.divide(100 * tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    present = target > 0
    def present_mean(start, end):
        part = present[start:end]
        return float(iou[start:end][part].mean()) if part.any() else None
    return dict(intersection=tp, target=target, union=union, iou=iou, base_iou=base, novel_iou=novel,
                hm=2 * base * novel / (base + novel) if base + novel else 0., mean_iou=float(iou.mean()),
                accuracy=float(100 * tp.sum() / cm.sum()) if cm.sum() else None,
                present_target_base_iou=present_mean(0, 12), present_target_novel_iou=present_mean(12, 57),
                present_target_mean_iou=present_mean(0, 57), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), evaluated_points=int(cm.sum()),
                correct_points=int(tp.sum()))


def verify_metrics(cm, stored, label):
    value = metrics(cm)
    for key in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy', 'present_target_base_iou',
                'present_target_novel_iou', 'present_target_mean_iou'):
        close(value[key], stored[key], label + ' ' + key)
    for key in ('intersection', 'target', 'union', 'iou'):
        require(np.allclose(value[key], stored[key], rtol=0, atol=1e-8), label + ' ' + key)
    for key in ('present_target_classes', 'zero_union_classes', 'evaluated_points', 'correct_points'):
        require(value[key] == stored[key], label + ' ' + key)
    return value


def fmt(value, places=6):
    return '无有效点' if value is None else f'{value:.{places}f}'


def main():
    require(not REPORT.exists(), '报告已存在，为避免覆盖而停止')
    ps = load(PRED / 'prediction_seal.json')
    es = load(EVAL / 'evaluation_seal.json')
    pred_summary = load(PRED / 'summary.json')
    eval_summary = load(EVAL / 'summary.json')
    result = load(EVAL / 'evaluation.json')
    cost = load(PRED / 'cost.json')
    manifest = load(MANIFEST)
    job = load(JOBS / 'full_attempt1.json')
    launch = load(JOBS / 'full_attempt1.launch.json')
    scenes = result['scenes']
    require(tuple(scenes) == SCENES and tuple(ps['branches']) == tuple(result['branches']) == BRANCHES,
            'scene or branch inventory')
    require(ps['schema_version'] == 1 and ps['status'] == 'sealed' and ps['mode'] == 'full'
            and es['schema_version'] == 1 and es['status'] == 'sealed', 'seal status')
    require(len(ps['files']) == 75, 'prediction seal member count')
    expected_missing = {f'probabilities_{scene}.npz' for scene in SCENES}
    missing, verified = set(), 0
    for name, digest in ps['files'].items():
        require(Path(name).name == name, 'unsafe prediction member path')
        path = PRED / name
        if path.is_file():
            require(not path.is_symlink() and sha(path) == digest, 'prediction hash ' + name)
            verified += 1
        else:
            missing.add(name)
    require(verified == 63 and missing == expected_missing, 'local/missing prediction member inventory')
    require(set(es['files']) == {'evaluation.json', 'confusion.npz'}, 'evaluation seal member inventory')
    for name, digest in es['files'].items():
        require(sha(EVAL / name) == digest, 'evaluation hash ' + name)
    phash, ehash = sha(PRED / 'prediction_seal.json'), sha(EVAL / 'evaluation_seal.json')
    require(phash == pred_summary['prediction_seal_sha256'] == eval_summary['prediction_seal_sha256']
            == es['prediction_seal_sha256'] == result['prediction_seal_sha256'], 'prediction seal linkage')
    require(ehash == eval_summary['evaluation_seal_sha256'], 'evaluation seal linkage')
    require(sha(PRED / 'summary.json') == es['prediction_summary_sha256'] == result['prediction_summary_sha256'],
            'prediction summary linkage')
    require(ps['inputs'] == es['prediction_inputs'] == result['prediction_inputs'], 'input identity linkage')
    require(sha(PROTOCOL) == manifest['protocol_sha256'] == ps['inputs']['protocol'], 'protocol linkage')
    require(sha(MANIFEST) == launch['manifest_sha256'], 'manifest linkage')
    for name in ('worker', 'operators'):
        path = ROOT / 'sar_adaptation' / ('run_scene.py' if name == 'worker' else 'operators.py')
        require(sha(path) == manifest[name + '_sha256'] == ps['inputs'][name], name + ' source linkage')
    require(sha(ROOT / 'sar_adaptation' / 'evaluate.py') == manifest['evaluator_sha256']
            == es['evaluator_sha256'], 'evaluator linkage')
    require(pred_summary['status'] == eval_summary['status'] == job['status'] == 'completed'
            and pred_summary['completed'] is True and eval_summary['completed'] is True and job['returncode'] == 0,
            'recorded completion')
    require(pred_summary['scene_count'] == 12 and pred_summary['engineering_passed'] is True
            and pred_summary['requested_nonzero_steps'] == pred_summary['fit_count'] == 60
            and pred_summary['zero_lr_step_count'] == 12 and pred_summary['skipped_branches'] == [],
            'recorded step inventory')
    require(pred_summary['query_labels_read'] is False and pred_summary['evaluation_performed'] is False
            and eval_summary['query_labels_read'] is True and eval_summary['evaluation_performed'] is True
            and result['predictions_fully_sealed_before_target_read'] is True
            and result['labels_used_only_for_evaluation'] is True, 'label boundary records')
    require(result['historical_validation_exposure'] is True and result['formal_eligible'] is False
            and result['zero_union_policy'] == 'zero_iou_in_all_class_macro', 'evaluation scope')
    require(len(result['class_names']) == len(ZH) == 57, 'class inventory')
    with np.load(EVAL / 'confusion.npz', allow_pickle=False) as data:
        require(set(data.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'confusion fields')
        per, total = data['scene_confusion'], data['confusion']
        require(tuple(data['branches']) == BRANCHES and tuple(data['scenes']) == SCENES, 'confusion order')
    require(per.shape == (12, 7, 57, 57) and total.shape == (7, 57, 57)
            and per.dtype.kind in 'iu' and total.dtype.kind in 'iu' and np.all(per >= 0), 'confusion schema')
    require(np.array_equal(per.sum(axis=0), total) and np.all(per.sum(axis=3) == per.sum(axis=3)[:, :1, :]),
            'confusion aggregation/target axis')
    require(np.array_equal(per[:, 0], per[:, 1]), 'source/zero confusion mismatch')
    aggregate = [verify_metrics(total[i], result['aggregate'][branch]['metrics'], branch)
                 for i, branch in enumerate(BRANCHES)]
    room = []
    leave = []
    checks, mask_info, actual_changed, sample_max = [], [], {key: 0 for key, _ in REFS}, 0.
    for i, entry in enumerate(ps['scene_predictions']):
        scene, n = entry['scene'], entry['points']
        require(scene == SCENES[i], 'prediction scene order')
        require(set(entry['paths']) == set(entry['sha256']) ==
                {'prediction', 'probability', 'sample', 'adaptation_state', 'masks', 'checks'}, 'scene files')
        for kind, name in entry['paths'].items():
            require(ps['files'][name] == entry['sha256'][kind], scene + ' member binding')
        with np.load(PRED / entry['paths']['prediction'], allow_pickle=False) as data:
            pred, ids = data['pred'], data['point_id']
            require(data['scene'].item() == scene and tuple(data['branches']) == BRANCHES
                    and pred.dtype == np.uint8 and pred.shape == (7, n) and np.all(pred < 57)
                    and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)),
                    scene + ' prediction axis')
            require(np.array_equal(pred[0], pred[1]), scene + ' source/zero labels')
            with np.load(PRED / entry['paths']['sample'], allow_pickle=False) as sample:
                points, p = sample['point_id'], sample['prob']
                require(sample['scene'].item() == scene and tuple(sample['branches']) == BRANCHES
                        and p.shape == (7, min(16, n), 57) and np.array_equal(points, ids[:min(16, n)])
                        and np.isfinite(p).all() and np.array_equal(p.argmax(axis=2), pred[:, points]),
                        scene + ' sample schema/labels')
                sample_max = max(sample_max, float(np.max(np.abs(p[0] - p[1]))))
            for key, ref in REFS:
                t = result['per_scene'][scene]['branches']['sar']['comparisons'][key]['transition']
                changed = int(np.count_nonzero(pred[6] != pred[ref]))
                require(changed == t['changed_all_points'], scene + ' changed ' + key)
                require(t['corrected'] - t['damaged'] == t['net_corrected']
                        == int(np.trace(per[i, 6]) - np.trace(per[i, ref])), scene + ' net ' + key)
                require(t['novel_to_base'] - t['base_to_novel']
                        == int(per[i, 6, :, :12].sum() - per[i, ref, :, :12].sum()), scene + ' direction ' + key)
                actual_changed[key] += changed
        check = load(PRED / entry['paths']['checks'])
        checks.append(check)
        with np.load(PRED / entry['paths']['masks'], allow_pickle=False) as data:
            require(set(data.files) == {'scene', 'fragment_offsets', 'm1', 'm2', 'm2_available'}, scene + ' masks')
            offsets, m1, m2, available = data['fragment_offsets'], data['m1'], data['m2'], data['m2_available']
            require(data['scene'].item() == scene and offsets.dtype == np.int64 and offsets.ndim == 1
                    and len(offsets) >= 2 and offsets[0] == 0 and np.all(np.diff(offsets) > 0)
                    and m1.dtype == m2.dtype == np.bool_ and m1.shape == m2.shape == (int(offsets[-1]),)
                    and available.dtype == np.bool_ and available.shape == () and not np.any(m2 & ~m1)
                    and (bool(available) or not np.any(m2)), scene + ' mask schema')
            count1, count2, av = int(m1.sum()), int(m2.sum()), bool(available)
            require(check['selected_visits']['first'] == count1 and
                    check['selected_visits']['second'] == (count2 if av else None), scene + ' mask counts')
            mask_info.append(dict(visits=len(m1), first=count1, second=count2 if av else None, available=av,
                                  fragments=len(offsets)-1))
        room.append([verify_metrics(per[i, j], result['per_scene'][scene]['branches'][branch]['metrics'],
                                    scene + ' ' + branch) for j, branch in enumerate(BRANCHES)])
        leave.append([metrics(total[j] - per[i, j]) for j in range(7)])
    require(len(checks) == len(cost['scenes']) == 12, 'scene diagnostics inventory')
    comps = result['aggregate']['sar']['comparisons']
    for key, ref in REFS:
        comp = comps[key]
        require(comp['reference_branch'] == BRANCHES[ref], key + ' reference')
        for field in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy'):
            close(aggregate[6][field] - aggregate[ref][field], comp['delta_pp'][field], key + ' ' + field)
        t = comp['transition']
        require(actual_changed[key] == t['changed_all_points'], key + ' changed sum')
        for field in t:
            require(sum(result['per_scene'][s]['branches']['sar']['comparisons'][key]['transition'][field]
                        for s in scenes) == t[field], key + ' transition sum ' + field)
        require(t['net_corrected'] == int(np.trace(total[6]) - np.trace(total[ref])), key + ' net')
    require((cost['theoretical_forward_passes_per_scene'], cost['theoretical_backward_passes_per_scene']) == (17, 8),
            'theoretical forward/backward counts')
    fragments, recorded_forward, recorded_backward = 0, 0, 0
    for scene, item, mi in zip(SCENES, cost['scenes'], mask_info):
        require(item['scene'] == scene, 'cost scene order')
        f = item.get('reference_forward_fragment_calls')
        require(type(f) is int and f == mi['fragments'], scene + ' fragment count')
        fragments += f
        forward = f + item['source_reliable_stat']['forward_calls']
        backward = 0
        for branch in BRANCHES[1:]:
            c = item[branch]
            require(c.get('update_steps') == 1, scene + ' optimizer step ' + branch)
            forward += c['first_gradient']['forward_calls'] + c['evaluation_pass']['forward_calls']
            backward += c['first_gradient']['backward_calls']
            if branch in ('sam_entropy', 'sar'):
                forward += c['second_gradient']['forward_calls']
                backward += c['second_gradient']['backward_calls']
            if branch == 'sar':
                forward += c['second_stat']['forward_calls']
        require(forward == 17 * f and backward == 8 * f, scene + ' observed fragment passes')
        recorded_forward += forward
        recorded_backward += backward
    evidence_missing = []
    flags = ('raw_axis_identity', 'inverse_none', 'constant_ignore_only', 'fragment_input_unchanged',
             'model_restored', 'rng_restored', 'backend_unchanged')
    flags_ok = 0
    parity = {'stat_source_vs_reference': [], 'zero_update_vs_reference': []}
    replays, norms, perturb, d1s, d2s = [], [], [], [], []
    for scene, check, info, item in zip(SCENES, checks, mask_info, cost['scenes']):
        if all(check.get(key) is True for key in flags) and check.get('query_labels_read') is False \
                and item.get('model_restored') is True and item.get('rng_restored') is True \
                and item.get('cleanup_errors') == []:
            flags_ok += 1
        else:
            evidence_missing.append(scene + ' 的状态恢复或输入检查字段缺失/未通过')
        for key in parity:
            value = check.get(key)
            if isinstance(value, dict) and isinstance(value.get('max_abs_diff'), (int, float)) \
                    and isinstance(value.get('argmax_different'), int):
                parity[key].append(value)
            else:
                evidence_missing.append(scene + ' 的 ' + key + ' 证据不足')
        selected = check.get('selected_mass', {})
        if isinstance(selected.get('D1'), (int, float)):
            d1s.append(float(selected['D1']))
        else:
            evidence_missing.append(scene + ' 的 D1 证据不足')
        if info['available'] and isinstance(selected.get('D2'), (int, float)):
            d2s.append(float(selected['D2']))
        else:
            evidence_missing.append(scene + ' 的 D2 二次统计证据不足')
        arms = check.get('branch_checks', {})
        for branch in BRANCHES[1:]:
            b = arms.get(branch, {})
            if b.get('optimizer_steps') != 1 or b.get('skipped') is not False:
                evidence_missing.append(scene + ' 的 ' + branch + ' 步数/跳过证据不足')
        for branch, field in (('reliable_entropy', 'first_replay'), ('sar', 'first_replay'), ('sar', 'second_replay')):
            r = arms.get(branch, {}).get(field)
            if isinstance(r, dict) and all(k in r for k in ('max_prob_diff', 'argmax_different', 'max_entropy_diff', 'mask_flips')):
                replays.append(r)
            else:
                evidence_missing.append(scene + ' 的 ' + branch + ' ' + field + ' 证据不足')
        sar = arms.get('sar', {})
        if isinstance(sar.get('grad_norm'), (int, float)):
            norms.append(float(sar['grad_norm']))
        if isinstance(sar.get('perturb'), dict) and isinstance(sar['perturb'].get('actual_perturb'), (int, float)):
            perturb.append(float(sar['perturb']['actual_perturb']))
    for key, values in parity.items():
        if len(values) != 12 or any(v['argmax_different'] != 0 or not math.isfinite(v['max_abs_diff'])
                                    or v['max_abs_diff'] > 1e-5 for v in values):
            evidence_missing.append(key + ' 完整门限证据不足或未通过')
    if len(replays) != 36 or any(not math.isfinite(x['max_prob_diff']) or x['max_prob_diff'] > 1e-5 for x in replays):
        evidence_missing.append('可靠筛选重放门限证据不足或未通过')
    if len(d1s) != 12 or len(d2s) != 12 or any(not (0 <= b <= a <= 1 + 1e-12) for a, b in zip(d1s, d2s)):
        evidence_missing.append('可靠质量 D1/D2 证据不足或数值不合法')
    if any(c.get('model_sha256_before') != c.get('model_sha256_after') != None for c in checks):
        evidence_missing.append('模型前后 SHA 不一致')
    source_sha = load(PRED / 'input_identity.json')['model_state_sha256']
    if any(c.get('model_sha256_before') != source_sha or c.get('model_sha256_after') != source_sha for c in checks):
        evidence_missing.append('模型恢复 SHA 与封存源身份不一致')
    main_delta = [aggregate[6][key] - aggregate[0][key] for key in ('base_iou', 'novel_iou', 'hm')]
    half_delta = aggregate[6]['hm'] - aggregate[2]['hm']
    positive = sum(value[6]['hm'] > value[0]['hm'] for value in room)
    loo_delta = [value[6]['hm'] - value[0]['hm'] for value in leave]
    pos_loo = sum(value > 0 for value in loo_delta)
    presence = result['target_present']
    lines = []
    def add(text=''):
        lines.append(text)
    add('# 十二开发场景 SAR 执行报告')
    add()
    add('## 一、问题与结论')
    add()
    add('本轮检验可靠熵筛选与 SAM 因子是否能改善点云测试时适配，并与同运行源模型、零更新、Adam 半学习率及单因子控制比较。')
    add()
    add(f"**固定 SAR 组合未达到目标，也未胜过半学习率控制。** 相对同运行 source，SAR 的 ΔBase/ΔNovel/ΔHM 分别为 {main_delta[0]:+.6f}/{main_delta[1]:+.6f}/{main_delta[2]:+.6f} 个百分点；相对 adam_half 的 ΔHM 为 {half_delta:+.6f}。逐房间 HM 有 {positive}/12 为正；有效点净纠正 {comps['vs_source']['transition']['net_corrected']:+,}。工程完成不等于方法成功，按已定结论停止此固定 SAR 配置，不扫描参数。")
    add()
    add('这 12 个场景已历史暴露，仅为单源种子开发评价，不是盲测、正式双源种子验证、312 场景全量验证或 42-crop 正式结果。正式目标是每源种子 HM 至少比 source 提高 0.5 个百分点且 Base 下降不超过 0.3 个百分点，本次开发增幅远未达到该门槛。')
    add()
    add('## 二、方法和评价口径')
    add()
    add('source 是第一工作完整双教师训练得到的最终学生模型，不是单教师或仅骨干；本轮由同运行独立冻结提取器生成，源种子为 20261106。七支依次为 source、zero_update、adam_half、sgd_entropy、reliable_entropy、sam_entropy、sar。SAR 用严格可靠熵门和 SAM 两阶段单步更新；仅适配归一化层 affine，模型处于 eval，BN 源统计不更新。该点云迁移不等同官方 SAR 的完整复现。')
    add()
    add('原预测运行记录为无查询标签；全部预测封存后，独立评价进程才读取真实标签。本报告只使用本地已保存的评价矩阵、预测标签、掩码、诊断和费用记录，不读取 GT 文件、不访问服务器、不启动 GPU 或模型。')
    add()
    add('下列百分数均从已保存的 57×57 混淆矩阵独立计算：先逐场景累加 cm，前 12 类为 Base、后 45 类为 Novel，各组固定类别分母，union=0 的类别 IoU 记 0；HM 是 Base 与 Novel 的调和平均。差值为百分点，先计算后取舍。')
    add(f"本组共 {presence['total_points']:,} 个原点，评价有效 {presence['evaluated_points']:,}、忽略 {presence['ignored_points']:,}；目标出现类覆盖 Base {presence['base_present_count']}/12、Novel {presence['novel_present_count']}/45。出现类平均仅为辅助指标，不替代固定分母主指标。")
    add()
    add('## 三、七支累计指标')
    add()
    add('| 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase | ΔNovel | ΔHM |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, branch in enumerate(BRANCHES):
        m = aggregate[i]
        add(f"| {branch} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['mean_iou']:.6f} | {fmt(m['accuracy'])} | {m['base_iou']-aggregate[0]['base_iou']:+.6f} | {m['novel_iou']-aggregate[0]['novel_iou']:+.6f} | {m['hm']-aggregate[0]['hm']:+.6f} |")
    add()
    add('| 分支 | 目标出现 Base IoU | 目标出现 Novel IoU | 全部目标出现类 IoU | 有效点数 | 正确点数 |')
    add('|---|---:|---:|---:|---:|---:|')
    for branch, m in zip(BRANCHES, aggregate):
        add(f"| {branch} | {fmt(m['present_target_base_iou'])} | {fmt(m['present_target_novel_iou'])} | {fmt(m['present_target_mean_iou'])} | {m['evaluated_points']:,} | {m['correct_points']:,} |")
    add()
    add('## 四、同运行逐点纠损')
    add()
    add('改变数可由本地七支标签逐点核对；纠正与损伤的配对计数来自封存评价记录，不能从两个普通 cm 分别重建。本次已用 cm 对角线差复核净纠正，并核对逐场景求和。全部原点改变包含忽略点，其他纠损只针对有效点。')
    add()
    add('| SAR 对照 | 全部点改变 | 有效点改变 | 纠正 | 损伤 | 净纠正 | Novel→Base | Base→Novel |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for key, _ in REFS:
        t = comps[key]['transition']
        add(f"| {key[3:]} | {t['changed_all_points']:,} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} | {t['novel_to_base']:,} | {t['base_to_novel']:,} |")
    add()
    add('## 五、逐场景七支指标')
    add()
    add('各房间独立使用固定 57 类分母、union=0 记 0；不能平均房间 HM 替代累计 cm 的 HM。')
    add()
    add('| 场景 | 分支 | Base | Novel | HM | mIoU | 准确率 | ΔHM 对 source |')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    for scene, row in zip(scenes, room):
        for branch, m in zip(BRANCHES, row):
            add(f"| {scene} | {branch} | {m['base_iou']:.3f} | {m['novel_iou']:.3f} | {m['hm']:.3f} | {m['mean_iou']:.3f} | {fmt(m['accuracy'], 3)} | {m['hm']-row[0]['hm']:+.3f} |")
    add()
    add('SAR 相对 source 的逐房间纠损如下，净纠正已用对应 cm 对角线差核对。')
    add()
    add('| 场景 | ΔBase | ΔNovel | ΔHM | 纠正 | 损伤 | 净纠正 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for scene, row in zip(scenes, room):
        t = result['per_scene'][scene]['branches']['sar']['comparisons']['vs_source']['transition']
        add(f"| {scene} | {row[6]['base_iou']-row[0]['base_iou']:+.3f} | {row[6]['novel_iou']-row[0]['novel_iou']:+.3f} | {row[6]['hm']-row[0]['hm']:+.3f} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} |")
    add()
    add('## 六、逐类累计 IoU')
    add()
    add('每列均由对应累计 cm 计算。目标点为 0 不代表没有误预测；类别索引遵循固定 57 类 base-first 顺序，原标签是连续类别索引而非 NYU ID。')
    add()
    add('| 索引 | 组 | 类别 | 目标点 | source | zero | half | SGD | reliable | SAM | SAR | SAR−source |')
    add('|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, name in enumerate(result['class_names']):
        add(f"| {i} | {'Base' if i < 12 else 'Novel'} | {ZH[i]}（{name}） | {aggregate[0]['target'][i]:,} | "
            + ' | '.join(f"{m['iou'][i]:.3f}" for m in aggregate)
            + f" | {aggregate[6]['iou'][i]-aggregate[0]['iou'][i]:+.3f} |")
    add()
    add('## 七、逐次去一房间复算')
    add()
    add('逐行从每支累计 cm 中减去同一房间 cm，再对剩余 11 个房间重算。此结果仅是同一批已保存预测的描述性敏感性分析，不是新 GT 评测、重训练、选参或独立验证。')
    add()
    add('| 去掉场景 | 分支 | Base | Novel | HM | ΔHM 对 source |')
    add('|---|---|---:|---:|---:|---:|')
    for scene, row in zip(scenes, leave):
        for branch, m in zip(BRANCHES, row):
            add(f"| {scene} | {branch} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['hm']-row[0]['hm']:+.6f} |")
    lo, hi = int(np.argmin(loo_delta)), int(np.argmax(loo_delta))
    add()
    add(f'去一房间后 SAR 相对 source 的累计 ΔHM 为正 {pos_loo}/12 次，范围 {loo_delta[lo]:+.6f}（去掉 {scenes[lo]}）至 {loo_delta[hi]:+.6f}（去掉 {scenes[hi]}）；不是单个房间的因果贡献。')
    add()
    add('## 八、掩码、重放与恢复')
    add()
    add(f"- 预测 summary 记录请求/实际非零更新 {pred_summary['requested_nonzero_steps']}/{pred_summary['fit_count']}，零学习率 {pred_summary['zero_lr_step_count']}，跳过 {len(pred_summary['skipped_branches'])}；逐场景费用中的 72 次分支 step 均有记录。")
    add(f"- 本地 12 个掩码文件均做了 SHA 核验和结构检查，共 {sum(x['visits'] for x in mask_info):,} 次片段访问，第一次筛选通过 {sum(x['first'] for x in mask_info):,} 次，第二次筛选通过 {sum(x['second'] or 0 for x in mask_info):,} 次；第二次统计可用 {sum(x['available'] for x in mask_info)}/12，m2 均为 m1 子集。访问计数不是去重原点数，也不等于访问权重质量。")
    if len(d1s) == len(d2s) == 12:
        add(f"- 封存 checks 记录全场景可靠访问质量 D1 范围 {min(d1s):.6f}～{max(d1s):.6f}、D2 范围 {min(d2s):.6f}～{max(d2s):.6f}。本地掩码不含完整访问索引/visit 权重，故无法仅凭掩码独立重算 D1/D2，数值及归一化属于原运行记录。")
    else:
        add('- D1/D2 记录不全，证据不足，不能汇报完整范围。')
    for key, title in (('stat_source_vs_reference', '首次统计/source'), ('zero_update_vs_reference', 'zero/source')):
        values = parity[key]
        if len(values) == 12:
            add(f"- {title}：原运行记录 {len(values)}/12 场景，最大概率差 {max(x['max_abs_diff'] for x in values):.9g}，argmax 差总计 {sum(x['argmax_different'] for x in values):,}；本地完整标签 source/zero 逐点一致，前 16 点样本最大概率差 {sample_max:.9g}。")
        else:
            add(f'- {title}：证据不足。')
    if len(replays) == 36:
        add(f"- 可靠单臂第一次、SAR 第一次和第二次共 36 条重放记录：最大概率差 {max(x['max_prob_diff'] for x in replays):.9g}，最大熵差 {max(x['max_entropy_diff'] for x in replays):.9g}，argmax 差总计 {sum(x['argmax_different'] for x in replays):,}，筛选门翻转总计 {sum(x['mask_flips'] for x in replays):,}。翻转按协议仅作诊断，不作为额外硬门槛。")
    else:
        add(f'- 重放记录仅核到 {len(replays)}/36 条，证据不足。')
    if len(norms) == 12 and len(perturb) == 12:
        add(f'- SAR 梯度范数范围 {min(norms):.6f}～{max(norms):.6f}，记录的扰动范数范围 {min(perturb):.9f}～{max(perturb):.9f}；这些都是原运行诊断，不是本次执行。')
    else:
        add('- SAR 梯度或扰动记录不全，证据不足。')
    add(f'- 模型/RNG/backend 和输入身份等恢复检查与费用清理记录完整通过 {flags_ok}/12 场景；记录的模型前后 SHA 与源状态绑定情况见核验结果。')
    if evidence_missing:
        add('- 证据不足或未通过：' + '；'.join(evidence_missing) + '。')
    else:
        add('- 对本地已保存的恢复、强 parity、可靠质量和重放摘要未发现记录缺失或超出原协议门限。完整概率不在本地，不能据此独立重新计算全概率 parity、完整重放或真实损失。')
    add()
    add('## 九、费用与封存范围')
    add()
    add(f"- 全七支开发运行记录耗时 {pred_summary['elapsed_seconds']:.3f} 秒，外层任务记录 {job['elapsed_seconds']:.3f} 秒；评价内部 {result['elapsed_seconds']:.3f} 秒、评价 summary 端到端 {eval_summary['elapsed_seconds']:.3f} 秒，两组分别是不同计时范围，不可简单相加。")
    add(f'- 12 场景共 {fragments:,} 个源分片；费用记录累计 {recorded_forward:,} 次分片前向、{recorded_backward:,} 次分片反向。无跳过时协议理论为每场景 17F/8B 的七支消融；单条 SAR 不含独立工程 source 核验为 5F/2B，若保留独立 source 核验为 6F/2B。前向次数不等于实测部署延迟倍数。')
    add(f"- GPU 峰值 allocated {cost['peak_allocated_bytes']:,} B（{cost['peak_allocated_bytes']/2**30:.2f} GiB），reserved {cost['peak_reserved_bytes']:,} B（{cost['peak_reserved_bytes']/2**30:.2f} GiB）；两者不可相加。费用为原运行记录，本次未使用 GPU。")
    add(f'- prediction seal 总 75 项，本地 **63/63** 个已下载成员 SHA 核同；12 个完整概率文件未下载、未在本地核 SHA，不据其封存清单声称本地已核。evaluation seal 的 **2/2** 文件 SHA 核同；预测和评价 seal、summary、协议、输入身份及 manifest 链接核同。')
    add(f'- 预测 seal SHA256：`{phash}`；评价 seal SHA256：`{ehash}`。')
    add('- 七支逐场景 cm 之和等于累计 cm；累计及逐场景全部 57 类交集、目标数、并集、IoU、Base/Novel/HM、mIoU、准确率和目标出现类辅助指标与封存评价一致。逐类与去一房间值均使用已保存 cm 重新计算。')
    add()
    add('本地复算命令：`python -I -B sar_adaptation/make_report.py`。该命令只读取上述本地保存产物；报告已存在时为避免覆盖会退出。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('prediction local 63/63; 12 remote probability files not checked; evaluation 2/2')
    print('HM: ' + ', '.join(f"{branch}={aggregate[i]['hm']:.6f}" for i, branch in enumerate(BRANCHES)))
    print(f"SAR vs source ΔB/N/H={main_delta[0]:+.6f}/{main_delta[1]:+.6f}/{main_delta[2]:+.6f}; "
          f"vs half ΔHM={half_delta:+.6f}; rooms={positive}/12; leave-one positive={pos_loo}/12")
    print(f"replay records={len(replays)}/36; recovery flags={flags_ok}/12; evidence warnings={len(evidence_missing)}")
    print('report: ' + str(REPORT))


if __name__ == '__main__':
    main()
