#!/usr/bin/env python3
"""Recompute the two fixed full-validation runs from local sealed results."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_score_full'
EVAL_FETCH = RECORD / 'evaluate_attempt1_fetch1'
EVAL = EVAL_FETCH / 'artifacts'
REPORT = RECORD / '完整312双推理种子固定判别执行报告.md'
SEEDS = (20261106, 20261107)
FETCH = {seed: RECORD / ('full_seed%s_attempt1_fetch1' % seed) for seed in SEEDS}
PRED_SHA = {
    20261106: '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12',
    20261107: '1aaab72622c922823c25c70fe495d43969dea94a95df9151cd6cba949bc75339',
}
EVAL_SHA = '9d179d3f442cb7c7764339ed6e85b0a640923185e08f963b8f183dccc101cc18'
SELECT_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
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
PARAMS = {
    'linear': {'lambda_rel': 0.01, 'temperature': 0.06221638386260307, 'alpha': 0.4},
    'random_linear': {'lambda_rel': 0.01, 'temperature': 0.06385877547138814, 'alpha': 0.4},
    'random_relu': {'lambda_rel': 0.01, 'temperature': 0.07846672632080011, 'alpha': 0.2},
}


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


def verify_members(directory, seal, expected):
    files = seal['files']
    need(set(files) == expected, 'sealed inventory mismatch: ' + str(directory))
    for name, digest in files.items():
        need(Path(name).name == name and isinstance(digest, str) and len(digest) == 64,
             'invalid seal member: ' + name)
        path = directory / name
        need(path.is_file() and not path.is_symlink() and sha(path) == digest,
             'sealed member missing or SHA mismatch: ' + str(path))
    return len(files)


def metrics(cm):
    target, intersection = cm.sum(axis=1), np.diag(cm)
    union = target + cm.sum(axis=0) - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    points = int(target.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0.),
                mean_iou=100 * float(iou.mean()),
                accuracy=100 * int(intersection.sum()) / points if points else None,
                target=target, intersection=intersection, union=union, iou=100 * iou)


def compare_metrics(actual, reference, label):
    error = 0.
    for key in METRICS:
        if actual[key] is None:
            need(reference[key] is None, label + ' empty ' + key)
        else:
            delta = abs(actual[key] - reference[key])
            need(np.isfinite(delta) and delta <= 1e-9, label + ' ' + key)
            error = max(error, delta)
    return error


def full_matrices(evaluation, scenes):
    with np.load(EVAL / 'confusion.npz', allow_pickle=False) as z:
        need(set(z.files) == {'scene_confusion', 'confusion', 'seeds', 'scenes', 'branches'}, 'CM inventory')
        cm, total = z['scene_confusion'], z['confusion']
        need(cm.dtype == total.dtype == np.int64 and cm.shape == (2, 312, 5, 57, 57)
             and total.shape == (2, 5, 57, 57) and np.all(cm >= 0)
             and np.array_equal(cm.sum(axis=1), total)
             and tuple(z['seeds']) == SEEDS and tuple(z['scenes']) == scenes
             and tuple(z['branches']) == BRANCHES, 'CM shape or sum')
        cm, total = cm.copy(), total.copy()
    need(evaluation['scenes'] == list(scenes) and evaluation['branches'] == list(BRANCHES)
         and evaluation['inference_rng_seeds'] == list(SEEDS)
         and len(evaluation['class_names']) == len(evaluation['raw_class_ids']) == len(CLASS_ZH) == 57
         and evaluation['zero_union_policy'] == 'zero_iou_in_all_class_macro', 'evaluation axes')
    need(np.array_equal(total[0, 0].sum(axis=1), total[1, 0].sum(axis=1)), 'seed target count identity')
    result, max_error = {}, 0.
    for si, seed in enumerate(SEEDS):
        run = evaluation['runs'][str(seed)]
        need(all(np.array_equal(total[si, i].sum(axis=1), total[si, 0].sum(axis=1)) for i in range(5)),
             'branch target counts')
        aggregate = {b: metrics(total[si, i]) for i, b in enumerate(BRANCHES)}
        rooms = {s: {b: metrics(cm[si, j, i]) for i, b in enumerate(BRANCHES)}
                 for j, s in enumerate(scenes)}
        loo = {s: {b: metrics(total[si, i] - cm[si, j, i]) for i, b in enumerate(BRANCHES)}
               for j, s in enumerate(scenes)}
        for scene in (None,) + scenes:
            computed = aggregate if scene is None else rooms[scene]
            reference = run['aggregate'] if scene is None else run['per_scene'][scene]['branches']
            for b in BRANCHES:
                actual, saved = computed[b], reference[b]['metrics']
                label = str(seed) + ' ' + str(scene) + ' ' + b
                max_error = max(max_error, compare_metrics(actual, saved, label))
                for key in ('target', 'union', 'intersection'):
                    need(np.array_equal(actual[key], saved[key]), label + ' ' + key)
                need(np.allclose(actual['iou'], saved['iou'], rtol=0, atol=1e-9), label + ' iou')
        for scene in scenes:
            for b in BRANCHES:
                reference = run['leave_one_scene'][scene][b]
                actual = loo[scene][b]
                max_error = max(max_error, compare_metrics(actual, reference['metrics'], 'LOO ' + str(seed) + scene + b))
                for key in METRICS:
                    expected = actual[key] - loo[scene]['source'][key] if actual[key] is not None else None
                    found = reference['delta_pp_vs_source'][key]
                    need((expected is None and found is None) or
                         (expected is not None and found is not None and abs(expected-found) <= 1e-9), 'LOO delta')
        result[seed] = dict(aggregate=aggregate, rooms=rooms, loo=loo)
    means = {b: {k: sum(result[seed]['aggregate'][b][k] for seed in SEEDS)/len(SEEDS)
                 for k in METRICS} for b in BRANCHES}
    for b in BRANCHES:
        max_error = max(max_error, compare_metrics(means[b], evaluation['mean_across_inference_rng_seeds'][b],
                                                   'seed mean ' + b))
    return total, result, means, max_error


def generate():
    need(not REPORT.exists(), 'report already exists; refusing overwrite')
    plan = load(RECORD / 'scene_plan.json')
    rows = plan['scenes']
    scenes = tuple(row['scene'] for row in rows)
    need(len(scenes) == 312 and len(set(scenes)) == 312 and list(scenes) == sorted(scenes), 'plan scenes')
    es = load(EVAL / 'evaluation_seal.json')
    need(sha(EVAL / 'evaluation_seal.json') == EVAL_SHA and es['schema_version'] == 1
         and es['status'] == 'sealed' and es['stage'] == 'score_full_inference_rng2', 'evaluation seal')
    need(es['prediction_seal_sha256'] == {str(s): PRED_SHA[s] for s in SEEDS}
         and es['selection_seal_sha256'] == SELECT_SHA, 'evaluation seal linkage')
    eval_count = verify_members(EVAL, es, {'evaluation.json', 'confusion.npz'})
    evaluation = load(EVAL / 'evaluation.json')
    eval_summary = load(EVAL / 'summary.json')
    download_eval = load(EVAL_FETCH / 'download.json')
    need(eval_summary['status'] == 'completed' and eval_summary['completed'] is True
         and eval_summary['query_labels_read'] is True and eval_summary['evaluation_seal_sha256'] == EVAL_SHA
         and download_eval['seal_sha256'] == EVAL_SHA and download_eval['sealed_members_verified'] == 2,
         'evaluation summary or download metadata')
    need(evaluation['training_model_count'] == evaluation['support_registration_count'] == 1
         and evaluation['historical_validation_exposure'] is True and evaluation['blind_test'] is False
         and evaluation['historically_locked_rooms_in_full'] == []
         and evaluation['full_probability_saved'] is False
         and evaluation['full_probability_independently_verifiable'] is False, 'evaluation scope')
    need({v: {k: evaluation['selection']['variants'][v][k] for k in ('lambda_rel', 'temperature', 'alpha')}
          for v in VARIANTS} == PARAMS, 'fixed parameters')
    summaries, costs, counts = {}, {}, {}
    expected_files = {'cost.json', 'input_identity.json', 'runtime.json'}
    expected_files |= {prefix + scene + suffix for scene in scenes for prefix, suffix in (
        ('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json'))}
    for seed in SEEDS:
        directory = FETCH[seed] / 'artifacts'
        seal = load(directory / 'prediction_seal.json')
        summary = load(directory / 'summary.json')
        cost = load(directory / 'cost.json')
        identity = load(directory / 'input_identity.json')
        download = load(FETCH[seed] / 'download.json')
        need(sha(directory / 'prediction_seal.json') == PRED_SHA[seed]
             and seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == 'full'
             and seal['seed'] == seed and seal['inputs'] == es['prediction_inputs']
             and seal['no_full_probability_saved'] is True and tuple(seal['branches']) == BRANCHES
             and tuple(row['scene'] for row in seal['scene_predictions']) == scenes, 'prediction seal')
        counts[seed] = verify_members(directory, seal, expected_files)
        need(counts[seed] == 939 and download['seal_sha256'] == PRED_SHA[seed]
             and download['sealed_members_verified'] == 939 and download['probability_arrays_saved'] is False,
             'prediction member count or download record')
        need(summary['status'] == 'completed' and summary['completed'] is True and summary['seed'] == seed
             and summary['scene_count'] == 312 and summary['prediction_seal_sha256'] == PRED_SHA[seed]
             and summary['query_labels_read'] is False and summary['source_model_forward_executed'] is True
             and sha(directory / 'summary.json') == es['prediction_summary_sha256'][str(seed)], 'prediction summary')
        need(identity['inputs'] == seal['inputs'] and identity['inference_seed'] == seed
             and identity['source_model_saw_support'] is True
             and identity['support_point_labels_read'] is False
             and identity['support_registration_metadata_read'] is True
             and identity['shared_source_extraction_for_all_branches'] is True, 'prediction input identity')
        need(len(cost['scenes']) == 312 and tuple(row['scene'] for row in cost['scenes']) == scenes
             and cost['fit_count'] == cost['closed_form_solve_count'] == cost['temperature_fit_count'] ==
             cost['source_model_update_count'] == 0 and cost['source_model_forward_executed'] is True,
             'prediction cost metadata')
        need(tuple(row['points'] for row in seal['scene_predictions']) == tuple(row['points'] for row in rows),
             'scene point count identity')
        summaries[seed], costs[seed] = summary, cost
    need(eval_count == 2 and evaluation['prediction_inputs'] == es['prediction_inputs']
         and evaluation['prediction_seal_sha256'] == es['prediction_seal_sha256'], 'evaluation linkage')
    total, results, means, max_error = full_matrices(evaluation, scenes)
    totals = sum(row['points'] for row in rows)
    need(totals == 49540568, 'total points')
    for si, seed in enumerate(SEEDS):
        coverage = evaluation['runs'][str(seed)]['target_present']
        target = total[si, 0].sum(axis=1)
        need((coverage['total_points'], coverage['evaluated_points'], coverage['ignored_points'],
              coverage['base_present_count'], coverage['novel_present_count']) ==
             (totals, int(target.sum()), totals-int(target.sum()), int(np.count_nonzero(target[:12])),
              int(np.count_nonzero(target[12:]))), 'target coverage')
        need(int(target.sum()) == 39214245, 'valid point count')
    locked = plan['historically_locked_physical_rooms']
    physical = {row['physical_room'] for row in rows}
    need(len(locked) == 7 and len(set(locked)) == 7
         and sorted(set(locked) & physical) == plan['historically_locked_rooms_in_full'] == []
         and all(row['scene'][:9] == row['physical_room'] for row in rows), 'locked rooms')
    comparisons = [('linear', 'vs_source', 'source'), ('random_linear', 'vs_source', 'source'),
                   ('random_relu', 'vs_source', 'source'), ('random_relu', 'vs_zero_update', 'zero_update'),
                   ('random_relu', 'vs_linear', 'linear'), ('random_relu', 'vs_random_linear', 'random_linear')]
    transitions = {}
    for si, seed in enumerate(SEEDS):
        run = evaluation['runs'][str(seed)]
        for branch, comp, ref in comparisons:
            changes = run['aggregate'][branch]['comparisons'][comp]['transition']
            for field, value in changes.items():
                need(sum(run['per_scene'][scene]['branches'][branch]['comparisons'][comp]['transition'][field]
                         for scene in scenes) == value, 'transition scene sum')
            net = int(np.trace(total[si, BRANCHES.index(branch)]) - np.trace(total[si, BRANCHES.index(ref)]))
            need(changes['corrected'] - changes['damaged'] == changes['net_corrected'] == net,
                 'transition net versus saved CM')
            transitions[(seed, branch, ref)] = changes
    lines = []
    add = lines.append
    add('# 完整312双推理种子固定判别执行报告')
    add('')
    add('## 一、结论和边界')
    add('')
    add('完整官方验证范围的 312 个场景，在两个固定推理 RNG 下均完成五分支预测和后置评价。'
        '原主 random_relu 的两个结果相对 source 均通过 HM ≥ +0.5 pp、Base ≥ −0.3 pp 的源条件；'
        '但相对本轮最强固定同资源控制 linear 均不足 +0.3 pp，ReLU 额外贡献门未过。')
    add('两个 RNG 是同一个完整双教师 5-shot regis1 最终学生 checkpoint 和同一支持注册下的推理随机性，'
        '不是两个训练种子、两个模型或两个支持注册；不能据此宣称跨训练种子稳健。'
        '当前完整范围已有历史验证与开发曝光，不是盲测或正式研究成功。')
    add('按固定协议，源推理与原正式验证均为 0° 单增强，主要预处理和分片配方一致；'
        '本轮 source HM 两次均约 46.6，复现了历史正式约 46.6 的量级。'
        '42-crop 不是另一个增强配方，也不是每场景固定 42 个片段；历史训练后测试起点 RNG 未逐位恢复，'
        '因此不宣称本轮与历史逐字节或指标完全相同。')
    add('此次只读取本地保存结果计算 SHA 和矩阵算术，没有读取逐点 query GT、连接服务器、使用 GPU、'
        '加载模型、重新拟合、搜索或调整参数；原预测阶段确实执行源前向，原评价在双种子预测全部封存后读取过标签。')
    add('')
    add('## 二、范围、参数与封存')
    add('')
    add(f'312 是扫描场景数，场景 ID 对应 {len(physical)} 个物理房间，以下“逐房间/留一”表实际为逐扫描场景/留一场景，'
        '并非移除同一物理房间的全部扫描。计划记录与支持的 191 个物理房间重叠为空；'
        '源模型已见支持，注册元信息在原推理中被读取，支持 OOF 不代表源编码器未见支持。'
        '本次没有重新读取支持 bank 或独立证明其无重叠。')
    add('计划列出的 7 个历史锁定物理房间为 ' + '、'.join(locked)
        + '；与本次 312 场景的物理房间交集为 0，即本次没有纳入这 7 个房间，不能把它们说成已通过。')
    add(f'- 本地 SHA：推理 RNG {SEEDS[0]} 的 {counts[SEEDS[0]]}/939、{SEEDS[1]} 的 {counts[SEEDS[1]]}/939，'
        f'评价 {eval_count}/2，均与封存清单一致；seal 自身及跨阶段、预测 summary 摘要绑定一致。')
    for seed in SEEDS:
        add(f'- 推理 RNG {seed} 预测 seal：`{PRED_SHA[seed]}`。')
    add(f'- 评价 seal：`{EVAL_SHA}`；支持选择 seal 绑定为 `{SELECT_SHA}`，本次未重新核验该历史选择的成员。')
    add('- 每种子 939 成员为 312×（预测、前 16 点抽样、checks）加 3 个运行元数据；'
        '完整概率本来未落盘，不属于这 939 个成员。保存的概率字节摘要不能恢复概率，'
        '因此不能独立复核全量 source/zero 概率逐字节、归一性、全量 argmax 或正 α 的逐点行为。'
        'summary/run/progress 与下载记录不是这些封存成员；预测 summary 的摘要由评价 seal 绑定。')
    add('')
    add('| 固定分支 | λ_rel | 温度 T（完整精度） | α |')
    add('|---|---:|---:|---:|')
    for v in VARIANTS:
        p = PARAMS[v]
        add(f"| {v} | {p['lambda_rel']:g} | {p['temperature']!r} | {p['alpha']:g} |")
    add('source 为同次冻结双教师输出；zero_update 是 α=0 工程控制。两个种子及所有场景使用相同固定参数，'
        '未基于查询表现重新选参。')
    add('')
    add('## 三、累计结果与均值')
    add('')
    coverage = evaluation['runs'][str(SEEDS[0])]['target_present']
    add(f"每种子全部 {coverage['total_points']:,} 点，有效 {coverage['evaluated_points']:,} 点，"
        f"忽略 {coverage['ignored_points']:,} 点；目标出现 Base {coverage['base_present_count']}/12、"
        f"Novel {coverage['novel_present_count']}/45。累计 312 个 57×57 混淆矩阵后计算 Base/Novel 宏平均 IoU"
        '和 HM，固定 12+45 分母，union=0 的 IoU 记 0；不是房间 HM 的平均。')
    add(f'逐种子 312×5 场景、累计、留一场景及两种子均值的标量与保存评价一致，最大绝对差 {max_error:.3g}；'
        '累计及场景的逐类 target、intersection、union、IoU 也与保存评价一致。')
    add('')
    add('| 推理 RNG | 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase 对源 | ΔNovel 对源 | ΔHM 对源 | Δ准确率对源 | ΔHM 对 linear |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for seed in SEEDS:
        a = results[seed]['aggregate']; source = a['source']
        for branch in BRANCHES:
            m = a[branch]
            add(f"| {seed} | {branch} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
                f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['base_iou']-source['base_iou']:+.6f} | "
                f"{m['novel_iou']-source['novel_iou']:+.6f} | {m['hm']-source['hm']:+.6f} | "
                f"{m['accuracy']-source['accuracy']:+.6f} | {m['hm']-a['linear']['hm']:+.6f} |")
    add('')
    add('| 两推理 RNG 算术均值 | Base | Novel | HM | mIoU | 准确率 | ΔHM 对源 | Δ准确率对源 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for b in BRANCHES:
        m, src = means[b], means['source']
        add(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
            f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['hm']-src['hm']:+.6f} | "
            f"{m['accuracy']-src['accuracy']:+.6f} |")
    add('均值是两个完整运行指标的简单算术平均，不是两次混淆矩阵合并后的指标或两个训练种子的统计置信结论。'
        '两个线性分支虽然均通过相对源 HM/Base 门，但两个种子的点准确率均下降且净正确数为负；见下方纠损。')
    add('')
    add('## 四、纠正、损伤与控制')
    add('')
    add('逐点纠正/损伤是封存评价在原 GT 评价时保存的配对统计；本次将 312 个场景的记录求和，'
        '并用已保存混淆矩阵对角线差核对净变化。单靠各分支边际混淆矩阵不能独立恢复纠正与损伤各自的数量。')
    add('')
    add('| 推理 RNG | 分支 | 对照 | 有效点预测改变 | 纠正 | 损伤 | 净正确变化 | 所有点预测改变（含忽略） |')
    add('|---|---|---|---:|---:|---:|---:|---:|')
    for seed in SEEDS:
        for branch, _, ref in comparisons:
            t = transitions[(seed, branch, ref)]
            add(f"| {seed} | {branch} | {ref} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | "
                f"{t['net_corrected']:+,} | {t['changed_all_points']:,} |")
    add('')
    add('## 五、运行费用与限制')
    add('')
    add(f"原双种子独立 CPU 评价 summary 耗时 {eval_summary['elapsed_seconds']:.6f} 秒。"
        '原运行每种子进行一次真实源模型提取并共享给五支；下列墙钟是五支联合执行，不是单独 source 或单臂端到端费用。')
    add('')
    add('| 推理 RNG | 五支 summary 墙钟（秒） | 封存前（秒） | 模型加载及哈希（秒） | 源 fragment 前向次数 | GPU allocated 峰值（字节） | GPU reserved 峰值（字节） |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for seed in SEEDS:
        c, s = costs[seed], summaries[seed]
        add(f"| {seed} | {s['elapsed_seconds']:.6f} | {c['elapsed_before_seal_seconds']:.6f} | "
            f"{c['model_load_and_hash_seconds']:.6f} | {c['source_forward_fragment_calls']:,} | "
            f"{c['peak_allocated_bytes']:,} | {c['peak_reserved_bytes']:,} |")
    add('')
    add('| 已保存分项，312 场景合计（秒） | 20261106 | 20261107 |')
    add('|---|---:|---:|')
    for key in ('extraction_wall_seconds', 'prediction_wall_seconds', 'save_seconds', 'scene_wall_seconds'):
        vals = [sum(float(r[key]) for r in costs[seed]['scenes']) for seed in SEEDS]
        add(f'| {key} | {vals[0]:.6f} | {vals[1]:.6f} |')
    for b in VARIANTS:
        for key in ('score_seconds', 'mix_seconds'):
            vals = [sum(float(r[b][key]) for r in costs[seed]['scenes']) for seed in SEEDS]
            add(f'| {b} {key} | {vals[0]:.6f} | {vals[1]:.6f} |')
    add('以上分项、场景墙钟和总墙钟存在包含或重叠关系，不能相加或从五支总墙钟相减后冒充真实单管线实费；'
        'allocated 与 reserved 也不能相加。纯 source 和单臂从原输入到输出的独立实费测量尚在另行实现，'
        '此处没有数值。')
    add('原两次 full cost 均记录新岭求解、温度拟合和源参数更新为 0；复用旧岭解 1,720 次、'
        '校准全支持岭解 3 次及温度拟合 9 次。支持提取、建库和历史选择属于前期成本，未计入本轮五支墙钟，不能称为免费。')
    add('')
    add('## 六、逐场景和留一场景')
    add('')
    add('下表每格为对应场景的 Base / Novel / HM，仍以固定 12+45 类及 union=0 计 0；'
        '因各场景类别与规模不同，这些值不能直接平均成累计 HM。Δ 对源及对 linear 以 pp 表示。')
    def triplet(m):
        return f"{m['base_iou']:.4f} / {m['novel_iou']:.4f} / {m['hm']:.4f}"
    for seed in SEEDS:
        add('')
        add(f'### 推理 RNG {seed}：312 个场景')
        add('')
        add('| 场景 | source B/N/H | zero B/N/H | linear B/N/H | random_linear B/N/H | random_relu B/N/H | 主臂 ΔHM 对源 | 主臂 ΔHM 对 linear |')
        add('|---|---:|---:|---:|---:|---:|---:|---:|')
        for scene in scenes:
            r = results[seed]['rooms'][scene]
            add('| ' + scene + ' | ' + ' | '.join(triplet(r[b]) for b in BRANCHES)
                + f" | {r['random_relu']['hm']-r['source']['hm']:+.4f}"
                + f" | {r['random_relu']['hm']-r['linear']['hm']:+.4f} |")
        pos = sum(results[seed]['rooms'][s]['random_relu']['hm'] > results[seed]['rooms'][s]['source']['hm'] for s in scenes)
        neg = sum(results[seed]['rooms'][s]['random_relu']['hm'] < results[seed]['rooms'][s]['source']['hm'] for s in scenes)
        add(f'主臂场景 HM 相对源：正 {pos}、负 {neg}、相等 {312-pos-neg}；仅为描述，不代表独立物理房间样本量。')
    add('')
    add('留一场景由完整累计混淆矩阵减去一个扫描的混淆矩阵重新计算；不是留一物理房间、重训练或新的独立测试。')
    for seed in SEEDS:
        add('')
        add(f'### 推理 RNG {seed}：留一场景')
        add('')
        add('| 排除场景 | source B/N/H | zero B/N/H | linear B/N/H | random_linear B/N/H | random_relu B/N/H | 主臂 ΔHM 对源 | 主臂 ΔHM 对 linear |')
        add('|---|---:|---:|---:|---:|---:|---:|---:|')
        for scene in scenes:
            r = results[seed]['loo'][scene]
            add('| ' + scene + ' | ' + ' | '.join(triplet(r[b]) for b in BRANCHES)
                + f" | {r['random_relu']['hm']-r['source']['hm']:+.4f}"
                + f" | {r['random_relu']['hm']-r['linear']['hm']:+.4f} |")
    add('')
    add('## 七、逐类累计结果')
    add('')
    add('逐类 IoU 来自每种子的累计混淆矩阵；目标点数相同。Δ正确数为对应类别对角线之差，'
        '并非逐类纠正或损伤各自的数量。英文类别名仅标识保存映射。')
    for seed in SEEDS:
        a = results[seed]['aggregate']; src, relu = a['source'], a['random_relu']
        add('')
        add(f'### 推理 RNG {seed}')
        add('')
        add('| 类别 | 组 | 目标点 | source IoU | zero IoU | linear IoU | random_linear IoU | random_relu IoU | 主臂 ΔIoU | 主臂 Δ正确数 |')
        add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for i, name in enumerate(evaluation['class_names']):
            add(f"| {CLASS_ZH[i]}（{name}） | {'Base' if i < 12 else 'Novel'} | {int(src['target'][i]):,} | "
                + ' | '.join(f"{a[b]['iou'][i]:.4f}" for b in BRANCHES)
                + f" | {relu['iou'][i]-src['iou'][i]:+.4f}"
                + f" | {int(relu['intersection'][i]-src['intersection'][i]):+d} |")
    add('')
    add('## 八、最终判断')
    add('')
    add('完整 312 固定验证显示成熟线性判别管线及原主 ReLU 对源的 HM 增量在两个推理 RNG 下均延续；'
        '原主 ReLU 同时保留了比线性控制更高的点准确率，但相对最强线性控制的 HM 增量未达既定 +0.3 pp，'
        '不能称 ReLU 额外贡献达标。两次仅覆盖同一训练模型/支持注册，且范围已有历史曝光、7 个历史锁定房间未纳入。'
        '正式跨训练种子、未暴露测试、强控制和真实单管线端到端成本仍不能由本结果证明。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('SHA verified: 939/939 and 939/939; evaluation 2/2; full probability arrays not saved')
    print('CM and LOO maximum scalar difference %.17g; 312 scenes, %d physical rooms' % (max_error, len(physical)))
    for seed in SEEDS:
        a = results[seed]['aggregate']
        print('seed %s source HM %.6f ReLU HM %.6f delta %+.6f vs linear %+.6f' %
              (seed, a['source']['hm'], a['random_relu']['hm'], a['random_relu']['hm'] - a['source']['hm'],
               a['random_relu']['hm'] - a['linear']['hm']))
    print('report:', REPORT)


if __name__ == '__main__':
    generate()
