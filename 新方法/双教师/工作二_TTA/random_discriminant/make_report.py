#!/usr/bin/env python3
"""Recompute the fixed support-selection grid from sealed local artifacts."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_random_discriminant'
SELECT = RECORD / 'select_attempt1'
JOBS = RECORD / 'jobs'
REPORT = RECORD / '支持选择停止报告.md'
SEAL_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
EXPECTED_INPUTS = {
    'reference_worker': '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    'source_support': '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    'bank': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    'bank_manifest': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    'scene_plan': 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a',
    'operators': '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336',
    'protocol': 'ef45192e8bd4c90a843cef0f4e5b476dcce170288d47cf228283176ca6e71504',
    'worker': '5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92',
    'source_cache': '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
}
FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'runtime.json', 'input_identity.json', 'cost.json'}
VARIANTS = ('linear', 'random_linear', 'random_relu')
LAMBDAS = ((0.01, 'l0p01'), (0.1, 'l0p1'), (1.0, 'l1'))
TEMPERATURES = (0.25, 1.0, 4.0)
ALPHAS = (0.05, 0.1, 0.2, 0.4)


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def close(actual, expected, message, tol=1e-10):
    need(math.isfinite(float(actual)) and math.isfinite(float(expected))
         and abs(float(actual) - float(expected)) <= tol, message)


def verify_seal(seal):
    need(sha(SELECT / 'selection_seal.json') == SEAL_SHA, 'selection seal SHA')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['stage'] == 'select'
         and seal['inputs'] == EXPECTED_INPUTS and seal['query_labels_read'] is False,
         'selection seal identity')
    need(set(seal['files']) == FILES, 'selection member inventory')
    for name, digest in seal['files'].items():
        path = SELECT / name
        need(path.is_file() and not path.is_symlink() and sha(path) == digest, 'member SHA: ' + name)


def oof_results(selection):
    with np.load(SELECT / 'support_oof.npz', allow_pickle=False) as z:
        expected = {'row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'}
        expected |= {v + '_score_' + suffix for v in VARIANTS for _, suffix in LAMBDAS}
        expected |= {v + '_prob' for v in VARIANTS}
        need(len(z.files) == len(expected) and set(z.files) == expected, 'OOF inventory')
        ids, scans, points, rooms, labels, weights, p0 = (z[k] for k in
            ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob'))
        n = len(ids)
        need(n == 7135 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n))
             and scans.shape == points.shape == rooms.shape == labels.shape == weights.shape == (n,)
             and points.dtype == np.int64 and np.all(points >= 0)
             and labels.dtype.kind in 'iu' and np.array_equal(np.unique(labels), np.arange(57))
             and len(np.unique(scans)) == 237 and len(np.unique(rooms)) == 191
             and all(str(scene)[:9] == str(room) for scene, room in zip(scans, rooms)), 'OOF support axes')
        expected_weight = np.empty(n, dtype=np.float64)
        for cls in range(57):
            mask = labels == cls
            class_rooms = np.unique(rooms[mask])
            need(len(class_rooms) >= 2, 'class must span two physical rooms')
            for room in class_rooms:
                indices = mask & (rooms == room)
                expected_weight[indices] = 1. / (57 * len(class_rooms) * int(indices.sum()))
        need(weights.dtype == np.float64 and np.allclose(weights, expected_weight, rtol=0, atol=1e-15)
             and abs(float(weights.sum(dtype=np.float64)) - 1.) <= 1e-12, 'OOF evaluation weights')
        need(p0.dtype == np.float32 and p0.shape == (n, 57) and np.isfinite(p0).all()
             and np.all((p0 >= 0) & (p0 <= 1)) and np.allclose(p0.sum(1, dtype=np.float64), 1., rtol=0, atol=1e-5)
             and np.all(p0[np.arange(n), labels] > 0), 'OOF source probabilities')
        p64 = p0.astype(np.float64)

        def nll(prob):
            target = prob[np.arange(n), labels]
            need(np.isfinite(target).all() and np.all(target > 0), 'OOF target probability')
            return float(np.sum(-np.log(target.astype(np.float64)) * weights, dtype=np.float64))

        baseline = nll(p0)
        results, max_error, diagnostic = {}, 0., None
        for variant in VARIANTS:
            stored = selection['variants'][variant]
            need(stored['grid_declared'] == {'lambda_rel': [0.01, 0.1, 1.0],
                 'temperature': [0.25, 1.0, 4.0], 'alpha': [0.0, 0.05, 0.1, 0.2, 0.4]}, 'declared grid')
            rows = [(None, None, 0., baseline)]
            for ridge, suffix in LAMBDAS:
                scores = z[variant + '_score_' + suffix]
                need(scores.dtype == np.float64 and scores.shape == (n, 57) and np.isfinite(scores).all(),
                     'OOF score schema')
                for temperature in TEMPERATURES:
                    scaled = scores / temperature
                    exp = np.exp(scaled - scaled.max(axis=1, keepdims=True))
                    q = exp / exp.sum(axis=1, keepdims=True, dtype=np.float64)
                    if variant == 'random_relu' and ridge == 0.01 and temperature == 0.25:
                        entropy = -np.sum(np.where(q > 0, q * np.log(np.maximum(q, 1e-300)), 0.), axis=1)
                        diagnostic = dict(score_min=float(scores.min()), score_max=float(scores.max()),
                                          score_mean_range=float(np.sum((scores.max(axis=1) - scores.min(axis=1)) * weights)),
                                          q_top=float(np.sum(q.max(axis=1) * weights)),
                                          q_entropy=float(np.sum(entropy * weights)))
                    for alpha in ALPHAS:
                        mixed = (1. - alpha) * p64 + alpha * q
                        mixed /= mixed.sum(axis=1, keepdims=True, dtype=np.float64)
                        rows.append((ridge, temperature, alpha, nll(mixed)))
            actual = {(r['lambda_rel'], r['temperature'], r['alpha']): r['nll'] for r in stored['grid']}
            need(len(stored['grid']) == len(actual) == len(rows) == 37
                 and set(actual) == {r[:3] for r in rows}, variant + ' candidate inventory')
            for ridge, temperature, alpha, value in rows:
                error = abs(value - actual[(ridge, temperature, alpha)])
                max_error = max(max_error, error)
                close(value, actual[(ridge, temperature, alpha)], variant + ' candidate NLL')
            minimum = min(row[3] for row in rows)
            tied = [row for row in rows if row[3] <= minimum + 1e-12]
            winner = min(tied, key=lambda row: (row[2], -(row[0] or 0.), -(row[1] or 0.)))
            if baseline - winner[3] <= 1e-12:
                winner = rows[0]
            need((stored['lambda_rel'], stored['temperature'], stored['alpha']) == winner[:3], variant + ' tie rule')
            close(stored['baseline_nll'], baseline, variant + ' baseline')
            close(stored['selected_nll'], winner[3], variant + ' selected')
            close(stored['improvement'], baseline - winner[3], variant + ' improvement')
            need(winner[2] == 0. and np.array_equal(z[variant + '_prob'], p64), variant + ' alpha-zero OOF')
            results[variant] = rows
        return results, max_error, baseline, diagnostic, Counter(rooms.tolist()), int(np.sum(labels < 12))


def verify_models(selection):
    with np.load(SELECT / 'models.npz', allow_pickle=False) as z:
        expected = {'W', 'zero_B', 'zero_lambda_abs', 'zero_residual'}
        expected |= {v + suffix for v in VARIANTS for suffix in ('_B', '_fitted', '_lambda_abs', '_residual')}
        need(len(z.files) == len(expected) and set(z.files) == expected, 'model inventory')
        W = z['W']
        need(W.shape == (256, 512) and W.dtype == np.float64 and np.isfinite(W).all(), 'projection shape')
        projection_sha = hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest()
        need(projection_sha == selection['projection_sha256'], 'sealed projection SHA')
        local = np.random.default_rng(42).standard_normal((256, 512), dtype=np.float64)
        difference = np.abs(local - W)
        for variant in VARIANTS:
            need(z[variant + '_B'].dtype == np.float64 and z[variant + '_B'].shape == (0, 57)
                 and z[variant + '_fitted'].shape == () and z[variant + '_fitted'].dtype == np.bool_
                 and not bool(z[variant + '_fitted']) and float(z[variant + '_lambda_abs']) == 0.
                 and float(z[variant + '_residual']) == 0., variant + ' unfitted placeholder')
        B = z['zero_B']
        penalty, residual = float(z['zero_lambda_abs']), float(z['zero_residual'])
        need(B.shape == (512, 57) and B.dtype == np.float64 and np.isfinite(B).all()
             and np.any(B != 0) and math.isfinite(penalty) and penalty > 0
             and math.isfinite(residual) and 0 <= residual <= 1e-8, 'zero control model')
        return dict(sha=projection_sha, local_sha=hashlib.sha256(local.tobytes()).hexdigest(),
                    mismatches=int(np.count_nonzero(difference)), max_difference=float(difference.max()),
                    zero_lambda=penalty, zero_residual=residual)


def verify_events(selection, cost, room_counts):
    events = cost['solve_events']
    need(len(events) == 1719, 'OOF solve count')
    seen = set()
    residuals = []
    for event in events:
        variant, room, ridge = event['variant'], event['room'], event['lambda_rel']
        key = (variant, room, ridge)
        need(variant in VARIANTS and room in room_counts and ridge in (0.01, 0.1, 1.0) and key not in seen,
             'OOF solve identity')
        seen.add(key)
        need(event['points'] == room_counts[room] and event['traincount'] == 7135 - room_counts[room]
             and math.isfinite(event['actual_lambda']) and event['actual_lambda'] > 0
             and math.isfinite(event['relative_residual']) and 0 <= event['relative_residual'] <= 1e-8,
             'OOF solve record')
        residuals.append(event['relative_residual'])
    for variant in VARIANTS:
        recorded = [e for e in events if e['variant'] == variant]
        need(len(recorded) == selection['variants'][variant]['fit_count'] == 573
             and recorded == selection['variants'][variant]['timings']
             and cost['selection_variants'][variant]['closed_form_solve_count'] == 573, 'variant solve records')
    need(cost['closed_form_solve_count'] == 1720 and cost['final_model_count'] == 1, 'total solve count')
    return max(residuals)


def main():
    need(not REPORT.exists(), 'report already exists; refusing to overwrite')
    seal = load(SELECT / 'selection_seal.json')
    verify_seal(seal)
    selection, summary, identity, runtime, cost = (load(SELECT / name) for name in
        ('selection.json', 'summary.json', 'input_identity.json', 'runtime.json', 'cost.json'))
    job = load(JOBS / 'select_attempt1.json')
    launch = load(JOBS / 'select_attempt1.launch.json')
    submitted = load(JOBS / 'select_attempt1.submitted.json')
    need(identity['inputs'] == EXPECTED_INPUTS and identity['projection_seed'] == 42
         and identity['source_model_update_count'] == 0 and identity['source_model_forward_executed'] is False
         and identity['query_labels_read'] is False and identity['support_labels_authorized'] is True,
         'input identity')
    need(selection['any_nonzero'] is False and selection['source_model_saw_support'] is True
         and selection['selection_is_unbiased_evaluation'] is False and selection['query_labels_read'] is False,
         'selection scope')
    chosen = {v: {k: selection['variants'][v][k] for k in ('alpha', 'lambda_rel', 'temperature')} for v in VARIANTS}
    need(all(row == {'alpha': 0., 'lambda_rel': None, 'temperature': None} for row in chosen.values())
         and summary['chosen'] == chosen and summary['selection_seal_sha256'] == SEAL_SHA
         and summary['status'] == 'completed' and summary['stage'] == 'select' and summary['completed'] is True
         and summary['engineering_passed'] is True and summary['fit_count'] == summary['closed_form_solve_count'] == 1720
         and summary['final_model_count'] == 1 and summary['query_labels_read'] is False
         and summary['source_model_update_count'] == 0 and summary['source_model_forward_executed'] is False
         and summary['evaluation_performed'] is False and summary['automatic_next_stage'] is False,
         'summary linkage')
    need(job['status'] == 'completed' and job['returncode'] == 0 and job['stage'] == 'select'
         and submitted['stage'] == 'select' and submitted['pid'] == job['pid']
         and launch['stage'] == 'select' and launch['gpu'] == runtime['physical_gpu'] == 7
         and launch['cpu_threads'] == runtime['cpu_threads'] == 4 and launch['automatic_next_stage'] is False
         and cost['source_model_update_count'] == 0 and cost['source_model_forward_executed'] is False
         and cost['query_labels_read'] is False, 'job and cost records')
    grid, error, baseline, diagnostic, room_counts, base_n = oof_results(selection)
    models = verify_models(selection)
    oof_residual = verify_events(selection, cost, room_counts)
    verify_seal(seal)
    lines = []
    def add(text=''):
        lines.append(text)
    add('# 随机投影闭式判别：支持选择停止报告')
    add()
    add('## 一、结论与边界')
    add()
    add('**三臂的固定支持选择均为 α=0，按预先协议停止，不启动 smoke、full 或查询评价。** '
        '因此本候选没有新的查询 HM、Base 或 Novel 结果；不能把历史 source 指标写成本轮真实复测。')
    add('本报告只读取本地选择封存与任务记录，复算既定 111 项支持候选；没有读取查询 GT、连接服务器、使用 GPU 或重新拟合。'
        '源模型训练已经见过支持集，留房间 OOF 只隔离新增判别模块，不是无偏泛化或查询效果证据。')
    add()
    add('## 二、固定方法与选择')
    add()
    add('三种固定表示为原 256 维 linear、共享 Gaussian 随机投影的 random_linear、投影后 ReLU 的主臂 random_relu。'
        '三臂分别按完整物理房间留一，以类别、类内房间、房间内点依次等权的支持 NLL 选择。'
        '正 α 使用源概率与温度 softmax 的概率混合；α=0 直接返回源概率。')
    add(f'支持 OOF 共 7,135 点、237 扫描、191 物理房间，Base {base_n:,} 点、Novel {7135-base_n:,} 点。'
        '每臂 3 个 λ_rel、3 个温度、4 个非零 α，加 1 条 λ_rel 和温度为 null 的 α=0 候选，共 37 项。')
    add()
    add('| 分支 | 源/选中 NLL | 最佳非零 NLL | 最佳非零 λ_rel | 温度 | α | 非零相对源差值 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for variant in VARIANTS:
        best = min(grid[variant][1:], key=lambda row: row[3])
        add(f'| {variant} | {baseline:.9f} | {best[3]:.9f} | {best[0]:g} | {best[1]:g} | {best[2]:g} | {best[3]-baseline:+.9f} |')
    add(f'各臂所选 tuple 均为 `(α=0, λ_rel=null, T=null)`。111 项 NLL 与封存网格最大绝对差 {error:.3g}；'
        '已按 1e-12 的 tie 与基线门槛复算，所有选中概率与保存的源概率一致。')
    add('在主臂 λ_rel=0.01、T=0.25 的固定候选下，'
        f"保存 OOF 分数范围为 [{diagnostic['score_min']:.6g}, {diagnostic['score_max']:.6g}]，"
        f"类内最大值减最小值的等权均值为 {diagnostic['score_mean_range']:.6g}；"
        f"对应 softmax 最大概率的等权均值为 {diagnostic['q_top']:.6g}，熵的等权均值为 {diagnostic['q_entropy']:.6g} "
        f"（57 类均匀分布为 {1/57:.6g}、熵 {math.log(57):.6g}）。这些仅描述已保存支持分数，不能断定其为选零的原因。")
    add()
    add('## 三、全部固定候选 NLL')
    add()
    add('| λ_rel | 温度 | α | linear | random_linear | random_relu |')
    add('|---:|---:|---:|---:|---:|---:|')
    for i, row in enumerate(grid['linear']):
        ridge, temperature, alpha, _ = row
        need(all(grid[v][i][:3] == row[:3] for v in VARIANTS), 'grid order')
        label_ridge = '—' if ridge is None else f'{ridge:g}'
        label_temp = '—' if temperature is None else f'{temperature:g}'
        add(f"| {label_ridge} | {label_temp} | {alpha:g} | "
            + ' | '.join(f'{grid[v][i][3]:.9f}' for v in VARIANTS) + ' |')
    add()
    add('## 四、封存、数值与成本')
    add()
    add(f'- 选择 seal SHA256：`{SEAL_SHA}`；六个成员在复算前后均核对通过。summary 和 jobs 是独立运行记录，不属于这六个封存成员。')
    add(f"- W 为 FP64 256×512，封存值字节 SHA256 为 `{models['sha']}`，与选择记录一致；生产记录 projection seed=42、NumPy {runtime['numpy']}。")
    add(f"- 本机 NumPy {np.__version__} 同 seed 重生成与封存 W 有 {models['mismatches']} / 131,072 项逐字节不同，最大绝对差 {models['max_difference']:.3g}；"
        f"本机重生成 SHA 为 `{models['local_sha']}`。这是跨环境核对结果，不替代生产封存 W，不能仅凭本机字节差判定生产错误。")
    add(f"- 三个 α=0 臂均保存未拟合的 `(0,57)` B 占位；zero 工程控制另存有限非零 FP64 512×57 B，"
        f"绝对 λ={models['zero_lambda']:.9g}，记录残差 {models['zero_residual']:.3g}。")
    add(f"- 运行记录共 1,720 次真实闭式求解：3×191×3=1,719 次 OOF，加 1 次 zero 全量模型；"
        f"源模型更新 0 次、源模型前向 0 次。OOF 记录的最大相对残差 {oof_residual:.3g}，"
        f"包含 zero 模型的最大记录残差 {max(oof_residual, models['zero_residual']):.3g}，均不超过 1e-8；残差为运行保存值，本次没有重新求解。")
    add(f"- 选择 summary 总耗时 {summary['elapsed_seconds']:.6f} 秒；job 进程耗时 {job['elapsed_seconds']:.6f} 秒；"
        f"选择与保存 {cost['selection_and_save_seconds']:.6f} 秒。各臂选择记录分别为 "
        + '、'.join(f"{v} {cost['selection_variants'][v]['selection_seconds']:.6f} 秒" for v in VARIANTS) + '；各范围有重叠，不能相加为单臂端到端费用。')
    add(f"- 生产记录 GPU7、CPU 4 线程、FP64，选择阶段峰值 allocated {cost['peak_allocated_bytes']:,} B、"
        f"reserved {cost['peak_reserved_bytes']:,} B，两者不可相加；本次本地复算没有使用 GPU。历史源提取与支持建库成本是复用资产，不能按零计算。")
    add(f"- worker SHA256 `{EXPECTED_INPUTS['worker']}`；operators SHA256 `{EXPECTED_INPUTS['operators']}`；"
        f"协议 SHA256 `{EXPECTED_INPUTS['protocol']}`。这些是已封存输入身份；本报告未重新运行对应生产代码。")
    add()
    add('本地复算脚本：`python -I -B random_discriminant/make_report.py`。报告已存在时脚本为避免覆盖会退出。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('selection members 6/6 verified before and after; OOF candidates 111/111')
    print('max NLL absolute difference %.17g; baseline %.12f' % (error, baseline))
    for variant in VARIANTS:
        best = min(grid[variant][1:], key=lambda row: row[3])
        print('%s chosen=alpha0; best_nonzero=%s' % (variant, best))
    print('OOF max recorded residual %.17g; zero residual %.17g' % (oof_residual, models['zero_residual']))
    print('W local mismatches=%d; max absolute difference=%.17g' % (models['mismatches'], models['max_difference']))
    print('report:', REPORT)


if __name__ == '__main__':
    main()
