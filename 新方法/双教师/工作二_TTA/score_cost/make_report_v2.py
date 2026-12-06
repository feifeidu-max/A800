#!/usr/bin/env python3
"""Report fixed V2 single-pipeline costs from local saved results only."""
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_score_cost_v2'
RUNS = RECORD / 'runs'
REPORT = RECORD / '单管线真实端到端费用报告.md'
REFERENCE = ROOT / '实验记录' / '20261108_score_full' / 'full_seed20261106_attempt1_fetch1' / 'artifacts'
REFERENCE_SHA = '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12'
ARMS = ('source_probability', 'source_with_features', 'linear', 'random_linear', 'random_relu')
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
SEALS = {
    (1, 'source_probability'): 'ecb29c0369f5e0cb4e6df9f8e54c2f074905b59ccadcfb5dd4d977badb85b34c',
    (1, 'source_with_features'): 'acaebb0677941361935c5c6336c571475a4cb53884ddbd020e989856526d292b',
    (1, 'linear'): '6ff6469e35e4635cfb4dd0ddb0445e08328beb4538f403b360c82002c64e527f',
    (1, 'random_linear'): 'ffbc890f8dba55a13729a2b80c679c831a97966f78f674a5a90ad9ee43c5aa49',
    (1, 'random_relu'): '67fbec6305609922ae0bcd9562a389ebaca228f88cd25f9355891f26dc39a02a',
    (2, 'random_relu'): 'c8fdada93cb7d42b767fdb2155c5f0b3ab99426228383e803b8c7b80c0719938',
    (2, 'random_linear'): 'b18cf809636663b946652cfa25887fa12e60c4cd9a7e12a1a9f5b5e98111e28f',
    (2, 'linear'): 'b3a7bb6f0893adbd4ba4c9ada8d720b6a04732fe0693a39a3d946fee607a7e89',
    (2, 'source_with_features'): '5596a3788ba157d5519ffccfe02c12fff6f6d784f060089d27d56f1fc00b7cf9',
    (2, 'source_probability'): '9ed770535b1e70fe0941b752f25453c6a015a7336c22050dba79bda86b2e0923',
}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(path.is_file() and not path.is_symlink() and sha(path) == digest,
         'missing file or SHA mismatch: ' + str(path))


def expected_members():
    files = {'cost.json', 'input_identity.json', 'runtime.json'}
    files |= {prefix + scene + suffix for scene in SCENES for prefix, suffix in (
        ('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json'))}
    return files


def read_reference():
    seal_path = REFERENCE / 'prediction_seal.json'
    bind(seal_path, REFERENCE_SHA)
    seal = read_json(seal_path)
    need(seal['status'] == 'sealed' and seal['stage'] == 'full' and seal['seed'] == 20261106
         and tuple(seal['branches']) == BRANCHES and seal['no_full_probability_saved'] is True,
         'reference seal identity')
    rows = {row['scene']: row for row in seal['scene_predictions']}
    need(len(rows) == 312 and all(scene in rows for scene in SCENES), 'reference scene inventory')
    values = {}
    for scene, points in zip(SCENES, POINTS):
        row = rows[scene]
        need(row['points'] == points, 'reference point count')
        for kind in ('prediction', 'sample', 'checks'):
            name = row['paths'][kind]
            need(Path(name).name == name and seal['files'].get(name) == row['sha256'][kind],
                 'reference member binding')
            bind(REFERENCE / name, row['sha256'][kind])
        with np.load(REFERENCE / row['paths']['prediction'], allow_pickle=False) as z:
            need(set(z.files) == {'scene', 'point_id', 'pred', 'branches'}
                 and str(z['scene']) == scene and tuple(z['branches']) == BRANCHES
                 and z['point_id'].dtype == np.int64 and z['point_id'].shape == (points,)
                 and z['pred'].dtype == np.uint8 and z['pred'].shape == (5, points), 'reference predictions')
            ids, predictions = z['point_id'].copy(), z['pred'].copy()
        with np.load(REFERENCE / row['paths']['sample'], allow_pickle=False) as z:
            need(set(z.files) == {'scene', 'point_id', 'prob', 'branches'}
                 and str(z['scene']) == scene and tuple(z['branches']) == BRANCHES
                 and z['point_id'].dtype == np.int64 and np.array_equal(z['point_id'], ids[:16])
                 and z['prob'].dtype == np.float32 and z['prob'].shape == (5, 16, 57), 'reference sample')
            sample = z['prob'].copy()
        checks = read_json(REFERENCE / row['paths']['checks'])
        need(checks['full_probability_saved'] is False and set(checks['probability_sha256']) == set(BRANCHES),
             'reference probability hash metadata')
        values[scene] = dict(ids=ids, predictions=predictions, sample=sample, checks=checks)
    return values


def array_equal_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order='C') == b.tobytes(order='C')


def read_runs(reference):
    download = read_json(RECORD / 'download.json')
    need(download['completed_run_count'] == 10 and download['query_gt_read'] is False,
         'download record metadata')
    records, member_count, parity = {}, 0, 0
    identity_inputs = None
    for round_no in (1, 2):
        for arm in ARMS:
            name = f'cost_v2_round{round_no}_{arm}_attempt1'
            directory = RUNS / name
            expected_sha = SEALS[(round_no, arm)]
            bind(directory / 'cost_seal.json', expected_sha)
            seal = read_json(directory / 'cost_seal.json')
            summary = read_json(directory / 'summary.json')
            need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['arm'] == arm
                 and seal['round'] == round_no and seal['seed'] == 20261106
                 and seal['query_labels_read'] is False and seal['full_probability_saved'] is False,
                 name + ' seal identity')
            need(download['runs'][name]['seal_sha256'] == expected_sha
                 and download['runs'][name]['sealed_member_count'] == 12
                 and summary['cost_seal_sha256'] == expected_sha and summary['status'] == 'completed'
                 and summary['completed'] is True and summary['engineering_passed'] is True
                 and summary['arm'] == arm and summary['round'] == round_no and summary['seed'] == 20261106
                 and summary['scene_count'] == 3 and summary['query_labels_read'] is False
                 and summary['source_model_forward_executed'] is True, name + ' summary')
            need(abs(summary['elapsed_seconds']-download['runs'][name]['elapsed_seconds']) <= 1e-9,
                 name + ' download elapsed binding')
            files = seal['files']
            need(set(files) == expected_members() and len(files) == 12, name + ' member inventory')
            for filename, digest in files.items():
                need(Path(filename).name == filename, 'unsafe member name')
                bind(directory / filename, digest)
                member_count += 1
            need(seal['inputs']['reference_prediction'] == REFERENCE_SHA, 'reference input binding')
            if identity_inputs is None:
                identity_inputs = seal['inputs']
            need(seal['inputs'] == identity_inputs, name + ' fixed inputs')
            identity = read_json(directory / 'input_identity.json')
            cost = read_json(directory / 'cost.json')
            runtime = read_json(directory / 'runtime.json')
            need(identity['inputs'] == seal['inputs'] and identity['arm'] == arm and identity['round'] == round_no
                 and identity['inference_seed'] == 20261106 and identity['query_labels_read'] is False
                 and identity['support_point_labels_read'] is False and identity['same_checkpoint_regis'] is True,
                 name + ' identity')
            need(cost['arm'] == arm and cost['round'] == round_no and cost['inference_seed'] == 20261106
                 and cost['fit_count'] == cost['temperature_fit_count'] == cost['source_model_update_count'] == 0
                 and cost['query_labels_read'] is False and cost['source_model_forward_executed'] is True
                 and cost['full_probability_saved'] is False and runtime['physical_gpu'] == 7
                 and runtime['cpu_threads'] == 4 and runtime['amp'] is False and runtime['tf32'] is False,
                 name + ' cost/runtime scope')
            need(tuple(row['scene'] for row in cost['scenes']) == SCENES
                 and tuple(row['scene'] for row in seal['scene_records']) == SCENES, name + ' scene order')
            for scene, points, row, sealed_row in zip(SCENES, POINTS, cost['scenes'], seal['scene_records']):
                need(row['points'] == sealed_row['points'] == points and row['fragments'] > 0
                     and row['source_forward_attempted'] == row['source_forward_fragment_calls'] == row['fragments'],
                     name + ' scene cost axes')
                paths = {'prediction': 'predictions_' + scene + '.npz',
                         'sample': 'sample_' + scene + '.npz', 'checks': 'checks_' + scene + '.json'}
                need(sealed_row['paths'] == paths and all(files[path] == sealed_row['sha256'][kind]
                     for kind, path in paths.items()), name + ' scene seal binding')
                ref = reference[scene]
                branch = 'source' if arm in ARMS[:2] else arm
                branch_index = BRANCHES.index(branch)
                with np.load(directory / paths['prediction'], allow_pickle=False) as z:
                    need(set(z.files) == {'scene', 'point_id', 'pred', 'arm'}
                         and str(z['scene']) == scene and str(z['arm']) == arm
                         and array_equal_bytes(z['point_id'], ref['ids'])
                         and array_equal_bytes(z['pred'], ref['predictions'][branch_index]), name + ' prediction mismatch')
                with np.load(directory / paths['sample'], allow_pickle=False) as z:
                    need(set(z.files) == {'scene', 'point_id', 'prob', 'arm'}
                         and str(z['scene']) == scene and str(z['arm']) == arm
                         and array_equal_bytes(z['point_id'], ref['ids'][:16])
                         and array_equal_bytes(z['prob'], ref['sample'][branch_index]), name + ' first16 sample mismatch')
                checks = read_json(directory / paths['checks'])
                need(checks['scene'] == scene and checks['arm'] == arm and checks['round'] == round_no
                     and checks['inference_seed'] == 20261106 and checks['reference_branch'] == branch
                     and checks['reference_prediction_exact'] is True and checks['reference_probability_sha_exact'] is True
                     and checks['query_labels_read'] is False and checks['full_probability_saved'] is False
                     and checks['probability_sha256'] == ref['checks']['probability_sha256'][branch]
                     and checks['geometry_sha256'] == ref['checks']['geometry_sha256'], name + ' saved checks mismatch')
                fmt = checks['probability_hash_format']
                need(fmt['algorithm'] == 'sha256' and fmt['dtype'] == 'float32'
                     and fmt['byte_order'] == 'little' and fmt['order'] == 'C' and fmt['shape'] == [points, 57],
                     name + ' probability hash scope')
                for key in ('online_wall_seconds', 'extraction_seconds', 'score_seconds', 'mix_seconds',
                            'save_prediction_seconds', 'verification_seconds', 'geometry_before_seconds',
                            'model_before_seconds', 'scene_total_seconds'):
                    need(isinstance(row[key], (int, float)) and math.isfinite(row[key]) and row[key] >= 0,
                         name + ' invalid timing ' + key)
                for key in ('allocated_baseline_bytes', 'reserved_baseline_bytes', 'peak_allocated_bytes',
                            'peak_reserved_bytes', 'cpu_process_max_rss_bytes'):
                    need(isinstance(row[key], int) and row[key] >= 0, name + ' missing memory ' + key)
                parity += 1
            need(cost['source_forward_fragment_calls'] == sum(row['fragments'] for row in cost['scenes'])
                 == summary['source_forward_fragment_calls'], name + ' forward count')
            records[(round_no, arm)] = dict(cost=cost, summary=summary, seal_sha=expected_sha)
    need(member_count == 120 and parity == 30 and len(records) == 10, 'run or parity count')
    return records, member_count, parity


def avg(values):
    return statistics.mean(values)


def median(values):
    return statistics.median(values)


def generate():
    need(not REPORT.exists(), 'report already exists; refusing overwrite')
    reference = read_reference()
    runs, count, parity = read_runs(reference)
    total_online = {(r, arm): sum(row['online_wall_seconds'] for row in runs[(r, arm)]['cost']['scenes'])
                    for r in (1, 2) for arm in ARMS}
    comparisons = (
        ('ReLU / 纯 source', 'source_probability'),
        ('ReLU / 共特征 source', 'source_with_features'),
        ('ReLU / linear', 'linear'),
        ('ReLU / random_linear', 'random_linear'),
    )
    add_lines = []
    add = add_lines.append
    add('# 单管线真实端到端费用报告')
    add('')
    add('## 一、结论和范围')
    add('')
    base = [total_online[(r, 'source_probability')] for r in (1, 2)]
    feature = [total_online[(r, 'source_with_features')] for r in (1, 2)]
    relu = [total_online[(r, 'random_relu')] for r in (1, 2)]
    add(f'在三个固定几何分位场景、同一 checkpoint / regis1 / 推理 RNG=20261106 下，'
        f'两轮三场景在线总时纯 source 分别 {base[0]:.6f}/{base[1]:.6f} 秒，'
        f'共特征 source 分别 {feature[0]:.6f}/{feature[1]:.6f} 秒，'
        f'单臂 random_relu 分别 {relu[0]:.6f}/{relu[1]:.6f} 秒。')
    add(f'按每轮三场景在线总和配对，ReLU/纯 source 分别 {relu[0]/base[0]:.6f}×、{relu[1]/base[1]:.6f}×；'
        f'ReLU/共特征 source 分别 {relu[0]/feature[0]:.6f}×、{relu[1]/feature[1]:.6f}×。'
        '这些是独立进程实测时间比，不是从五支总墙钟相减得到。')
    add('三个场景仅为几何点数 25%/50%/75% 分位样本，不能直接扩展为完整 312 场景单臂总时，'
        '不能推断所有规模、机器负载、硬件、训练模型或支持注册的表现。两个 round 是同一推理种子的重复，'
        '不是两个训练种子。')
    add('本次只从本地归档读取已保存结果，未 SSH、读取 GT、使用 GPU、加载模型或重新拟合；'
        '原 V2 测量确实分别执行过源前向。文件时间戳不是执行顺序证据，下文只按固定协议标注 round。')
    add('')
    add('## 二、固定流程与输出一致性')
    add('')
    add('固定场景及顺序为 scene0552_01（91,978 点）、scene0088_01（145,650 点）、'
        'scene0549_01（200,947 点）。五臂分别为纯 source、共特征 source、linear、random_linear 和 random_relu；'
        '每臂每轮一个新进程。协议预先规定 round1 按上述顺序，round2 反序；'
        '此处不以归档文件时间戳或下载顺序独立证明实际执行先后。')
    add('纯 source 不挂特征 hook、不复制或聚合 256 维特征，但仍执行分类所需完整骨干；'
        '共特征 source 执行原特征/概率提取后只输出 source；三判别臂各自完整提取并只运行自身读出。')
    add(f'本地核验十个 cost seal 及 {count}/120 个封存成员 SHA 一致；'
        f'每个运行的三个场景共 {parity}/30 次，已保存预测数组与原 full06 对应分支逐字节相同，'
        '已保存前 16 点概率和点 ID 逐字节相同，checks 记录的完整概率 SHA 与原 full06 同分支摘要一致。'
        'full06 对照的 seal 及所用 9 个预测/样本/checks 成员也仅在本任务范围内核验。')
    add('原运行记录的概率 SHA 是 FP32 小端 C 序逐分支字节摘要；两边完整概率均未保存，'
        '本次比较的是已封存摘要，无法据此恢复或事后逐元素计算完整概率差值，也不能宣称全量概率数值被重新独立复核。'
        '十个 summary/run/progress 和 download.json 不在 120 个封存成员中；summary 与下载记录分别回指封存摘要。')
    add(f'full06 对照 seal：`{REFERENCE_SHA}`。十个 cost seal 见本报告末尾的封存表。')
    add('')
    add('## 三、逐次场景在线耗时')
    add('')
    add('online 含场景几何读入、预处理、模型真实 fragment 前向、聚合、该单臂读出、FP32 argmax 和小预测文件写入，'
        '并在计时末同步 GPU。每行提取、score、mix、预测写入是已有子项，存在包含关系，不能与 online 相加；'
        '后置 verification 为概率摘要/参考预测、结束模型指纹及几何校验，不含所有进程级校验。')
    add('')
    add('| round | 单臂 | 场景 | 点数 | fragment | online 秒 | 提取秒 | score 秒 | mix 秒 | 预测写入秒 | 场景后置验证秒 | 场景总墙秒 |')
    add('|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in (1, 2):
        for arm in ARMS:
            for row in runs[(r, arm)]['cost']['scenes']:
                add(f"| {r} | {arm} | {row['scene']} | {row['points']:,} | {row['fragments']} | "
                    f"{row['online_wall_seconds']:.6f} | {row['extraction_seconds']:.6f} | "
                    f"{row['score_seconds']:.6f} | {row['mix_seconds']:.6f} | {row['save_prediction_seconds']:.6f} | "
                    f"{row['verification_seconds']:.6f} | {row['scene_total_seconds']:.6f} |")
    add('')
    add('每个新进程先统一初始化数据集，首场景仍包含首次 CUDA 算子等惰性初始化；'
        '没有清空文件系统/驱动缓存，不能称完全冷机。')
    add('')
    add('## 四、聚合和配对倍率')
    add('')
    add('每臂下表的均值和中位数来自 2 轮×3 个场景的 6 个 online 值，等场景等轮权重；'
        '三场景总和的均值/中位数来自两个 round，单位均为秒，不是整体 312 平均。')
    add('')
    add('| 单臂 | 6 次 online 均值 | 6 次 online 中位数 | round1 三场景和 | round2 三场景和 | 两轮总和均值 | 两轮总和中位数 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for arm in ARMS:
        values = [row['online_wall_seconds'] for r in (1, 2) for row in runs[(r, arm)]['cost']['scenes']]
        sums = [total_online[(r, arm)] for r in (1, 2)]
        add(f'| {arm} | {avg(values):.6f} | {median(values):.6f} | {sums[0]:.6f} | {sums[1]:.6f} | '
            f'{avg(sums):.6f} | {median(sums):.6f} |')
    add('')
    add('以下每个场景倍率为同 round、同场景的 ReLU online / 对照 online；'
        '均值/中位数对 6 个配对比取统计。三场景总和倍率分别是各 round 的在线总和之比，'
        '最后一列是两轮合计时间之比；这些不同统计方式不应互换。')
    add('')
    add('| 比较 | R1 小场景 | R1 中场景 | R1 大场景 | R2 小场景 | R2 中场景 | R2 大场景 | 六配对均值 | 六配对中位数 | R1 三场景和比 | R2 三场景和比 | 两轮总时之比 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label, ref in comparisons:
        ratios = []
        for r in (1, 2):
            numerator = runs[(r, 'random_relu')]['cost']['scenes']
            denominator = runs[(r, ref)]['cost']['scenes']
            ratios.extend(a['online_wall_seconds']/b['online_wall_seconds'] for a, b in zip(numerator, denominator))
        round_ratios = [total_online[(r, 'random_relu')]/total_online[(r, ref)] for r in (1, 2)]
        pooled = sum(total_online[(r, 'random_relu')] for r in (1, 2))/sum(total_online[(r, ref)] for r in (1, 2))
        add('| ' + label + ' | ' + ' | '.join(f'{x:.6f}' for x in ratios)
            + f' | {avg(ratios):.6f} | {median(ratios):.6f} | {round_ratios[0]:.6f} | '
            f'{round_ratios[1]:.6f} | {pooled:.6f} |')
    add('')
    add('## 五、进程初始化、核验和总墙钟')
    add('')
    add('进程总墙钟使用 summary.elapsed_seconds，含库加载、固定输入验证、模型加载及指纹、统一数据集初始化、'
        '三个场景、后置验证和封存；不等于三场景 online 之和。下列验证子项分别列示，不把它们推断为不重叠的完整进程分解。')
    add('')
    add('| round | 单臂 | 三场景 online 和 | 输入验证 | 模型加载/哈希 | 数据集初始化 | 场景前几何/模型检查和 | 三场景后置验证和 | 末模型哈希 | 末输入验证 | 封存前耗时 | 进程总墙钟 |')
    add('|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in (1, 2):
        for arm in ARMS:
            data = runs[(r, arm)]; c = data['cost']; rows = c['scenes']
            before = sum(x['geometry_before_seconds'] + x['model_before_seconds'] for x in rows)
            verify = sum(x['verification_seconds'] for x in rows)
            add(f"| {r} | {arm} | {total_online[(r, arm)]:.6f} | {c['input_validation_seconds']:.6f} | "
                f"{c['model_load_and_hash_seconds']:.6f} | {c['dataset_initialization_seconds']:.6f} | {before:.6f} | "
                f"{verify:.6f} | {c['final_model_hash_seconds']:.6f} | {c['final_input_verification_seconds']:.6f} | "
                f"{c['elapsed_before_seal_seconds']:.6f} | {data['summary']['elapsed_seconds']:.6f} |")
    add('')
    add('上述进程墙钟是在本次固定测费脚本和资源条件下的实测，包含该次身份与输出验证；'
        '它不是完整研发、训练或从零构建支持资产的成本。')
    add('')
    add('## 六、逐次 GPU 峰值与进程 RSS')
    add('')
    add('单位均为字节。每场景开始前同步并重置 GPU 峰值；allocated/reserved 基线是开始计时前已有值，'
        '峰值是该场景时间窗内的绝对峰值，基线不应再次加到峰值；reserved 可保留前面场景的缓存，'
        'allocated 与 reserved 不可相加。RSS 是截至该场景读取时的进程累计最大 RSS（ru_maxrss），'
        '并不是该场景独立 RSS 或增量；每臂/轮是独立进程。')
    add('')
    add('| round | 单臂 | 场景 | GPU allocated 基线 | GPU allocated 峰值 | GPU reserved 基线 | GPU reserved 峰值 | 进程累计最大 RSS |')
    add('|---:|---|---|---:|---:|---:|---:|---:|')
    for r in (1, 2):
        for arm in ARMS:
            for row in runs[(r, arm)]['cost']['scenes']:
                add(f"| {r} | {arm} | {row['scene']} | {row['allocated_baseline_bytes']:,} | "
                    f"{row['peak_allocated_bytes']:,} | {row['reserved_baseline_bytes']:,} | "
                    f"{row['peak_reserved_bytes']:,} | {row['cpu_process_max_rss_bytes']:,} |")
    add('')
    add('## 七、V1 失败与 V2 边界')
    add('')
    add('V1 原十进程序列只完成第 1 项纯源，第 2 项含特征源在首场景 scene0552_01 的 91,978 点中'
        '有 10 个预测与 full06 参考不一致后停止；这不是“十项有两项失败”。'
        '失败耗时未纳入 V2 统计，原成功与失败产物均保留。')
    add('此前四次固定无标签探针 A1/B1/A2/B2 在预构造数据集后，各次预测、完整概率摘要及 fragment 输入/'
        'logits/softmax 摘要彼此一致并与原 source 的保存参考一致；探针有额外追踪拷贝与同步，且未重现 V1 冷路径，'
        '不是费用样本。V2 五臂均采用统一预初始化且无该追踪，30/30 次保存预测、前 16 概率和记录的完整概率 SHA '
        '与 full06 对照一致，但这仍不能唯一证明 V1 失配的根因。')
    add('依据既有失配记录 `实验记录/20261108_score_cost_failure/失配取证与固定无标签诊断.md` '
        '及 V2 固定协议；本次未重跑探针或比较缺失的完整参考概率。')
    add('')
    add('## 八、历史一次性成本与效果边界')
    add('')
    add('据既有 `实验记录/20261108_score_full/历史一次性成本口径.md`：合法支持 bank 构造墙钟 '
        '2,354.877932 秒，旧 1,720 次闭式解的支持选择 8.715660 秒，连续温度校准和 3 个全支持 B 的选择 '
        '3.646503 秒。这些是历史记录而非本次新测；支持源概率缓存可能还有未单列成本，'
        '不能假定为零，也不能把可能重叠的研究阶段相加冒称必要最小部署费用。')
    add('已有完整 312 场景结果中，原主 ReLU 对源的 HM 分别 +0.765918/+0.768267 pp，Base '
        '+0.262906/+0.244352 pp，但相对最强 linear 仅 +0.114073/+0.203143 pp，低于 +0.3 pp 附加贡献门。'
        '两个结果是同一 checkpoint/regis1 的不同推理 RNG，已有历史验证曝光；V2 的工程一致性与费用结果'
        '不代表全部研究目标已通过。本报告仅引用该已归档结果，未重复完整效果审计。')
    add('')
    add('## 九、封存索引')
    add('')
    add('| round | 单臂 | cost seal SHA-256 | 成员数 |')
    add('|---:|---|---|---:|')
    for r in (1, 2):
        for arm in ARMS:
            add(f"| {r} | {arm} | `{runs[(r, arm)]['seal_sha']}` | 12 |")
    add('')
    add('生成方式：`python -I -B score_cost/make_report_v2.py`；报告已存在时拒绝覆盖。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(add_lines) + '\n')
    print('verified cost members %d/120, seals 10/10, saved prediction/sample/hash parity %d/30' % (count, parity))
    print('three-scene online seconds source %s, feature %s, relu %s' % (base, feature, relu))
    print('round ratios ReLU/source', [relu[i]/base[i] for i in range(2)])
    print('round ratios ReLU/features', [relu[i]/feature[i] for i in range(2)])
    print('report:', REPORT)


if __name__ == '__main__':
    generate()
