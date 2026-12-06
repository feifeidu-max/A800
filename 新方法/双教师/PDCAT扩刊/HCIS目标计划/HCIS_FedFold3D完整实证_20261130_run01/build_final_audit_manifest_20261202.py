#!/usr/bin/env python3
"""Build the frozen audit manifest (MD) from the inventory and frozen aggregates."""
import argparse
import hashlib
import json
from pathlib import Path

FAILURES = (
    ('aligned101_dualteacher_sc200_k5_r2_axisbug_attempt1', 1, '1.5 s', 57, 6,
     '查询入口读取 V2 args 中不存在的 expected_branches，AttributeError；归档后改用模块级 AXIS 字典，重跑成功'),
    ('aligned101_dualteacher_sc200_k5_r3_axisbug_attempt1', 1, '0.3 s', 57, 6, '同上，参数轴缺陷，归档'),
    ('aligned101_dualteacher_sc200_k5_r4_axisbug_attempt1', 1, '0.3 s', 57, 6, '同上，参数轴缺陷，归档'),
    ('aligned101_dualteacher_sc200_k5_r5_axisbug_attempt1', 1, '0.3 s', 57, 6, '同上，参数轴缺陷，归档'),
    ('gpu6_accel_supplement_axisbug_attempt1', None, '—', 57, 6,
     '同一参数轴缺陷的批量尝试，4 折 predict_rc=1，completed 记为 needs_review；归档保留'),
    ('full_dualteacher_sc200_k5_r3', 124, '7,090.2 s', 35, 5,
     '单任务 7,200 s 上限触发 SIGTERM，停在 310/312 场；后以 8,400 s 有界重跑于 gpu5_retry_tail 成功'),
    ('full_dualteacher_sc200_k5_r5', 124, '7,090.3 s', 35, 5,
     '同上；8,400 s 重跑后 predict_rc=0 / evaluation_rc=0'),
    ('e6_sc200_r1_dual_res35', 3, '0 s', 35, 5,
     '启动闸门拒绝：占用阈值未满足（occupancy threshold not met），未运行'),
    ('sc200_validation_try01', 3, '0 s', None, None,
     '启动闸门拒绝：GPU 忙（used 8,655 MiB / free 72,567 MiB），未运行'),
    ('scpp_active_gate_res36', 3, '0 s', 36, 7,
     '启动闸门拒绝：占用阈值未满足；即 ScanNet++ 旧跨历史硬门，未产出预测'),
    ('scpp_gate_gpu5', 1, '22.4 s', 35, 5,
     '跨历史回放一致性闸门 parity=False（旧包与新进程不逐位一致）；按设计拒绝放行，归档为诚实边界证据'),
    ('e7_bundle_replay_gpu7', 2, '33.2 s', 36, 7,
     'E7 冷包跨历史回放 0/3 逐位匹配（status=mismatch）；归档，不作为跨历史一致性证据'),
)

MATRIX_BLOCKS = (
    'E2.sc200.dual', 'E2.scpp.dual', 'E2.sc200.hop3d', 'E2.scpp.hop3d',
    'E5.sc200.fused', 'E4.scpp.dp7',
)

KEY_AGGREGATES = (
    ('E2.sc200.dual', 'e2__loso__scalar_calibrated', 'SC200 双教师 FedSGCA（LOSO）'),
    ('E2.sc200.dual', 'e2__iid__fedavg', 'SC200 双教师 FedAvg'),
    ('E2.sc200.dual', 'source_p0', 'SC200 双教师源模型'),
    ('E2.scpp.dual', 'e2__loso__iid', 'SC++ 双教师 FedSGCA（LOSO iid）'),
    ('E2.scpp.dual', 'e2__loso__one_room', 'SC++ 双教师 FedSGCA（LOSO 单房）'),
    ('E2.scpp.dual', 'e2__one_room__fedavg', 'SC++ 双教师 单房 FedAvg'),
    ('E2.scpp.dual', 'source_p0', 'SC++ 双教师源模型'),
    ('E2.sc200.hop3d', 'e2__loso__scalar_calibrated', 'SC200 HOP3D FedSGCA（LOSO）'),
    ('E2.sc200.hop3d', 'e3__batch_10', 'SC200 HOP3D 纯读出 batch10'),
    ('E2.scpp.hop3d', 'e2__loso__scalar_calibrated', 'SC++ HOP3D FedSGCA（LOSO）'),
    ('E2.scpp.hop3d', 'e3__batch_10', 'SC++ HOP3D 纯读出 batch10'),
    ('E2.sc200.dual', 'e3__batch_10', 'SC200 双教师 纯读出 batch10'),
    ('E2.scpp.dual', 'e3__batch_10', 'SC++ 双教师 纯读出 batch10'),
    ('E5.sc200.fused', 'e5__clean__raw_sgca', 'E5 融合 Clean raw'),
    ('E5.sc200.fused', 'e5__clean__loso_gate', 'E5 融合 Clean LOSO 门控'),
    ('E2.sc200.dual', 'e5__site__clean__raw_sgca', 'E5 纯读出 Clean raw'),
    ('E4.scpp.dp7', 'e4__dp_fedavg_v2__eps10', 'SC++ DP-FedAvg v2 ε=10'),
    ('E2.scpp.dual', 'e4__spectral__eps10', 'SC++ 二阶谱阻尼 ε=10'),
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short(value, size=12):
    return value[:size] if isinstance(value, str) else '—'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True)
    parser.add_argument('--frozen', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    inventory = json.loads(Path(args.inventory).read_text(encoding='utf-8'))
    frozen = json.loads(Path(args.frozen).read_text(encoding='utf-8'))
    items = inventory['items']

    seals = [item for item in items if item['name'] == 'prediction_seal.json']
    evals = [item for item in items if item['name'] == 'eval.json']
    eval_seals = [item for item in items if item['name'] == 'evaluation_seal.json']
    completed = [item for item in items if item['name'] == 'completed.json']
    provenance = {(row['block'], row['fold']): row for row in frozen['provenance']}
    aggregates = {(row['block'], row['branch']): row for row in frozen['aggregates']}

    lines = []
    add = lines.append
    add('# FedFold-3D 实验封盘总审计清单（FINAL_AUDIT_MANIFEST）')
    add('')
    add('- **生成时间**：2026-12-02（北京时间），由 `%s` 只读生成。' % Path(__file__).name)
    add('- **核验根目录**：`/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP`')
    add('- **封盘口径**：所有指标均来自「预测封条 + 独立评分」成对产物；预测封条一律 `query_labels_read=false`。')
    add('- **库存文件**：`%s`（SHA-256 `%s`）。' % (Path(args.inventory).name, sha256(args.inventory)))
    add('')
    add('## 1. 结果矩阵与封条配对')
    add('')
    add('| Block | 折 | scope | 评分 eval.json SHA-256 | 预测封条 SHA-256 | 状态 |')
    add('|---|---:|---|---|---|---|')
    for block in MATRIX_BLOCKS:
        for fold in range(1, 6):
            row = provenance.get((block, fold))
            if row is None:
                add('| %s | %d | — | — | — | **缺失** |' % (block, fold))
                continue
            add('| %s | %d | `%s` | `%s` | `%s` | %s |'
                % (block, fold, row['scope'], short(row['eval_json_sha256']),
                   short(row['prediction_seal_sha256']), row['eval_status']))
    add('')
    add('### 1.1 E6 单头查询评分源（三基座归因与 Phase1 五注册）')
    add('')
    add('| 来源 | 覆盖 | eval.json SHA-256 |')
    add('|---|---|---|')
    for item in evals:
        if item['rel_dir'] == 'e6sc200n01_evaluation':
            scopes = ', '.join('`%s`' % run.get('scope') for run in item['eval']['runs'])
            add('| `%s` | %s | `%s` |' % (item['rel_dir'], scopes, short(item['sha256'])))
        if item['root'].endswith('hcis_phase1_scpp_sealed_cpu_20261201.jX11T8Tf'):
            scopes = ', '.join('`%s`' % run.get('scope') for run in item['eval']['runs'])
            add('| `phase1_scpp_sealed_cpu/result` | %s | `%s` |' % (scopes, short(item['sha256'])))
    add('')
    add('## 2. 预测封条清单（%d 件）' % len(seals))
    add('')
    add('| scope | 分支 | 状态 | 读查询标签 | checkpoint SHA-256 | 路径 |')
    add('|---|---:|---|---|---|---|')
    for item in sorted(seals, key=lambda row: row['rel_dir']):
        seal = item.get('seal', {})
        add('| `%s` | %s | %s | %s | `%s` | `%s` |'
            % (seal.get('scope'), seal.get('branch_count'), seal.get('status'),
               seal.get('query_labels_read'), short(seal.get('checkpoint_sha256')),
               item['rel_dir']))
    add('')
    add('## 3. 独立评分封条清单（%d 件）' % len(eval_seals))
    add('')
    add('| 目录 | 状态 | GT 打开数 | SHA-256 |')
    add('|---|---|---:|---|')
    for item in sorted(eval_seals, key=lambda row: row['rel_dir']):
        seal = item.get('seal', {})
        add('| `%s` | %s | %s | `%s` |'
            % (item['rel_dir'], seal.get('status'), seal.get('gt_files_opened'), short(item['sha256'])))
    add('')
    add('## 4. 失败件与归档索引（%d 件，全部保留、从未覆盖）' % len(FAILURES))
    add('')
    add('| 目录 | 退出码 | 墙钟 | 保留期号 | 原因与处置 |')
    add('|---|---:|---:|---|---|')
    for name, code, wall, rid, gpu, reason in FAILURES:
        rid_text = '—' if rid is None else '#%s/GPU%s' % (rid, gpu)
        add('| `%s` | %s | %s | %s | %s |' % (name, '—' if code is None else code, wall, rid_text, reason))
    add('')
    add('## 5. 冻结结果总表')
    add('')
    add('- `FROZEN_RESULTS_20261202.csv`：%d 行长表（block/dataset/model_family/fold/branch/hm/base_iou/novel_iou + 两级 SHA）。' % frozen['row_count'])
    add('- `FROZEN_RESULTS_20261202.json`：%d 条五折聚合（均值/样本标准差/极值）+ 逐折 provenance + 缺失源清单。' % len(frozen['aggregates']))
    add('- CSV SHA-256：`%s`' % sha256(Path(args.frozen).with_suffix('.csv')))
    add('- JSON SHA-256：`%s`' % sha256(args.frozen))
    add('- 缺失源：%s' % ('无' if not frozen['missing_sources'] else json.dumps(frozen['missing_sources'], ensure_ascii=False)))
    add('')
    add('### 5.1 论文关键聚合（五折均值 ± 样本标准差）')
    add('')
    add('| Block | 分支 | n | HM |')
    add('|---|---|---:|---|')
    for block, branch, label in KEY_AGGREGATES:
        row = aggregates.get((block, branch))
        if row is None:
            add('| %s | `%s`（%s） | 0 | 未找到 |' % (block, label, branch))
            continue
        add('| %s | `%s`（%s） | %d | %.4f ± %.4f |'
            % (block, branch, label, row['n'], row['mean'], row['stdev'] or 0.0))
    add('')
    add('### 5.2 E1/E7 静态台账（单次实测，来源：E1 运行目录与 E7 配对回执）')
    add('')
    add('| 项目 | 数值 | 来源目录 |')
    add('|---|---:|---|')
    add('| SC200 全量折叠 HM / 历史 SGCA | 47.244450 / 47.244456（2 点翻转） | `sc200_cap*`、E1 汇总 |')
    add('| SC200 折叠峰值显存 / 耗时 | 1.67 GiB / 1,284 s（原版 19.61 GiB） | `e1_resource_batch` |')
    add('| SC200 十房三轮配对 | 99.20 s → 41.59 s（1.61 GiB，30/30 哈希全等） | `sc200_timing10_folded_stream_gpu5` |')
    add('| 显存硬限额 4/8/12 GiB | 312/312/312 全通（原版 0/15/46） | `sc200_cap4/8/12_folded_stream_gpu5` |')
    add('| SC++ 真流式 50 场 | 1,874.0 s → 1,217.0 s；回传 336.3 GB → 0；9.73 → 2.57 GiB | `scpp_stream_full_folded_stream_gpu7` |')
    add('| E7 冷启动包 | 240,964,457 B（原 241,961,697 B，净减 997,240 B） | `e7_pair_res74_20261201_run01` |')
    add('| E7 同卡同房序对照 | 3/3 逐字节全等；original 67.0 s / cold 24.7 s | `e7_pair_original_res74`、`e7_pair_cold_res74` |')
    add('| E7 跨历史回放 | 0/3（已归档，不作一致性证据） | `e7_bundle_replay_gpu7` |')
    add('')
    add('## 6. 冻结实现 SHA-256（最终三折与主评分器）')
    add('')
    add('| 文件 | SHA-256 |')
    add('|---|---|')
    for name, digest in (
            ('query_multihead_aligned_accel.py', 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'),
            ('query_p1_hop3d_aligned_res75.py', '1cf68439e15bc60aef62ba3f1fe28f6456e9908cbf10ce61e0840af49186fbaa'),
            ('launch_pool_res75.py', 'ba72bc66cb55c899fe0f3a52aa7460aa90bc3766c35ed3e47e1eebd7f1237312'),
            ('launch_pool_res74.py', '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'),
            ('evaluate_multihead_matrix.py', '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'),
            ('evaluate_phase1_scpp_sealed_cpu.py', 'a5f1e8a0cba703036f578af0a11f08086e7bb3feef6f00fc6075b9f71469f2dd')):
        add('| `%s` | `%s` |' % (name, digest))
    add('')
    add('## 7. 复现与边界')
    add('')
    add('- 预测阶段均未读取查询标签；评分阶段每场 GT 恰好打开一次（E6 SC200 为 312 次，预测先校验 2,184 份）。')
    add('- 训练侧冻结：本清单不含任何训练改动，仅冻结权重 + 封存预测的独立评分。')
    add('- 失败件仅作审计留痕，不并入任何主表；超时折次一律以有界重跑产物为准。')
    add('- 解释器口径：GPU 侧 pointcept 环境为 Python 3.8.20；CPU 评分使用系统 Python 3。')
    add('')
    Path(args.out).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'out': args.out, 'bytes': Path(args.out).stat().st_size,
                      'seals': len(seals), 'evals': len(evals),
                      'evaluation_seals': len(eval_seals), 'completed': len(completed)},
                     ensure_ascii=True))


if __name__ == '__main__':
    main()
