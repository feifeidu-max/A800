# LiBRA-3D learned meta-router active 5ep/20ep 数据扩充报告

## 当前状态
- active queue 已生成 96 个候选；Batch 1=32，Batch 2=32，Batch 3=32。
- 队列覆盖 20 个 pool、5 个 family；GPU 推荐分布为 {'6': 58, '7': 38}。
- acquisition 类别分布：{'B': 24, 'C': 14, 'D': 51, 'F': 7}。
- paired_5ep20ep_records 当前共有 96 行，状态分布为 {'meta_backfill_full20': 4, 'meta_backfill_full20_no5epckpt': 22, 'not_executed_evidence_missing': 25, 'short5_only_missing_full20': 5, 'success': 40}。
- 其中 active continuation 完整成功 40 条；基于原始 candidate-pool full20 证据回填 26 条；仅有 short5 证据但缺少 full20 指标 5 条；当前未发现可回填执行证据 25 条。
- queue manifest 中记录的 selected_pools 数量为 20。

## 候选选择规则
- 没有随机抽样，也没有用未标注 candidate 的 final HM/IoU 排序。
- 排序只使用 5epoch 可获得的 probability/logit-flow diagnostics、fixed-gate replay 决策、learned score、learned uncertainty、boundary violation 和 coverage balancing。
- 优先覆盖 fixed gate reject/reserve 但 learned router 看好的候选、near-boundary 候选、learned-router 不确定候选，以及 family / dataset / shot / regis 覆盖不足的候选。

## GPU 与等待策略
- 实验阶段严格只使用 GPU6 和 GPU7；启动训练前先确认真实 GPU 负载，再使用 wait_remote_experiment.py 阻塞等待。
- 启动训练后，先用 nvidia-smi、训练进程和 auto_resume_train.py --status 确认 GPU6/7 存在真实训练负载，再使用 wait_remote_experiment.py 阻塞等待。
- wait_remote_experiment.py 若返回 state=running 只表示仍在运行，不视为完成；若返回 state=stopped 或 GPU 空闲，需要立即检查 supervisor_state 和 train.log。

## 断点恢复与候选级存档
- 不再手工逐个挂任务；run_active_5ep20ep_chain.py 会按 Batch 队列自动推进。
- 每个 candidate 都独立保存 supervisor_state、attempt_dir、train.log、checkpoint、paired record 行。
- 额外的 candidate 级归档写入 outputs/meta_router/active_5ep20ep/artifacts/<candidate_id>/，包含 queue_row、meta_row、latest_record、latest_status、history.jsonl、train tail 和 SUCCESS.flag。
- 因此即使某条任务链崩溃，也只需要重启 chain 脚本；脚本会跳过 success、接管 running，并从下一个 pending candidate 继续，不需要从头重跑整条链。

## 已完成 active continuation records
- k1_scannet200_regis1_c01: HM=0.4098, Base=0.6946, Novel=0.2906, mIoU=0.3757, delta_HM=0.0171, utility=0.014835139.
- k1_scannet200_regis1_c04: HM=0.3898, Base=0.6887, Novel=0.2718, mIoU=0.3596, delta_HM=-0.009, utility=-0.011686111.
- k1_scannet200_regis1_c05: HM=0.4085, Base=0.6979, Novel=0.2888, mIoU=0.3749, delta_HM=nan, utility=nan.
- k1_scannet200_regis1_c06: HM=0.4055, Base=0.7039, Novel=0.2848, mIoU=0.373, delta_HM=0.0164999999999999, utility=0.0139101389999999.
- k1_scannet200_regis1_c07: HM=0.4102, Base=0.6988, Novel=0.2902, mIoU=0.3763, delta_HM=0.0171, utility=0.014835139.
- k1_scannet200_regis2_c01: HM=0.4023, Base=0.6969, Novel=0.2827, mIoU=0.3699, delta_HM=nan, utility=nan.
- k1_scannet200_regis2_c02: HM=0.4035, Base=0.6904, Novel=0.285, mIoU=0.3704, delta_HM=nan, utility=nan.
- k1_scannet200_regis2_c05: HM=0.3984, Base=0.6902, Novel=0.28, mIoU=0.3664, delta_HM=nan, utility=nan.
- k1_scannet200_regis2_c06: HM=0.3969, Base=0.6923, Novel=0.2782, mIoU=0.3654, delta_HM=nan, utility=nan.
- k1_scannet200_regis2_c07: HM=0.4086, Base=0.6956, Novel=0.2892, mIoU=0.3748, delta_HM=-0.006, utility=-0.008264861.
- k1_scannet200_regis3_c01: HM=0.417, Base=0.6988, Novel=0.2971, mIoU=0.3817, delta_HM=nan, utility=nan.
- k1_scannet200_regis3_c02: HM=0.406, Base=0.6976, Novel=0.2863, mIoU=0.3729, delta_HM=nan, utility=nan.
- k1_scannet200_regis3_c05: HM=0.411, Base=0.6937, Novel=0.292, mIoU=0.3765, delta_HM=nan, utility=nan.
- k1_scannet200_regis3_c06: HM=0.4099, Base=0.695, Novel=0.2906, mIoU=0.3758, delta_HM=nan, utility=nan.
- k1_scannet200_regis3_c07: HM=0.4173, Base=0.6943, Novel=0.2983, mIoU=0.3817, delta_HM=-0.0061, utility=-0.008364861.
- k1_scannet200_regis4_c04: HM=0.3847, Base=0.6864, Novel=0.2673, mIoU=0.3555, delta_HM=nan, utility=nan.
- k1_scannet200_regis4_c05: HM=0.3886, Base=0.7003, Novel=0.2689, mIoU=0.3597, delta_HM=nan, utility=nan.
- k1_scannet200_regis4_c06: HM=0.3892, Base=0.6969, Novel=0.27, mIoU=0.3599, delta_HM=nan, utility=nan.
- k1_scannet200_regis4_c07: HM=0.3898, Base=0.6997, Novel=0.2701, mIoU=0.3606, delta_HM=-0.0060999999999999, utility=-0.0083648609999999.
- k1_scannet200_regis5_c01: HM=0.3903, Base=0.6962, Novel=0.2711, mIoU=0.3606, delta_HM=nan, utility=nan.
- k1_scannet200_regis5_c02: HM=0.3978, Base=0.6932, Novel=0.279, mIoU=0.3662, delta_HM=-0.0023, utility=-0.004564861.
- k1_scannet200_regis5_c05: HM=0.4022, Base=0.6931, Novel=0.2833, mIoU=0.3696, delta_HM=nan, utility=nan.
- k1_scannet200_regis5_c06: HM=0.3868, Base=0.6904, Novel=0.2686, mIoU=0.3574, delta_HM=nan, utility=nan.
- k1_scannet200_regis5_c07: HM=0.4088, Base=0.7086, Novel=0.2873, mIoU=0.376, delta_HM=-0.0137, utility=-0.016839861.
- k1_scannetpp_regis1_c01: HM=0.2862, Base=0.6368, Novel=0.1845, mIoU=0.3655, delta_HM=0.0267, utility=0.024435139.
- k1_scannetpp_regis1_c03: HM=0.2531, Base=0.5771, Novel=0.1621, mIoU=0.3281, delta_HM=0.0321, utility=0.029835139.
- k1_scannetpp_regis1_c04: HM=0.2412, Base=0.594, Novel=0.1513, mIoU=0.3284, delta_HM=0.0232, utility=0.0170101389999999.
- k1_scannetpp_regis1_c06: HM=0.2893, Base=0.6515, Novel=0.186, mIoU=0.3722, delta_HM=0.0122999999999999, utility=0.0100351389999999.
- k1_scannetpp_regis1_c07: HM=0.2817, Base=0.6286, Novel=0.1815, mIoU=0.3603, delta_HM=0.0559, utility=0.053635139.
- k1_scannetpp_regis2_c02: HM=0.3008, Base=0.638, Novel=0.1968, mIoU=0.3732, delta_HM=nan, utility=nan.
- k1_scannetpp_regis2_c04: HM=0.2581, Base=0.6095, Novel=0.1637, mIoU=0.342, delta_HM=nan, utility=nan.
- k1_scannetpp_regis2_c05: HM=0.3031, Base=0.6416, Novel=0.1984, mIoU=0.3757, delta_HM=nan, utility=nan.
- k1_scannetpp_regis2_c07: HM=0.2731, Base=0.618, Novel=0.1753, mIoU=0.3524, delta_HM=-0.0139999999999999, utility=-0.0184398609999999.
- k1_scannetpp_regis3_c03: HM=0.2992, Base=0.6154, Novel=0.1976, mIoU=0.3647, delta_HM=nan, utility=nan.
- k1_scannetpp_regis3_c06: HM=0.3001, Base=0.6385, Novel=0.1961, mIoU=0.3731, delta_HM=nan, utility=nan.
- k1_scannetpp_regis3_c07: HM=0.3074, Base=0.637, Novel=0.2026, mIoU=0.3763, delta_HM=-0.0784, utility=-0.089664861.
- k1_scannetpp_regis4_c03: HM=0.2745, Base=0.6263, Novel=0.1758, mIoU=0.356, delta_HM=nan, utility=nan.
- k1_scannetpp_regis5_c05: HM=0.2921, Base=0.6134, Novel=0.1917, mIoU=0.3604, delta_HM=nan, utility=nan.
- k1_scannetpp_regis5_c06: HM=0.3067, Base=0.6427, Novel=0.2014, mIoU=0.3779, delta_HM=nan, utility=nan.
- k1_scannetpp_regis5_c07: HM=0.2925, Base=0.6348, Novel=0.1901, mIoU=0.3679, delta_HM=-0.0137999999999999, utility=-0.0181398609999999.

## 终态分类
- active continuation 成功：40。
- 原始 candidate-pool full20 证据回填：26。
- 只有 short5 证据、缺少 full20 指标：5。
- 未发现 active 或原始 full20 执行证据：25。
- meta_backfill_full20: 4 条；示例：k1_scannet200_regis4_c02, k1_scannetpp_regis4_c07, k1_scannetpp_regis3_c02, k1_scannetpp_regis4_c02。
- meta_backfill_full20_no5epckpt: 22 条；示例：k5_scannet200_regis1_c04, k5_scannet200_regis1_c05, k5_scannet200_regis1_c06, k5_scannetpp_regis1_c04, k5_scannetpp_regis1_c05, k5_scannet200_regis3_c05, k5_scannetpp_regis3_c05, k5_scannetpp_regis4_c06。
- short5_only_missing_full20: 5 条；示例：k1_scannetpp_regis3_c05, k1_scannetpp_regis5_c02, k1_scannetpp_regis2_c06, k1_scannetpp_regis4_c05, k1_scannetpp_regis5_c01。
- not_executed_evidence_missing: 25 条；示例：k5_scannetpp_regis1_c06, k5_scannet200_regis2_c04, k5_scannet200_regis2_c05, k5_scannet200_regis2_c06, k5_scannetpp_regis2_c04, k5_scannetpp_regis2_c05, k5_scannetpp_regis2_c06, k5_scannet200_regis3_c04。

## 初步 5ep 信号观察
- 当前 active queue 中可用的 5ep 信号包括 delta_novel_mass_5ep、delta_entropy_5ep、delta_abs_margin_5ep、base_to_novel_ratio_5ep、high_conf_base_flip_ratio_5ep 和 disagreement_ratio_5ep。
- 这些信号是 learned meta-router 的输入；20ep HM/Base/Novel/mIoU、delta_HM 和 utility 只作为离线标签，不会泄漏到 route-time feature。
- 当前已经形成 40 条 active continuation 成功样本，可直接用于 learned-router 的 5ep-to-20ep 监督建模；额外 26 条 full20 证据可作为扩展分析参考，但需在使用时显式区分 active continuation 与原始池内回填来源。

## 下一步
- 若目标是严格完成 96 条 active continuation paired records，则仍需为 short5_only_missing_full20 和 not_executed_evidence_missing 这两类候选补跑 active continuation。
- 若目标转为数据集收束与路由训练，可直接基于当前 40 条 active success 样本启动 learned router 重训，并把 meta_backfill_full20 样本作为单独来源做消融。
