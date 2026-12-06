# strict113 learned meta-router v2 训练、验证与 v1/v2 对比报告

生成时间：2026-06-22 03:33:47

## 1. 数据与防泄漏审计

- 输入文件：`outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv`。
- 训练/验证样本：113 条 QC-pass strict same-run 5ep->20ep trajectories。
- 数据来源：`source_type`={'strict_active_200_new': 96, 'existing_strict_active': 17}；reconstructed/backfill/full20-only 样本数=0。
- dataset 覆盖：{'scannetpp': 68, 'scannet200': 45}。
- shot 覆盖：{'1': 91, '5': 22}。
- split/regis 覆盖：{'regis1': 27, 'regis4': 25, 'regis3': 23, 'regis5': 21, 'regis2': 17}。
- family 覆盖：{'classwise_calibration': 32, 'expansion_cap': 30, 'reference_form': 20, 'background_cap_only': 17, 'support_balanced_lowtail': 14}。
- 禁止特征进入模型输入的数量：0。`feature_audit.csv` 证明 dataset/split/regis/pool/candidate identity、source_type、qcore、20ep HM/Base/Novel/mIoU、reference final metrics、delta_HM/base_drop/utility、budget tier label 均未作为 route-time feature。
- qcore 只作为 deployment hard mask；strict113 中 qcore 全为 1，因此没有作为普通连续特征提供信号。
- `feature_whitelists.json` 固定保存 F1-F4：F1 为 6 个 5ep flow diagnostics，F2 加入非身份 candidate/action metadata，F3 加入 support/query 无标签统计，F4 加入 short-run cost/flags。

## 2. 执行边界

- 本阶段只执行数据审计、CPU 小模型 learned-router v2 训练、评估、汇总和备份。
- 未生成新 candidate，未补跑 5ep/20ep，未启动 segmentation 训练。
- `training_manifest.json`：cpu_only=True，gpu_used=False，n_jobs=8。
- 因为 sklearn learned-router 是 CPU-only，本阶段没有伪造 GPU 负载，也没有调用 `wait_remote_experiment.py`。GPU6/7 边界未触发；GPU 训练任务才需要先确认 PID/显存/日志推进后再阻塞等待。

## 3. Group-held-out 验证协议

- outer folds：31。
- 协议分布：{'leave-one-pool-out': 17, 'leave-one-registration-out': 5, 'leave-one-family-out': 5, 'leave-one-dataset-out': 2, 'leave-one-shot-out': 2}。
- 已实现 leave-one-registration-out、leave-one-dataset-out、leave-one-family-out、leave-one-shot-out，并在条件允许时加入 leave-one-pool-out。
- 没有 random row split。预处理、缺失值填补、编码、阈值 `tau_low/tau_high` 和 uncertainty gate 均在 outer-train / inner group validation 内选择；outer held-out final results 不参与调参。

## 4. 固定模型选择

主模型：`budget_multinomial F2`。

- AUROC=0.5783，AUPRC=0.6327，ECE=0.3233。
- mean utility=-0.0014，fixed gate=-0.0014。
- top-k retention=0.7513，fixed gate=0.6638。
- base-risk=0.0048，fixed gate=0.0029。
- GPU cost proxy reduction=0.9359，fixed gate=0.8545。
- bootstrap 95% CI：utility [-0.0064, 0.0034]；top-k [0.6165, 0.8761]；base-risk [0.0026, 0.0074]。

补充模型：`budget_multinomial F1`。AUROC=0.6301，AUPRC=0.6576，utility=-0.0033，top-k=0.7126，base-risk=0.0042。

可解释模型：`shallow_tree F1`。它提供规则可解释性，但 utility/top-k 不作为主结论来源。

## 5. v1/v2/fixed gate 对比

`v1_v2_comparison.csv` 同时包含 fixed gate、v1 active96、historical all-usable96 和 v2 strict113。

- fixed gate on strict113：utility=-0.0014，top-k=0.6638，base-risk=0.0029，cost reduction=0.8545。
- v2 strict113 主模型：utility=-0.0014，top-k=0.7513，base-risk=0.0048，cost reduction=0.9359。
- 相对 fixed gate，v2 主模型给出非常小的 utility 改善、明显更高的 top-k retention 和 cost proxy reduction，同时 base-risk 更高。结论应写成 learned soft boundary 的补充证据，而不是 fixed gate 的全面替代。
- v2 strict113 比 v1/historical all-usable 更干净，因为它只使用 QC-pass same-run continuation；但样本仍只有 113 条，group-held-out 方差较大，需要保守呈现。

## 6. F1-F4 与特征来源

- F1: best=budget_multinomial, utility=-0.0033, top-k=0.7126, base-risk=0.0042, AUROC=0.6301, AUPRC=0.6576
- F2: best=budget_multinomial, utility=-0.0014, top-k=0.7513, base-risk=0.0048, AUROC=0.5783, AUPRC=0.6327
- F3: best=budget_multinomial, utility=-0.0026, top-k=0.7445, base-risk=0.0048, AUROC=0.5683, AUPRC=0.6103
- F4: best=budget_multinomial, utility=-0.0033, top-k=0.7167, base-risk=0.0049, AUROC=0.5798, AUPRC=0.6200

从模型选择看，主模型选择 F2，说明 6 个 5ep flow diagnostics 加上非身份 action 参数即可形成较强的 learned boundary；F3/F4 的额外 support/query 统计与 short-run flags 未成为主结果，降低了复杂特征依赖风险。

## 7. Worst-group 与风险审计

主模型最弱 held-out group 示例：

- leave-one-pool-out / k5_scannetpp_regis3: n=2, utility=-0.0376, top-k=1.0000, base-risk=0.0000, AUROC=NA, AUPRC=NA
- leave-one-pool-out / k1_scannetpp_regis3: n=9, utility=-0.0366, top-k=0.0000, base-risk=0.0184, AUROC=NA, AUPRC=NA
- leave-one-pool-out / k5_scannetpp_regis2: n=4, utility=-0.0226, top-k=1.0000, base-risk=0.0007, AUROC=NA, AUPRC=NA
- leave-one-family-out / classwise_calibration: n=32, utility=-0.0117, top-k=1.0000, base-risk=0.0201, AUROC=0.2857, AUPRC=0.1280
- leave-one-registration-out / regis3: n=23, utility=-0.0091, top-k=0.5000, base-risk=0.0182, AUROC=0.2232, AUPRC=0.2297

这些 worst-group 说明 learned router 不是无条件优于 fixed gate。它的价值主要体现在 top-k retention、cost proxy 和 missed-positive recovery；base-risk 需要在论文中如实报告，不能夸大为全面替代固定 gate。

## 8. fixed gate missed-positive recovery

- prediction records 数：3324。
- unique candidate 数：42。
- unique pool 数：10。
- unique family 数：5。

典型候选：

- `k1_scannetpp_regis1_c05`: pool=k1_scannetpp_regis1, dataset=scannetpp, family=support_balanced_lowtail, fixed=REJECT, delta_HM=0.0487, utility=0.0464, recovered_records=98
- `k1_scannetpp_regis1_c05__strictrep01`: pool=k1_scannetpp_regis1, dataset=scannetpp, family=support_balanced_lowtail, fixed=REJECT, delta_HM=0.0402, utility=0.0379, recovered_records=114
- `k1_scannetpp_regis1_c06`: pool=k1_scannetpp_regis1, dataset=scannetpp, family=background_cap_only, fixed=REJECT, delta_HM=0.0308, utility=0.0285, recovered_records=83
- `k1_scannetpp_regis2_c06`: pool=k1_scannetpp_regis2, dataset=scannetpp, family=background_cap_only, fixed=REJECT, delta_HM=0.0278, utility=0.0250, recovered_records=96
- `k1_scannetpp_regis1_c01`: pool=k1_scannetpp_regis1, dataset=scannetpp, family=expansion_cap, fixed=RESERVE, delta_HM=0.0277, utility=0.0254, recovered_records=73

这一部分是 learned soft boundary 最有价值的正面证据：v2 可以从固定矩形 gate 的 reserve/reject 区域中恢复一批真实 20ep 正收益候选。但报告中必须坚持 unique candidate/pool/family 去重，不能把跨 fold/跨模型 prediction records 当作独立样本。

## 9. 输出文件与模型包

远程输出目录：`outputs/meta_router/strict113_v2_training/`。

已生成：data/feature/label audit、fold manifest、model selection、decision thresholds、model predictions、overall/by-split/by-group results、calibration summary、v1_v2_comparison.csv、unique_missed_positive_v2.csv、figures/、best_model_bundle/、dependency_and_file_manifest.csv、completion_audit_summary.json 和本报告。

模型包 `best_model_bundle/` 包含：`best_model.joblib`、`preprocessor.joblib`、`feature_schema.json`、`decision_thresholds.json`、`training_manifest.json`、`model_card_zh.md`。

## 10. 最终结论

fixed gate 仍是 LiBRA-3D evaluation-free routing 可行性的核心证据。strict113 v2 learned router 进一步支持一个更柔性的命题：routing boundary 可以从历史 5ep candidate-flow 中学习，而不必固定为手工矩形。当前证据最适合作为论文补充实验：它展示了更高 top-k retention、更强 cost proxy reduction 和 42 个 unique missed-positive candidate 的恢复能力；同时必须诚实报告 base-risk 上升、worst-group 方差和 113 条样本规模限制。

推荐论文表述：fixed gate establishes a deterministic evaluation-free routing protocol; the strict113 learned meta-router provides complementary evidence that the deployment boundary can also be learned from historical 5-epoch candidate-flow trajectories, recovering positive candidates missed by the rectangular gate while preserving a low-budget routing regime.
