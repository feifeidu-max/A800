# Plan31 Strict Evidence Completion Note

生成时间：2026-07-06 18:59 CST

## 执行范围

- 当前 LiBRA/LFER 方法保持冻结：未修改候选池、router、阈值、selection rule。
- 本轮只补齐计划31中 P2 full5 的 strict evidence 缺口，并重建 P0/P1/P2/P3 对比输出。
- GPU 使用约束：只使用 4/5/6/7；最终所有 GPU 已空闲。

## GPU 负载与调度结论

- 远端一度只剩 GPU4 有负载，是因为 strict gap audit 后确认 P2 真实缺口只剩 1 条：
  `k5_scannetpp_regis5_c04`。
- GPU5 曾短暂启动 `k5_scannet200_regis2_c01`，随后核验发现已有
  `strict_active200_full20_k5_scannet200_regis2_c01` final Eval 证据，因此立即停止，避免重复训练。
- 已修正调度器 `scripts/run_plan31_strict_continuation.py`：
  - 启动前检查等价 `strict_active200_full20_*` checkpoint + final Eval；
  - 启动前检查同 candidate 是否已有运行进程；
  - 避免因命名体系不同而重复烧卡。

## 新完成的 strict evidence

候选：`k5_scannetpp_regis5_c04`

路径：
`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/plan31_strict_20260705_k5_scannetpp_regis5_c04_full20_rerun1_attempt01_bs12_chunk32768`

最终指标：

| mIoU | Base | Novel | HM |
|---:|---:|---:|---:|
| 0.4005 | 0.6346 | 0.2445 | 0.3530 |

日志证据：

- `train.log` 包含 `Eval result: Final mIoU: 0.4005, BASE: 0.6346, NOVEL: 0.2445, hm_mIoU: 0.3530`
- final checkpoint 存在：`model/regis5_model_last.pth`
- 未发现 OOM/Traceback 后的失败状态。

## 已更新文件

- `outputs/selector_baseline_p0_replay_20260705/input_snapshot/paired_5ep20ep_records_clean_remote_20260705.csv`
- 备份：`paired_5ep20ep_records_clean_remote_20260705.bak_20260706_184650.csv`
- 更新差异表：`strict_evidence_update_20260706.csv`
- strict 缺口审计：`strict_gap_audit.csv`
- 重建：
  - `outputs/selector_baseline_p0_replay_20260705/`
  - `outputs/selector_baseline_p1_regis1_20260705/`
  - `outputs/selector_baseline_p2_full5_20260705/`
  - `outputs/selector_baseline_p3_robustness_20260705/`

## 当前关键 P2 结果

LiBRA/LFER fixed full5：

| setting | HM | Route32 baseline | delta | saving vs Exhaustive |
|---|---:|---:|---:|---:|
| 1-shot ScanNet200 | 0.4027 | 0.3965 | +0.0062 | 1.6% |
| 1-shot ScanNet++ | 0.2794 | 0.2878 | -0.0084 | 21.5% |
| 5-shot ScanNet200 | 0.4472 | 0.4242 | +0.0230 | 67.3% |
| 5-shot ScanNet++ | 0.3274 | 0.3063 | +0.0211 | 51.2% |

注意：更新 `k5_scannetpp_regis5_c04` 后，ScanNet++ 5-shot 的 Exhaustive-Full 上界提高，LiBRA/LFER top1 到 Exhaustive 的 gap 变为 0.0105。

## 当前状态

- `strict_gap_audit.csv` 显示：`missing_equiv_strict_final_eval = 0`
- GPU4/5/6/7：空闲
- 无残留 `plan31_strict_20260705` / `tools/train.py` / `auto_resume_train.py` 进程
