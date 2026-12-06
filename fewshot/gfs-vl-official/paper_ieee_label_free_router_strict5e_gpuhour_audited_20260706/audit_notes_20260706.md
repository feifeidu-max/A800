# 20260706 严格审计说明

## 审计结论

本版本只把 Plan31 strict deployable top-1 结果作为主表精度结果。早期 exploratory、set-upper、per-split aggregate、upper envelope 和 oracle-like Exhaustive-Full 结果均不得写成可部署主结果。

主结果采用 Route32 clean bs12 full5 本地复现作为 GFS-VL baseline：

| setting | Route32 local baseline HM | LiBRA-3D strict top-1 HM | delta |
|---|---:|---:|---:|
| 1-shot ScanNet200 | 0.3965 | 0.4027 | +0.0062 |
| 1-shot ScanNet++ | 0.2878 | 0.2794 | -0.0084 |
| 5-shot ScanNet200 | 0.4242 | 0.4472 | +0.0230 |
| 5-shot ScanNet++ | 0.3063 | 0.3274 | +0.0211 |

因此论文主线应表述为：5-shot 结果强且稳定；1-shot 是 mixed result，其中 ScanNet200 小幅提升，ScanNet++ 是当前 deployed selector 的失败边界。不能再写“四个 setting 全部提升”。

## 已修正的不合理点

1. 主表从旧 exploratory / set-upper 口径改为 Plan31 strict deployable top-1 口径。
2. `fig_results_summary` 已重新生成，图 A/B/C 现在对应 Plan31 strict 结果，不再显示旧的全正相对增益。
3. `upper-envelope gap` 表改为审计表，明确 selected-set upper 和 exhaustive 都会读 final HM，因此只能作为 analysis reference。
4. HOP3D 保留为外部 full-training architecture-level reference。HOP3D ScanNet200 5-shot full5 HM=0.4456 使用 bs8 fallback，不能写成严格 official bs16 复现。
5. HOP3D five-config search cost 写为 estimate，不写成已测 exhaustive-best precision。
6. GW-PTv3 H-search 保留为 supplementary same-split audit，不进入 ScanNet200/ScanNet++ full5 主表。
7. 5-shot Plan31 deployed rows 多数为 `local_gfsvl_reference` fallback，因此 5-shot 精度增益应归因于 frozen candidate/reference pipeline + conservative routing，而不是声称 active non-reference route 全面胜出。
8. 保留 1-shot ScanNet++ failure case，避免被审稿人用 Plan31 CSV 反查时发现过度包装。

## 证据文件

本地证据快照位于：

`latest_results_20260706/`

关键文件：

- `plan31_comparison_summary.csv`
- `plan31_metrics_per_selector.csv`
- `plan31_metrics_per_candidate.csv`
- `plan31_oracle_compliance_audit.csv`
- `plan31_reuse_audit_full5.csv`
- `plan31_same_cost_topk_summary.csv`
- `plan31_strict_gap_audit.csv`
- `gw_four_setting_summary.csv`
- `gw_sfs_three_seed_summary.csv`

`plan31_strict_gap_audit.csv` 本地显示 strict final-eval gap 已补齐。此前远程查询出现缺失，是路径/SSH 检索问题；本版本将本地整理后的证据 CSV 随论文一起镜像到服务器，作为可复查快照。

## 论文当前叙事边界

可以主张：

- LiBRA-3D 在 strict five-epoch GPU6/7 prospective replay 中，将 candidate-specific late-stage cost 从 41.454 GPU-hours 降至 18.440 GPU-hours，节省 55.52%。
- 在 Plan31 full5 strict audit 下，5-shot 两个数据集都相对 Route32 clean bs12 full5 baseline 明显提升。
- 1-shot 结果揭示低 shot 边界：ScanNet200 小幅正向，ScanNet++ 当前部署 top-1 失败。
- 外部 HOP3D/GW 结果说明 LiBRA-3D 是 candidate-budget routing protocol，不是替代所有 full-training segmentation architecture 的万能方法。

不能主张：

- 不能说四个 setting 全部涨点。
- 不能把 selected-set upper、Exhaustive-Full、best generic selector 或 per-split aggregate 写成 LiBRA-3D deployable result。
- 不能把 GW official migration 与 ScanNet200/ScanNet++ full5 主表混合。
- 不能把 HOP3D bs8 fallback 写成 strict official bs16 结果。
- 不能把 HOP3D five-config cost estimate 写成已完成 exhaustive precision search。

## 本版本状态

- 新论文目录：`paper_ieee_label_free_router_strict5e_gpuhour_audited_20260706`
- LaTeX 已完成 `pdflatex -> bibtex -> pdflatex -> pdflatex` 编译。
- 最终 PDF：`main_libra3d_strict5e_gpuhour.pdf`
- 编译无 undefined citation/reference；剩余为 LaTeX underfull 提示，不影响当前审计版 PDF。
