# P2 full5 selector baseline report

生成时间：2026-07-06T18:49:46+08:00

## Scope
- 当前 LiBRA/LFER 方法冻结；本阶段只补齐对比实验和复用审计，不改候选池、不改阈值。
- `deployed_top1` 为不读 final HM/IoU 的可部署口径；`selected_set_best` 为事后集合上界，只作审计。

## LiBRA/LFER
- 1-shot scannet200: top1 HM=0.4027, set-upper HM=0.4096, Route32=0.3965, top1 delta=+0.0062, saving=1.6%.
- 1-shot scannetpp: top1 HM=0.2794, set-upper HM=0.3048, Route32=0.2878, top1 delta=-0.0084, saving=21.5%.
- 5-shot scannet200: top1 HM=0.4472, set-upper HM=0.4472, Route32=0.4242, top1 delta=+0.0230, saving=67.3%.
- 5-shot scannetpp: top1 HM=0.3274, set-upper HM=0.3274, Route32=0.3063, top1 delta=+0.0211, saving=51.2%.

## Strong Selector Baselines
- 1-shot scannet200: best generic top1 = EntropyOnly HM=0.4047; LiBRA/LFER - best generic = -0.0020.
- 1-shot scannetpp: best generic top1 = InfoMax HM=0.2997; LiBRA/LFER - best generic = -0.0203.
- 5-shot scannet200: best generic top1 = InfoMax HM=0.4328; LiBRA/LFER - best generic = +0.0144.
- 5-shot scannetpp: best generic top1 = LossCurve HM=0.3300; LiBRA/LFER - best generic = -0.0026.

## Exhaustive Gap
- 1-shot scannet200: top1 gap to Exhaustive=0.0070, set-upper gap=0.0001.
- 1-shot scannetpp: top1 gap to Exhaustive=0.0316, set-upper gap=0.0062.
- 5-shot scannet200: top1 gap to Exhaustive=0.0001, set-upper gap=0.0001.
- 5-shot scannetpp: top1 gap to Exhaustive=0.0105, set-upper gap=0.0105.

## Reuse Audit
- 复用状态分布：{'reused_reconstructed_metric_evidence': 48, 'reused_existing_active_success': 41, 'reused_existing_metric_evidence': 7}
- full20 checkpoint 路径未统一可验证的记录数：55；这些记录只作为 `reused_reconstructed_metric_evidence` 或 metric-evidence audit 使用。

## Decision
- 本阶段使用 full5 已有证据做补齐审计；若论文主张部署效率，应优先引用 deployable top1 口径，并把 set-upper 标为 analysis-only。
