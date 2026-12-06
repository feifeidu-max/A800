# P1 regis1 selector baseline report

生成时间：2026-07-06T18:49:46+08:00

## Scope
- 当前 LiBRA/LFER 方法冻结；本阶段只补齐对比实验和复用审计，不改候选池、不改阈值。
- `deployed_top1` 为不读 final HM/IoU 的可部署口径；`selected_set_best` 为事后集合上界，只作审计。

## LiBRA/LFER
- 1-shot scannet200: top1 HM=0.4055, set-upper HM=0.4098, Route32=0.3965, top1 delta=+0.0090, saving=-12.5%.
- 1-shot scannetpp: top1 HM=0.2585, set-upper HM=0.2585, Route32=0.2878, top1 delta=-0.0293, saving=49.6%.
- 5-shot scannet200: top1 HM=0.4444, set-upper HM=0.4444, Route32=0.4242, top1 delta=+0.0202, saving=67.3%.
- 5-shot scannetpp: top1 HM=0.3381, set-upper HM=0.3381, Route32=0.3063, top1 delta=+0.0318, saving=49.2%.

## Strong Selector Baselines
- 1-shot scannet200: best generic top1 = ConfidenceOnly HM=0.4102; LiBRA/LFER - best generic = -0.0047.
- 1-shot scannetpp: best generic top1 = InfoMax HM=0.2862; LiBRA/LFER - best generic = -0.0277.
- 5-shot scannet200: best generic top1 = InfoMax HM=0.4352; LiBRA/LFER - best generic = +0.0092.
- 5-shot scannetpp: best generic top1 = LF_PASHA_LossCurve HM=0.3103; LiBRA/LFER - best generic = +0.0278.

## Exhaustive Gap
- 1-shot scannet200: top1 gap to Exhaustive=0.0047, set-upper gap=0.0004.
- 1-shot scannetpp: top1 gap to Exhaustive=0.0308, set-upper gap=0.0308.
- 5-shot scannet200: top1 gap to Exhaustive=0.0005, set-upper gap=0.0005.
- 5-shot scannetpp: top1 gap to Exhaustive=0.0000, set-upper gap=0.0000.

## Reuse Audit
- 复用状态分布：{'reused_existing_active_success': 10, 'reused_reconstructed_metric_evidence': 10}
- full20 checkpoint 路径未统一可验证的记录数：10；这些记录只作为 `reused_reconstructed_metric_evidence` 或 metric-evidence audit 使用。

## Decision
- P1 gate：LiBRA/LFER top1 高于 Route32 的 regis1 settings = 3/4；平均节省 = 38.4%。
- 结论：P1 不是无条件通过。1-shot ScanNet++ top1 与 1-shot ScanNet200 成本口径是主要弱点；后续 full5/P3 应作为审计补充，而不是宣称 P1 已强通过。
