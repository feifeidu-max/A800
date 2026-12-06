# N2-3D提案集合竞争

状态：真实实验完成，按固定门槛停止，原代码和结果冻结；不是当前待运行队列。

[完整执行报告](../实验记录/20261106_proposal_n2/N2执行报告.md)记录全部7分支。主候选base开发IoU+0.2231点但与same-cost greedy完全相同，7scene均零交换；简单固定分区probpool+0.2704点更高。不得通过继续调权、放宽冲突或加轮数改写该结果。

## 核心与运行入口

- `prepare_inputs.py`/`test_prepare.py`：固定7dev输入的只读冻结、原点/哈希检查、受限旧NumPy proposal解码和DC32安全CPU加载，11项服务器测试通过。
- `run_competition.py`/`test_competition.py`：一个固定加性目标、严格冲突、一次greedy＋最多20交换；四同输入普通对照与一个DCshuffle，10项服务器测试通过。
- `dispatch_stage.py`：只能手动提交prepare或probe，固定路径与源码/输入根SHA，已有job拒覆盖，不自动串任务。
- `supervise_stage.py`：单阶段只读监督。
- `summarize_result.py`：只提取完整结果，非选参。
- `pack_evidence.py`：归档源码、预测/集合、审计，prepared大数组保留远端由manifest绑定。

已完成远端根：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_proposal_20261106`，`runs/prepared`为10.2534秒冻结输入，`runs/probe`为3.9631秒全部比较。CPU4线程、无GPU；这些是缓存小验成本，不是完整模型推理时延。

## 输入及结论限制

所有原点输出保留，方法只改变每scene固定32768抽样点，域外source。完整累计base指标仅用已授权训练开发GT，不是novel/HM或盲测。extra ISB资产有预测语义过滤和按类NMS，DC32与提案同源。

旧cache的checkpoint/run历史哈希不完整，始终标`legacy_cache_provenance_partial`、formal_eligible=false。现场输入SHA、源码保序链和坐标检查不等于来源闭环。N2-MV另因RGB-D标定缺失保持blocked，本版结果不能冒称跨视图信息收益。

部署前Py3.8/NumPy序列化/timer竞态记录在[工程问题](preflight_incidents.md)，真实运行前修复并测试。方法固定计划与首次部署SHA在[实现审查](implementation_review.md)。
