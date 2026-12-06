# 选择性支持纠错：新版本实现

对应[最新失败复盘与重设计](../第二工作失败复盘与实验重设计_20261106.md)。本目录独立于旧`joint_inference/`，旧P2失败和计时停止记录保留。

**执行状态：D1完成且候选召回改善，D2四个新候选全未合格，当前版本停止。** 未生成解锁freeze，D3/D4未运行。服务器68项测试通过，812个保存预测/288组指标独立重算一致；测试通过不改变负结论。详见[执行报告](../实验记录/20261106_selective_d1/D1_D2执行报告.md)。

- `coverage_memory.py`：相同合法支持场景和每(scene,class)真实unique预算，旧控制点与新特征覆盖点共用本次同一前向。另输出保留旧空间patch布局的legacy库供原B1–B4。
- `evidence_solver.py`：按类别/物理场景折叠支持相似度，固定6类候选含原类，双侧Q25间隔，逐点有界残差和精确回退；纯推理函数不接GT。
- `cache_development.py`：仅指定开发分区，先原点特征/概率/候选证据存盘并SHA核验，后读允许base目标。锁定验证需冻结文件解锁。
- `diagnose_candidates.py`：从缓存评估12类候选及原模型错误点的替代类召回，CPU统计。
- `select_development.py`：有限4结构×4设置，8类fold校准与选择，强simple/source控制和原B1–B4分别选参；不读取val或锁定分区预测。
- `stage_jobs.py`：手动单阶段启动、独立日志与启动参数快照、旧GPU7锁、D1–D3累计7200秒GPU墙钟预算。超预算正常终止自身任务组，不启动下一阶段。
- `supervise.py`：只读单阶段阻塞监督，SSH中断重入，终态才唤醒助手。

远端：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/`。

阶段手动执行：`python code/stage_jobs.py tests|bank|dev|selection|locked`。没有自动pipeline；`locked`须在选定一套方案后才运行。当前尚未增加D4正式调度，只有D3实际通过后再实施并验证，避免提前铺开无效实验。

验收和当前状态见[新设计执行审计](../新设计执行审计_20261106.md)。实现/测试/manifest只是协议证据，不代表方法有效。D1–D3若失败就按设计停止，不追加完整时延实验。
