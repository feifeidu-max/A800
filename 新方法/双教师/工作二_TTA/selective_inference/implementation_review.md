# 新版本开发前独立审查

2026-11-06，独立只读审查`cache_development.py/select_development.py/evidence_solver.py`、最新设计与执行审计，未运行GPU或修改文件。

发现1项D3前阻塞：原`verify_freeze`只核bank/split/model/scenes，未核冻结代码和seed。D2后若修改evidence或换seed，仍可能解锁锁定验证。当前尚未启动开发/锁定查询，所以在真实query前修复，不混合已运行结果。

修复要求：

- freeze中`seed`与`seeds=[seed]`匹配实际调用；`eligible=true`及`decision=qualified_for_locked_validation_only`。
- 非空`source_sha256/code_sha256`包含当前实际路径的cache/evidence/select、指定旧feature_io/joint_solver/dev_candidates；缺失、冲突、路径替换或hash变化均拒绝。
- 在任何锁定query geometry hash/read和FrozenExtractor构造之前校验。
- 绑定bank/split/model/scenes的已有检查保留。

本轮其余静态核查未发现阻塞：12基类合法目标过滤/物理组隔离、缓存先保存后GT、双侧Q25、逐点log3上限、fold8类MAD及held4隔离、候选与对照资格区别、同actual-node预算和无GT配额。这个结论不代替真实cache/指标验证，也不覆盖尚未实现的D3验收器。

首次服务器测试62项中3项因本地/远端fixture路径不同报错，已另外保留[失败日志](../实验记录/20261106_selective_d1/tests.log)。修复后的实际结果另记，不覆盖首次失败。
