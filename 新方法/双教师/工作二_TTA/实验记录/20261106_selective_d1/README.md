# 新版本原始结果索引

本轮实际执行D1–D2并按预定门槛停止。优先阅读[D1–D2执行报告](D1_D2执行报告.md)，要求到证据见[执行审计](../../新设计执行审计_20261106.md)。

| 文件/目录 | 作用 |
|---|---|
| `bank_snapshot/` | 三个实际支持库、完整manifest和构库run |
| `bank_verification.json` | 两库同预算、共享点特征、类覆盖与分组隔离的独立核验 |
| `bank_preflight.json` | 真实旧库输入兼容与服务器32项构库/证据测试 |
| `unit_tests.json`、`tests.log` | 第一次完整服务器测试3项fixture路径ERROR，保留原始失败 |
| `dev_snapshot/unit_tests_v2.json` | 修复后服务器68项全通过 |
| `dev_snapshot/run.json`、`dev.json`、`dev.log` | 7场景缓存、模型不变、资源身份与417.938秒任务墙钟 |
| `d1_candidates.json` | 真实开发候选覆盖和错误点替代类召回，不能当分割收益 |
| `selection_snapshot/` | 4候选与8控制的全部开发统计、选择决策、日志和CPU任务墙钟 |
| `execution_audit.json` | 25项真实核验，812预测SHA及288组指标独立重算；无freeze/locked/formal |
| `raw_evidence_archive/decision_evidence.tar.gz` | 所有812个D2决策预测、评估GT、库、清单、日志、汇总 |
| `raw_evidence_archive/development_evidence.tar.gz` | 开发原模型预测、候选证据和commit；不含大query.npz |
| `raw_evidence_archive/archive_integrity.json` | 两归档内容哈希逐项核验及未本地下载的query哈希 |

完整原点特征/概率/坐标缓存未删除，保存在远端：
`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev/scenes/<scene>/query.npz`。

本地归档均作为数据存放，不解压执行其中脚本。所有原始run仍保留失败与停止历史，不覆盖为成功。D3与正式D4没有产物，因为新候选没有取得准入资格；不把未运行事项写成通过。
