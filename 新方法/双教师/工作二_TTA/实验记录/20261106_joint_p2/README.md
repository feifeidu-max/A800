# 正式结果与证据索引

本目录对应 ScanNet200 5-shot regis1 双教师模型的推理端联合推断 P2。正式效果与机制门槛失败，停止P3。追加计时在79/312场景后主动停止，完整效率核验未完成；停止记录保存在`timing_stopped_snapshot/`，不再继续实验。

优先阅读：[P2正式实验报告](P2正式实验报告.md)。

| 文件 | 用途 |
|---|---|
| `frozen_settings.json` | 正式测试前冻结的参数、各方法开发选择与预定门槛 |
| `dev_snapshot/run.json`、`summary.json` | 12个基类开发场景、4候选、48记录及模型冻结证据 |
| `formal_snapshot/run.json` | 正式312scene×2seed×3配置，1872记录，source/resource/model哈希 |
| `formal_snapshot/gates.json` | 各自开发最优主表、同参消融、逐seed门槛；旧latency字段仅是分段参考，不能代替完整效率审计 |
| `formal_snapshot/completion_evidence.json` | 22项产物检查、接受率、纠正/改错、最差与最好案例 |
| `formal_snapshot/post_eval_analysis.json` | 对保存预测重算CM、真实错误转移、57类变化、parent-scene配对bootstrap、分项成本 |
| `formal_snapshot/manifest.json` | 支持授权、scene/class/point来源、类序、库预算和构库成本 |
| `unit_tests.json`、`environment.json` | 36项服务器测试与实际环境 |
| `raw_evidence_archive/formal_p2_evidence.tar.gz` | 全部正式逐scene记录/预测、bank、开发记录和jobs快照；无需运行或解压其中代码查看结果 |
| `raw_evidence_archive/archive_integrity.json` | 本地归档SHA、3825文件条目与1872预测SHA逐个匹配验收 |

远端主产物：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/`。

本地代码：[joint_inference](../../joint_inference/README.md)。独立审查：[final_protocol_review.md](../../joint_inference/final_protocol_review.md)。要求到证据：[执行审计](../../新计划执行审计_20261106.md)。

解释边界：这是固定checkpoint、固定5-shot注册和历史已接触的验证集上的配对研究。两个推理seed不是两个新支持trial；描述性区间也不代表五次注册泛化。指标没有达到继续条件，不追加旧模块、不通过修改报告门槛来转为成功。
