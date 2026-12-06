# 失败诊断的新增证据索引

2026-11-06。以下是用户要求分析P2失败后新增的CPU诊断，全部独立于旧正式预测与冻结设置；没有重新启动GPU实验或修改模型参数。

| 产物 | 输入与范围 | 用途与限制 |
|---|---|---|
| `failure_decision_diagnosis.json` | 两个种子、312场景保存预测、评估GT | 统计真实改判方向、纠正/损伤、与各自开发最优对照是否一致。只作事后解释，没有生成新预测或测试GT规则 |
| `support_memory_diagnosis.json` | 已授权memory中的7135个独立scene-point-class节点 | 排除同物理场景后的支持库最近邻、top6节点/类覆盖和错误类。不是正式query精度；support已进入原编码器训练 |
| `head_coordinate_probe.json` | 同一memory、冻结checkpoint中的归一化base/novel bases | 固定三种度量的CPU探索，未运行模型forward。原cosine、signed projection cosine、signed projection全库MAD距离；没有明显整体改善，不推进为主方法 |

`head_coordinate_probe.json`的MAD使用全支持库无标签尺度，含被诊断节点的特征，因此它不是严格留组拟合的验证；只能作明确标注的探索性负结果。若以后正式检验此度量，必须每次只用未留出物理场景拟合尺度。变换是固定线性坐标，不能重建非线性分类头/softmax后的片段平均。

所有脚本位于`../../joint_inference/`：`diagnose_saved_decisions.py`、`diagnose_support_memory.py`、`probe_head_coordinates.py`。每份JSON保存脚本和输入SHA。诊断没有改写旧`gates.json`或正式主表。

新增开发协议缺口见[追加审计](../../joint_inference/development_protocol_addendum.md)：4个基类没有开发GT；3组完整库/开发物理场景重叠，其中实际base开发库1组。旧扫描ID不重叠不能解释为物理场景留出。

新研究设计见[失败复盘与实验重设计](../../第二工作失败复盘与实验重设计_20261106.md)。
