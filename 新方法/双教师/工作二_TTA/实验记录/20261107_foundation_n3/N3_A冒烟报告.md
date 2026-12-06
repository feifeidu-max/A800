# N3-A独立编码器冒烟验收

2026-11-07。**Sonata base完整单场景前向与原点映射通过，尚无分类效果结论。**

| 项目 | 实测 |
|---|---:|
| 场景 | scene0392_00 |
| 原点 | 237895 |
| 2cm网格代表点 | 160916 |
| 原点恢复特征维度 | 1088 |
| GPU前向 | 0.654835秒 |
| 整个worker含加载/预处理/保存/校验 | 13.355697秒 |
| 峰值allocated | 2468996608字节，约2.30GiB |
| 峰值reserved | 2868903936字节，约2.67GiB |
| 模型状态 | 453项state一致 |

只GPU7，单完整前向，没有crop、attention回退、GT读取或分类预测。特征无损存为`grid_feat[M,1088]`与`inverse[N]`，完整原点特征等于`grid_feat[inverse]`。grid_feat全finite，所有原点均映射且representative identity一致。

[独立CPU产物审计](smoke_attempt2/independent_audit.json)40/40检查通过，1.798秒，不重新forward：summary和6产物SHA、原coordSHA、逐点raw-grid映射（误差0）、4级poolinverse/通道、原点覆盖，以及modelbeforeafter均一致。**Sonata此encoder的BN_modules为空**，BN unchanged为空集合核验，不能表述为它含有BN层。本项目原HOP3D有BN/LN的结论不受此影响。

首轮失败仅为公开JSON多6个已证实字段导致严格全等检查失败，运行7.641秒未进入GPU前向，原记录留存[attempt1](smoke_attempt1/README.md)。第二轮严格配置适配只接受精确4unuseddecoder＋2effectivedefault，详见[配置差异](../../foundation_probe/checkpoint_config_diagnosis_v1.json)和[第二轮有效配置](smoke_attempt2/effective_config.json)。官方代码、模型权重与前向设置未改。

通过只允许继续准备N3-B。后续采用统一新scene派生seed，包含重新提取本场景，不能拿seed不同的smoke特征冒充新缓存同值结果。权重预训练曝光/额外资源仍按调研文档披露；不把冒烟性能算成整体方案时延或实验精度。
