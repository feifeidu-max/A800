# HOP3D 读出迁移：测试配置别名适配补充

日期：2026-11-23。此补充在本实验任何支持拟合和查询预测之前登记。v1 CPU预检19/20通过；ScanNet200 5-shot 注册1在数据集类型检查处停止，尚未进行该权重的严格加载或任何前向。

该注册原配置 `data.test.type='ScanNet200Dataset_TEST_vis'`，其余19份为标准测试类型。已读取恢复 repo 的 `pointcept/datasets/scannet.py`（SHA256 `22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934`）：可视化类继承标准测试类，额外返回 coord/color，并沿相同的增强、体素、裁剪与 post_transform 生成 fragment。现有冻结读出的 GeometryOnlyDataset 直接继承 DefaultDataset，主动移除配置中的 `type`，查询几何与常数 ignore 标签均由同一入口构造，不使用可视化附加字段。

在独立 v2 实验中，仅对 `sc200_k5_r1` 的受控配置副本把 `data.test.type` 从 `ScanNet200Dataset_TEST_vis` 改为 `ScanNet200Dataset_TEST`；用语法结构定位该字段，验证配置只发生这一字段变化，记录原始和受控配置的两份 SHA。模型结构、权重、训练设置、支持注册、数据、几何预处理、测试体素、裁剪、增强、读出与选参规则全部沿用固定协议。原始配置留在原位，原字节副本随包保存；其他19份配置不变。

v1代码、manifest、预检失败报告与所有输出均保留。v2写入 `/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2`，受控配置放 recovery repo 的 `source_hop3d_20261123_v2`。v2将重新封存来源，所有配对阶段使用同一 v2 manifest，避免跨版本借用seal。先补足严格加载，再进行四设置真实前向预检。

本次适配不依据任何查询成绩；不修改历史源成绩，不把别名检查失败报告成权重损坏。

证据：`恢复/20261123_hop3d_stage_logs_a1/stdout.txt`、`恢复/20261123_hop3d_visualization_alias_a1/stdout.txt`、原始配置副本 `恢复/20261123_hop3d_source_configs_v1/sc200_k5_r1.py`。
