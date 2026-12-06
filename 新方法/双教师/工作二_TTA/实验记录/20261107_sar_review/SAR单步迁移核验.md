# SAR 单步迁移核验

2026-11-07。仅基于既有英文论文核验和作者固定版本的 `sar.py`、`sam.py`、`main.py` 定向核对；未重新通读论文，未运行模型、GPU，未读取 GT，也未安装或执行外部代码。SAR 尚未在当前任务实跑，以下是候选，不预告收益。

## 结论与固定参数

MEMO 实际 12 dev 的 marginal HM 为 43.86025，相对 source 43.88189 为 −0.02164pp；两视图平均熵 43.86236，Adam 半学习率控制 44.07278。结果由用户提供并与已有评价摘要数值相符；该组已暴露，只否定本次固定设置。

建议下一次固定 SAR 式受限迁移：全模型 eval、使用源 BN running stats、仅全部 BN1d/LN affine 可训练，各场景从源参数和新优化器开始，所有原始 0° fragment 累积为一次场景更新，随后原 0° 配方重推。SGD `lr=0.001`、`momentum=0.9`、`weight_decay=0`，SAM `rho=0.05`、`adaptive=False`；可靠熵门 `E0=0.4 ln 57≈1.6172205`，两次均使用严格 `<`。这些构成**任务迁移**，不是官方点云配置。

选择 `0.001` 的依据是官方 `main.py` ViT 分支 `lr=(0.001/64)*bs`、默认 `bs=64`；PTv3 是 Transformer，结构上比 ResNet 更接近该分支。此仅为在两个官方学习率中固定一个有出处的起点，不意味着图像分类 batch 64 等价于点云整场一步；`0.00025` 是官方 batch ≥32 的 ResNet 分支，本次不扫。官方 SAR 的 `bs1` 特例又会乘 2，不能以「一个房间」直接类比一个官方图像 batch，更不能说 lr 已按点数标定。

## 官方代码精确行为

- [`main.py`](https://github.com/mr-eggplant/SAR/blob/20f6e24b17525f34503510afccedc0629b67b7c4/main.py)：`sar_margin_e0=0.4 ln 1000`；SAR 使用 `SAM(params, torch.optim.SGD, lr=args.lr, momentum=0.9)`。未显式传 weight decay，PyTorch SGD 默认 0。`rho` 不在 main 里设置，而来自 `sam.py` 默认。ViT 默认 bs 64 时 lr 0.001，ResNet 两分支 bs≥32 时 lr 0.00025；bs<32 时 ResNet 为 `(0.00025/64)*bs*2`，ViT 为 `(0.001/64)*bs`，`exp_type=bs1` 的 SAR 再乘 2。
- [`sar.py`](https://github.com/mr-eggplant/SAR/blob/20f6e24b17525f34503510afccedc0629b67b7c4/sar.py)：初始前向筛 `H<E0`，对选中样本 `.mean(0)` 得首次损失并反向；扰动后先取第一次选中的相同样本，再以扰动后 `H<E0` 二次筛选，第二次损失 `.mean(0)` 的分母是**最终两次均选中样本的数量**，不是第一次数量。该结果用于第二次反向与主更新；函数返回第一次前向的更新前 `outputs`，不是更新后输出。
- 若首门或第二门为空，源码对空 tensor 求 mean 得 NaN；它没有在空集时跳过反向和 `second_step` 的保护。第二次损失为 NaN 时仅跳过 EMA 更新，仍尝试反向和调用优化器，实际效果还取决于梯度及 SAM 状态；不能把它描述为可靠地保源。论文 EMA 恢复是在线机制，源码比较硬编码 0.2，且有既有记录所述的状态限制；本方案采用逐场景完整恢复，不引入跨场景 EMA。
- [`sam.py`](https://github.com/mr-eggplant/SAR/blob/20f6e24b17525f34503510afccedc0629b67b7c4/sam.py)：默认 `rho=0.05`、`adaptive=False`，首梯度全参数全局 L2 范数，扰动 `epsilon=rho*g/(||g||₂+1e−12)`；第二步先恢复再调用基础 SGD。若全部 `grad is None`，范数构造会失败；若梯度张量存在但全零，则扰动为零。源码 `second_step` 只恢复第二次 `grad` 非 None 的参数，因此中途异常或前后梯度存在性变化时不能依赖其完成恢复。
- 官方模型配置为 train；BN2d 使用当前 batch 统计并舍弃源 running stats，支持 BN2d/LN/GN affine 且过滤部分高层。当前冻结源 BN、eval、BN1d/LN 全层和单场景 episodic 更新均是外推。官方在线分类没有当前点云原点访问均衡或场景级加权筛选。

## 点云筛选、梯度和空集

令第 i 个原点访问数为 `v_i`，第 j 次片段访问的权重 `w_ij=1/(N*v_i)`，熵为 `H_ij(theta)`。两次筛选针对**同一个片段访问**，不是同一个原点聚合概率；保存首次 mask 或基于相同输入、顺序和 RNG 精确重放，不将不同视图/片段意外配对。

- 第一次 `m1_ij=1[H_ij(theta)<E0]`，`Z1=sum(w_ij*m1_ij)`，`L1=sum(w_ij*m1_ij*H_ij(theta))/Z1`。先得到全场景分母，再以所有片段累积 `L1` 梯度 g；不能按每片通过数分别 mean 后求和。
- 全场景首梯度有限后，统一在全部选定参数上加 `epsilon=0.05*g/(||g||₂+1e−12)`。第二次 `m2_ij=m1_ij*1[H_ij(theta+epsilon)<E0]`，`Z2=sum(w_ij*m2_ij)`，`L2=sum(w_ij*m2_ij*H_ij(theta+epsilon))/Z2`。分母为全场景最终通过的访问权重之和，两个 mask 和分母不求导；累积第二梯度后先恢复所有扰动参数，再在源参数处用该梯度执行一次 SGD。
- 因每原点可能有多个访问、各访问是否通过各不相同，`Z1/Z2` 是**有效访问权重质量**而非唯一原点个数或简单入选点数；该加权比官方分类样本均值多了明确的点云迁移假设。无需读 GT。
- 若 `Z1=0`：不扰动、不更新，保 source，记录 first-empty。若 `Z2=0`：无条件撤销全部扰动、弃置梯度和优化器状态、保 source，记录 second-empty。不得静默调整阈值或把 NaN 当结果。
- 有限但恰为零的真实梯度是合法结果，零扰动/零更新并记录；本设定每 scene 新 SGD、零初始 momentum、wd=0，所以零梯度不会因历史动量或衰减导致参数更新。若全部梯度为 None，需区分合法无依赖与图断裂并如实记录，不能伪装成有数值的零梯度。非有限梯度、非有限输出、错误的映射或恢复失败才作为工程失败；异常 `finally` 无条件恢复所有被扰动参数、buffers、flags、梯度和 RNG 并丢弃优化器。
- 若为了得到整场景通过质量采用无梯扫描再重放带梯前向，需保存并恢复每片 RNG，在相同参数下核对重放的概率与 mask；也可累计未归一梯度后除以全局质量。第二阶段同理。评估前每场景恢复并核验状态，不用阈值结果按 GT 筛场景。

## 固定对照与成本

保持相同 0° 分片、源模型、eval/BN、参数范围和预测封存，四个 SGD 因子臂均固定 `lr=0.001`：原熵、可靠熵-only、SAM-only、可靠熵+SAM（SAR 式）。另有同运行 source、零更新及此前较强的原熵 Adam `0.0005` 对照；所有门控和控制不允许事后扫阈值。SAM-only 不施加可靠门；可靠熵-only 不加扰动；四臂对照用于区分筛门、SAM 及交互，而不是把二者混作可靠门调参。Adam 和 SGD 的更新尺度不可直接以学习率倍数比较；记录梯度方向、实际参数位移、两门质量及无标签的预测分布变化。

理想流式实现中，SAR/SAM-only 单臂需要两轮完整场景前向及反向、一次更新后完整前向，即 **3F+2B**；先无梯扫描再重放可能增加完整前向，实际分别记录；普通和可靠熵-only 为 **2F+1B**，全消融费用与单臂部署费用分开。每场景需复核源与零更新的原点预测 parity、严格状态恢复以及 CUDA allocated/reserved 峰值、端到端墙钟。12 dev 预测全部封存后才做独立评价，按已有协议报告 Base/Novel/HM、逐场景和逐类损益，正式目标仍是双源 HM +0.5pp 且 Base≥source−0.3pp。低熵筛选可能排除少数类或强化错误多数类，这都是应观测的风险而非已被此任务证实的结论。

## 来源与范围

SAR：Shuaicheng Niu 等，*Towards Stable Test-time Adaptation in Dynamic Wild World*，ICLR 2023；[英文原论文](https://arxiv.org/abs/2302.12400)。论文及许可证等上下文沿用[既有核验](../20261107_normalization_adaptation_review/成熟归一化适配核验.md)：官方 commit `20f6e24b17525f34503510afccedc0629b67b7c4`，仓库 BSD-3-Clause。本次重新实际阅读的官方核心文件仅为上列 3 个；没有扩展其他论文、代码或数据。
