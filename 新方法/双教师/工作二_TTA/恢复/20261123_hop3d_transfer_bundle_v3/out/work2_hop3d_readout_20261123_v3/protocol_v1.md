# HOP3D 源模型上的冻结读出迁移实验协议

登记日期：2026-11-23。登记时尚未运行本实验的支持拟合、查询预测或查询评价。目标是检验既定读出方法的收益是否依赖于双教师训练得到的源模型。本实验不重新训练源模型，不因查询成绩改变读出、模型版本或支持注册。

## 1. 研究问题与可支持的结论

将已经确定的支持集引导闭式读出完整迁移到 HOP3D 同协议复现模型，比较同一冻结模型、同次前向的原始预测与新增读出预测。该比较隔离的是读出带来的变化。

HOP3D 与双教师源共享或接近同一骨干和模型结构，因此本实验提供“跨训练来源／跨源模型”的证据，不能仅据此声称跨骨干普适。双教师训练论文目前为已投稿未发表；HOP3D 为已有方法，本实验使用本实验室的复现权重，不把复现权重描述成作者公开发布的权重。

历史论文中的 HOP3D HM（ScanNet200 1-shot/5-shot、ScanNet++ 1-shot/5-shot：43.12/44.56/31.01/34.28）只用于核对模型来源和推理一致性。本次改善必须以本次重算的配对 source 为分母，不能直接减去历史表格数字。

## 2. 四设置与模型身份

| 设置 | 类别 | 查询范围 | 注册与推理 RNG |
|---|---|---|---|
| ScanNet200 1-shot | 12 Base + 45 Novel | 312 个完整 val 扫描 | 五注册；每注册两个 RNG |
| ScanNet200 5-shot | 12 Base + 45 Novel | 312 个完整 val 扫描 | 五注册；每注册两个 RNG |
| ScanNet++ 1-shot | 12 Base + 18 Novel | 50 个原始 val 场景 | 五注册；每注册两个 RNG |
| ScanNet++ 5-shot | 12 Base + 18 Novel | 50 个原始 val 场景 | 五注册；每注册两个 RNG |

注册 N=1…5，对应支持注册种子 10N。推理 RNG 固定 20261106、20261107；支持提取与支持选参固定 20261106。每注册使用一个已训练完成的 HOP3D 最终模型，两次推理不是独立训练。

模型路径依据历史运行来源、配置及最终评测日志与历史逐注册记录确认，不根据本轮查询结果挑选。若同一注册存在多个训练版本，只能用历史来源证据判定。未能判定或模型缺失的注册标为阻塞，不能用双教师权重、其他注册或较早基线冒充。

正式运行前建立独立来源账本，记录每个 checkpoint/config 的真实路径、原字节 SHA256 和大小、历史身份的依据、支持 TXT SHA、查询几何身份以及实际模型源码 SHA。使用 strict=True，缺键、多键、形状不符均停止；模型 eval、参数 requires_grad=False，记录全部参数和 buffer 的状态指纹，在真实前向前后验证一致。模型代码即使 strict 加载通过，也须核对 HOP3D 与恢复代码的评估前向语义；不得仅凭键集相同就宣称等价。

## 3. 与既定读出保持一致的部分

继承 2026-11-09 四设置协议中的数据、支持预算、特征与源概率提取、闭式读出、支持折法、温度与融合选择。原协议及双教师封存结果保持原字节，新实验单独记录来源。

- 数据使用恢复后已核验的位置 `/chencen005/server_management/datasets/public/ScanNet200` 与 `ScanNetpp`，支持 TXT 与对应注册完全相同。查询只读 coord/color/normal，输入标签为常数 -1；查询真值仅由独立评价阶段读取。
- ScanNet200 延续 0°、0.02m 测试体素、SphereCrop 102400/all；ScanNet++ 延续 0.01m 预采样及 inverse、0.02m 测试体素和同样 crop，预测回投到 50 场景的原点轴。
- 源概率按 fragment softmax 与原 index 聚合、归一；原始 256 维特征从同次骨干前向获得，按访问次数平均并经 inverse 回投，不能由平均特征重新过分类头替代源概率。
- Novel 只使用当前 TXT 授权的类别—场景组合。Base 每类选两个物理父场景，候选顺序与既定散列规则不变，排除 val 父场景。每类最多 8 个 patch，每 patch 最多 16 个授权原点，半径 0.5m，同一 scene/point_id/label 去重，缺类即失败。

设 C 为类别数，x_i 为第 i 个支持点的 256 维特征，y_i 为其标签，g_i 为其真实物理父场景，R_c 为类别 c 的支持物理组数，n_(c,g) 为类别 c 在物理组 g 内的点数。固定权重 w_i=1/(C R_(y_i) n_(y_i,g_i))。

令 X 为支持特征矩阵，Y 为 C 类 one-hot 标签矩阵，G=Xᵀdiag(w)X、Q=Xᵀdiag(w)Y；相对正则 λ_rel∈{0.01,0.1,1}，绝对正则 λ_abs=λ_rel·trace(G)/256。以 FP64 求解 (G+λ_abs I)B=Q，B 为 256×C 的读出矩阵，I 为单位阵，求解相对残差≤1e−8。无 bias、不逐点 L2 归一、不中心化、不随机投影。

5-shot 固定整物理组留一，每类至少两个物理组，每折重算权重和岭解。1-shot 固定授权支持内部逐类坐标词典序两折，每类至少两个不同原点，每折剩余支持全类覆盖，折号不替代真实物理组。1-shot 两折有同场景相关性，源模型也曾在训练中见过支持，不能称独立房间验证。

每个 λ 的留出分数单独拟合正温度 T，使加权支持 NLL 最小；逆温度 u=1/T∈[1e−4,1e4]，沿用端点导数判定与固定 80 次二分。融合 p=(1−α)p_source+α·softmax(xB/T)，α∈{0,0.05,0.1,0.2,0.4}。按支持加权 NLL 选择，收益≤1e−12 回源，同 NLL 优先较小 α、再较大 λ。不得直接搬用双教师各注册已选的 λ/T/α/B。

α=0 精确复制原 FP32 概率；正融合按既定 FP64 运算、归一再转 FP32。非有限或零范数的查询特征行回源并计数，其他 fragment 或映射异常失败关闭。

## 4. 工程验证与运行顺序

1. 固定来源账本、代码和协议；校验配置、支持及数据身份。
2. 对全部可用注册做 CPU 严格加载；再对四设置各做真实支持与完整查询单场景 smoke，不读查询真值。核对模型前后指纹、同次特征和概率、原点轴/inverse，以及 source 与 zero_update 完全相同。
3. 构建各注册支持库，记录点数、类覆盖、重复计数、几何和授权摘要。对照既定支持选择规则的输入与结果；不同源模型的特征、概率及最终选参本来可以不同，不要求其 T/α 与双教师相同。
4. 仅在支持上运行 CPU4 选参并拟合最终 B。
5. 在每注册所有输入固定后，运行两个 RNG 的完整查询，固定 source / zero_update / raw 三支。
6. 两 RNG 的预测全部封存、成员 SHA 校验通过后，独立 CPU4 评价才可读取该注册查询真值。主控检查当前阶段通过后，再手动提交下一阶段；可将依赖均已满足的同阶段注册分批顺序运行。

每场景保存三支完整标签与原点 ID、前 16 点概率/特征、检查件与即时 SHA，不额外保存整场景查询特征或概率。失败目录保留，下一次用新 attempt。

## 5. 评价与接受口径

每 RNG 在完整查询范围累计固定 C×C confusion，ignore=-1 不作背景，union=0 的 IoU 为 0。Base 为前 12 类宏 IoU，Novel 为其余类宏 IoU，HM=2·Base·Novel/(Base+Novel)，分母为零时 HM=0；mIoU 为所有固定类的均值，Accuracy 为有效点准确率。比例以百分数报告，不平均场景 HM。

先平均同注册两个 RNG 的完整指标，再跨五注册等权平均。ΔHM 为注册内配对差再等权汇总；不得用平均 Base/Novel 反算主表 HM。保留每 RNG、每注册 source/raw 与 ΔBase/ΔNovel/ΔHM/ΔmIoU/ΔAccuracy、正收益注册数、参数选择与实际成本。

这是验证实验，不预先承诺上涨。四设置全部完成后，按实际结果限定结论；单注册上涨不能填成五注册主表，支持 NLL 改善不能替代查询 HM。若某设置不涨、回源或 Base 下降，照实报告，不因查询结果重新设候选范围、换模型或删注册。既有数据和历史验证已被使用过，不称盲测。

## 6. 资源、输出与证据

新实验根：`/chencen005/users/duqifei/work2_hop3d_readout_20261123_v1`；大产物全部放 `/chencen005`，所有代码、账本、协议、manifest 和运行输出独立且 fresh/no-overwrite，原封存代码、原结果、原 checkpoint 与原配置不改。

使用已获授权的 GPU1/GPU7；启动前核占用、真实 UUID、资源锁，进程只见单卡、逻辑 cuda:0，CUDA_DEVICE_ORDER=PCI_BUS_ID，AMP/TF32 关闭，CPU 数学线程固定 4。用户于 2026-11-23 又指定“GPU2有空则跑GPU2”；登记时三次采样 GPU2 均占 66231 MiB、剩14991 MiB，并有3%活动，故暂不采用。若之后改用 GPU2，应先建立新设备记录和新入口版本，保留此前实际设备信息。

恢复环境原安装不完整，本次允许补齐原兼容版本依赖；所有下载新建目录并验证完整性与来源，坏文件保留，不跳过哈希错误。不得为通过加载而换骨干、关闭 flash 或放宽 strict。每次真实运行记录环境版本、包来源及哈希。

只通过 `ssh a800`；不读取、复制或同步任何凭据。不杀其他进程，不按宿主机 PID 操作。不修改第一篇论文、Overleaf、投稿系统或 GitHub，不提交或推送 Git。单 Markdown 文件少于240,000字节。


---

# v2 configuration adaptation appendix (normative)

This file is the v1 fixed protocol followed by the v2 appendix. For the v2 experiment root, the appendix and the single-field test-type adaptation govern; the v1 root path in the base text is historical and is not the v2 formal root.

# HOP3D 读出迁移：测试配置别名适配补充

日期：2026-11-23。此补充在本实验任何支持拟合和查询预测之前登记。v1 CPU预检19/20通过；ScanNet200 5-shot 注册1在数据集类型检查处停止，尚未进行该权重的严格加载或任何前向。

该注册原配置 `data.test.type='ScanNet200Dataset_TEST_vis'`，其余19份为标准测试类型。已读取恢复 repo 的 `pointcept/datasets/scannet.py`（SHA256 `22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934`）：可视化类继承标准测试类，额外返回 coord/color，并沿相同的增强、体素、裁剪与 post_transform 生成 fragment。现有冻结读出的 GeometryOnlyDataset 直接继承 DefaultDataset，主动移除配置中的 `type`，查询几何与常数 ignore 标签均由同一入口构造，不使用可视化附加字段。

在独立 v2 实验中，仅对 `sc200_k5_r1` 的受控配置副本把 `data.test.type` 从 `ScanNet200Dataset_TEST_vis` 改为 `ScanNet200Dataset_TEST`；用语法结构定位该字段，验证配置只发生这一字段变化，记录原始和受控配置的两份 SHA。模型结构、权重、训练设置、支持注册、数据、几何预处理、测试体素、裁剪、增强、读出与选参规则全部沿用固定协议。原始配置留在原位，原字节副本随包保存；其他19份配置不变。

v1代码、manifest、预检失败报告与所有输出均保留。v2写入 `/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2`，受控配置放 recovery repo 的 `source_hop3d_20261123_v2`。v2将重新封存来源，所有配对阶段使用同一 v2 manifest，避免跨版本借用seal。先补足严格加载，再进行四设置真实前向预检。

本次适配不依据任何查询成绩；不修改历史源成绩，不把别名检查失败报告成权重损坏。

证据：`恢复/20261123_hop3d_stage_logs_a1/stdout.txt`、`恢复/20261123_hop3d_visualization_alias_a1/stdout.txt`、原始配置副本 `恢复/20261123_hop3d_source_configs_v1/sc200_k5_r1.py`。
