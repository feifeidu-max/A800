# N11-A：原末线性层实际隐藏特征的无真值冒烟

2026-11-07。**在首次N11模型运行前固定。** 本阶段只核原分类头数据接口与数值路径，不拟合、不估协方差、不积分后验、不读评价标签。N8/N9/N10及分类头Gram修正的停止决定不变。

## 目的与监督边界

待研究的新机制是：只在原分类头最后两个线性层上，用合法训练侧支持建立明确先验下的MAP及局部高斯后验，再比较同一MAP的点预测与联合参数后验边际预测。该适配不是直接复现BayesVLM，也不搬用其CLIP/SigLIP协方差或用过验证标签选取的超参数。

本阶段仅验证这项研究的必要输入是否能正确捕获。source本身已训练见过支持，未来整物理房间留出只隔离新模块，不称encoder-unseen或盲测。现有N7平均特征缓存不能恢复逐片段非线性隐藏特征、softmax与原index聚合，禁止替用。

## 冻结原模型

- checkpoint SHA256：`9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65`。
- config SHA256：`4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2`。
- 参数与buffers SHA256：`a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b`。
- FrozenExtractor SHA256：`1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360`。
- 合法bank SHA256：`0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a`；manifest SHA256：`ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42`。

模型eval、所有参数冻结，只用GPU7、4 CPU线程。原head最后层实际索引`classifier[4]`与`classifier_n[4]`，均为无bias的256→1，共512参数；前两层Linear/ReLU仍使用原权重。此阶段不修改任何参数。

## 固定场景与原路径

按冻结bank场景字典序第一项选择`train/scene0000_00`，只作工程选择，不按类别/精度选择。使用完整官方source recipe：2cm test GridSample轮换、SphereCrop(all)、单0度增强、color+normal、每fragment softmax后按原index累加并归一。源seed=20261106，场景seed=`stable_seed(20261106,"train","scene0000_00")`，恢复Python/NumPy/Torch CPU/目标CUDA RNG。

只从bank解压scene/point_id/coord，不解压label/patch/feature。原始场景仅读coord/color/normal，并在读取前后核SHA；transform中的segment为全−1占位，进模型前去掉标签字段并检查白名单。禁止读segment200.npy或任何评价标签。

每fragment仅一次完整模型前向。根据fragment原index与本场景bank中心point_id交集取local_rows，不重新选支持。两个末层pre-hook先view，再index_select，仅复制被选中的实际隐藏特征：

- base `[M,12,256]`。
- novel 原输入 `[N,46,256]`，保存时去掉背景列，得到`[M,45,256]`。
- 官方同次输出selected logits `[M,57]`。

M=0仍允许记录空数组并校验hook恰一次，不跳过source覆盖。不得clone完整N的全部隐藏特征，不能调用完整model第二次，不用两射线重构代换原实际输入。

## 预定工程硬门

1. 两个末层与model hook各恰好一次，形状/原点身份有限且完整，空行情况合法。
2. 仅调用原末层线性层重演selected logits。逐元素采用首次运行前固定的`atol=1e−5, rtol=1e−5`，因为selected GEMM行数改变可能有有限精度差；同时argmax分歧必须为0、softmax最大绝对误差≤1e−5。失败不在结果后放宽容差。
3. 被选支持中心的各次访问保存真实hidden/logits与fragment_index/原point_id/localrow；支持每点访问至少一次。支持访问softmax聚合与完整source原index聚合抽取同一点的结果最大误差≤1e−6，且argmax全同。
4. 全部原始场景点至少访问一次，不以只覆盖支持中心替代官方完整source路径。当前外部映射为identity；如配置产生其他映射必须真实校验，不能猜逆映射。
5. 前后模型参数/buffers及输入文件SHA不变；source场景RNG恢复，重演不额外消耗RNG或改backend；无GT路径检查通过。
6. 原始actual-hidden、逐片段parity、访问计数、模型/输入身份、运行费用保存并封存后，才写smoke_passed=true。

保留完整512末线性权重和必要原型/前层head状态便于以后复核，不在此阶段拟合/降维。两射线代数给出的≤114是似然/预测作用子空间上界，不能把加正先验后的512维协方差称为低秩；任何后续压缩都须另证对实际fragment logits和联合跨类别协方差等价。

## 预算与后续门

本次内层墙钟**180秒**、外层**210秒**，只运行一次固定场景的无真值工程冒烟。fresh attempt目录、固定代码SHA和独立owned child清理；不得覆盖运行中代码。逐片段提交进度与必要证据，避免场景末才保存导致失败无从定位；成本单列source前向、捕获、重演、聚合、I/O、初始化及总墙钟。

任一工程门失败即停止本次推进，保存错误回执；仅有明确可证实现错误时可保留失败attempt后按原科学规则修工程。超时不自动扩时。成功只说明接口可用，不构成方法效果；不能自动启动完整支持缓存或MAP。

只有A通过并核验保存证据后，才冻结后续合法支持MAP/Laplace的先验、似然权重、收敛/预算、联合积分规则、MAP/独立方差等强控制及效果门。正式两seed HM≥+0.5pp、Base≥−0.3pp、超过最强合法同资源对照≥+0.3pp的目标保持不变。
