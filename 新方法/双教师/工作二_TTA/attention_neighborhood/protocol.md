# N8：共享一次 QKV 的末层几何邻域重建探针

2026-11-07。状态：在首次 N8 模型运行与效果评价前固定本协议；先做无真值工程冒烟，通过后才手动启动既有开发集探针。研究尚未成功。N1–N7 的停止决定不变。

## 假设与边界

待证伪假设：源 PTv3 最后一个高分辨率注意力块的序列分窗限制，可能阻断部分有用的近距离几何交互；在保留同一次源前向前缀、QKV、末块残差/MLP 与学习分类头的情况下，仅重建此层的注意力邻域，能产生净语义纠错。

这是一项冻结模型内部算子的推理干预。输入仍是源模型已见的 XYZ、RGB、normal，没有新增传感器观测。它不等于已经证明新增信息、原创算法或消除全部窗口边界。从 1024 键改为最多 64 键会改变 softmax 归一化和下游特征分布，可能直接损害原分类头；本轮不通过训练、融合或后置温度挽救。

本轮不恢复多次完整前向投票、旧图平滑、N7 校准，也不修改第一工作论文、Overleaf、投稿系统或 GitHub。当前无方法精度结果。

## 冻结身份与插入点

- 源 checkpoint SHA256：`9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65`。
- 源 config SHA256：`4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2`。
- 参数及 buffers SHA256：`a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b`。
- FrozenExtractor SHA256：`1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360`。
- PTv3 源码 SHA256：`226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b`。
- Point 结构源码 SHA256：`ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90`。

固定模块：`model.backbone.dec.dec0.block1.attn`，256 通道、4 头、每头 64 维，原 `patch_size=1024`、`order_index=1`、Flash Attention 开启、RPE 关闭、scale=1/8。索引 1 指本次随机曲线排列中的第二条，不固定为某一曲线名称。该位置由结构确定，不用标签选层。

每个 fragment 仅执行一次完整源前向。用 hook 保存 CPE 后、norm1 前的残差基准，原一次 QKV，实际序列分窗/逆映射，原 attention 投影前输出及末块最终特征。候选不重复前缀、CPE、norm1 或 QKV，不复制 Point 父链。

候选 attention 输出回到原 fragment token 顺序后，精确调用原 `proj/proj_drop`、残差、`norm2/MLP/drop_path`。分类精确调用现有 `orthogonal_decompose`、`classifier`、`classifier_n`，拼接 12 个 base 列和 novel 分类器去背景后的 45 列。禁止用余弦分类替换学习分类头。模型全程冻结且 eval。

## 四个科学分支及一个工程重演

| 分支 | 邻域及用途 |
|---|---|
| source | 官方原始 1024 序列窗前向，是本次严格共享前缀的源对照。 |
| global_geometry（主方法） | 同 fragment 内全局欧氏几何近邻。 |
| window_geometry（主要机制控制） | 仅在该查询 token 官方实际使用的序列窗键集合中选择欧氏几何近邻。 |
| shuffled_geometry（破坏控制） | 在同 fragment 内固定置乱坐标后构建全局欧氏邻域；QKV、原 CPE 结果和其余输入不动。 |
| source_replay（仅工程检查） | 用捕获的同一 QKV、官方原有窗口/padding/逆映射与 Flash 调用重演原路径，不是第五个方法。 |

三个几何分支采用相同有效邻居数 `K_eff=min(64, 所有实际序列窗的不同键数)`，第 0 个键强制为查询自身，其余 `K_eff−1` 个是不同 token。N=0 或非法窗口直接失败。源重演保留官方原始 padding 语义；仅窗内几何选邻时对候选 token 去重。所有距离以捕获的该层 token 坐标计算，不跨 fragment、场景或 batch；本轮 batch=1。

窗内控制按查询 token 的真实逆映射确定其原窗，必须包含尾窗借入的实际键，不能简单按未 padding 的 rank 切片。主方法跨窗统计以“不属于该查询原实际键集合”为准，不能用邻居自身作为查询时的窗号替代。

主/窗内控制同时限制相同 degree、距离定义、自点规则、精度、tail 与 head。二者的比较可检验解除原窗限制的整体作用，不能把跨窗与距离缩短拆成两个已证贡献。source 与 K64 的比较仍包含邻居数改变，因此必须同时超过窗内几何控制。

置乱使用局部 NumPy PCG64 和 Sattolo 单循环：seed 为 UTF-8 字符串 `20261107|N8|geometry_shuffle|<scene>|<fragment_index>` 的 SHA256 前 8 字节按大端解释。i 从 N−1 递减到 1，j 从 `[0,i)` 抽取后交换。保留坐标向量多重集，不改变特征/点身份；不是均匀采样所有无固定点置换。N=1 采用唯一恒等排列并记录。

## 确定性近邻和数值契约

使用现有 SciPy 1.10.1 `cKDTree`，不安装、编译或运行逐 query 扫描全部 N 点的 pointops kNN。坐标建立连续 float64 副本，`leafsize=16, compact_nodes=True, balanced_tree=True`，建树后不修改；查询 `eps=0, p=2, workers=4`。

近邻距离并列按 `(float64 距离平方, 本 fragment 原 token 索引)` 排序。先查 K 边界，再用 `nextafter(边界距离,+inf)` 球查询收齐候选、检查最初返回的有效近邻包含于候选，再重算距离并排序；self 强制单独放在首位。不能只对首次 K 返回项排序，也不能静默截断边界并列候选。`nextafter` 是浮点边界外扩，不宣称实数数学上的任意舍入保证。合成测试必须覆盖重合、等距、小样本、尾窗与边界包含。

CPU 查询分块 512；单块候选总数超过 2,097,152 时记预算失败，不退回任意 K。模型侧每次最多 512 个查询，每个查询是一条长度 1 的 Q 和 `K_eff` 个 K/V。三个分支统一使用现有 Flash Attention 交叉注意力核，Q/K/V 按源路径转 half，scale=1/8、dropout=0、causal=False，输出转回原 QKV dtype。不得只有主方法改用 float32 softmax。原路径重演使用与官方一致的 varlen packed QKV 核与全部参数。

## A：无真值工程冒烟硬门

仅 `train/scene0392_00` 的全部官方 fragment。源 recipe 不变：2cm test GridSample 轮换原点、SphereCrop(all)、单 0° 增强、color+normal。源 seed=20261106；场景 seed 精确复用 `stable_seed(20261106,"train",scene)`，固定并恢复 Python/NumPy/Torch CPU/目标 CUDA RNG。置乱使用局部 RNG，不消耗源全局 RNG。

smoke 不读取 `segment200.npy` 或任何评价标签。沿用几何数据集里的全 −1 placeholder，进入模型前去除标签字段；所有原点至少访问一次。当前外部原点恢复为 identity，仍按真实原 index 累加各 fragment softmax 并归一，不把同体素原点强制同预测。

以下任一不满足就停止，不能进入 B：

1. 同一个源前向中末层 QKV 恰好调用一次，捕获维度/真实窗/逆映射完整，分支有限且输出 `[N,57]`。
2. source_replay 的 attention 输出、末块特征和分类 logits 与同次官方输出逐元素精确相同：预定 `atol=0, rtol=0`；最终原点预测也完全相同。只报告误差不算通过，不在结果后放宽容差。
3. 所有原点覆盖、身份、模型输入字段、配置/权重/源码、前后参数与 buffers、分支间 RNG 无额外消耗检查通过。
4. 实际主分支出现跨原窗键，并保存准确统计；几何分支使用相同 `K_eff`，不重复邻居，self 规则一致。
5. 完整费用可读且未超阶段预算；所有证据保存后才写成功终态。

内层墙钟 300 秒，外层 330 秒；只使用 GPU7 和 4 CPU 线程。超时封存为不完整，不自动扩时或追加运行。若算法精度未知而纯实现错误有明确证据，可保留失败 attempt 后按同一科学协议修工程错误，仍须重新冒烟。

## B：既有 7dev 最小效果探针

只在 A 通过并核验保存证据后由主线程手动启动。场景顺序固定：`scene0392_00, scene0181_01, scene0276_00, scene0445_01, scene0336_01, scene0656_01, scene0617_00`，全部为 train split，已反复开发，不称盲测或 encoder-unseen。

首先完成全部无标签预测并封存，之后才调用合法 base 评价读取器；只允许 12 个 base 标签，其余统一 ignore，不以 novel 真值选择设置。所有 57 类继续竞争，不裁掉 novel 输出。指标是合法 base 点上的 12 类宏 IoU；不是全验证 HM。

首次评价前固定继续门，全部满足才允许下一阶段：

- 主方法 base 宏 IoU 比本次 source、window_geometry、shuffled_geometry 中最高者至少高 **0.10 个百分点**。
- 主方法 base 宏 IoU 至少达到历史开发 strong-simple 的 **92.40153554657172**。该数字只作为附加开发门，不称本次共享前向的严格匹配控制。
- 相对本次 source 及上述选中的同一个最强控制，累计纠正−损害均 **>0**；相对该控制至少 **5/7 场景净正**。最高控制并列按 source、window_geometry、shuffled_geometry 的顺序取第一个。
- 主方法实际使用跨原窗键，最终预测与 window_geometry 不完全相同；否则本机制没有得到检验。
- A 的全部工程门在每个 fragment 继续通过，身份、覆盖和保存核验通过。
- 完整保守主方法成本比不超过源的 **2 倍**，按下文记账。

任一失败则固定版本 decision=stop；不换 K、层、prompt、温度、软融合或标签门控挽救，不打开 7locked 或本轮正式 312val。B 内层 1800 秒、外层 1830 秒。实验正常完成但效果失败仍返回进程 rc=0，结果明确 method_success=false。

## 成本记账和终态

逐场景/fragment 记录预处理、完整 source 前向、source_replay 调试、各分支构图/注意力/tail/head、原点聚合、I/O、初始化和峰值显存。禁止因 K 更小就推断更快。

本轮主方法成本上界为：完整带捕获 source 成本 + 主方法额外构图/注意力/tail/head/必要传输与额外聚合。这个实现额外计算了 source 末层与头，因而分子偏保守，不能扣掉未实际证实可省的部分。

捕获 hook 的 clone 和同步会增加 source 耗时，不能直接用带捕获完整前向作分母并称真实基线。首次运行前固定更保守的开发成本门：分母使用同场景预处理、collate/H2D、从 capture 入口同步计时到最早 norm1 pre-hook **clone 之前**的共享前缀、source softmax/D2H 和原点聚合；排除末层 attention/tail/head，并单列该 `reference_lower_s`。分子仍为完整带捕获 source recipe 加主分支全部必要额外费用。每场景此保守比值必须 ≤2；带捕获完整 source 的比值另作诊断，不能代替门。前缀计时含计时边界同步开销，未独立测量无 hook 完整基线，因此本开发门只作保守筛选，不能宣称已完成正式同资源端到端效率验收。

source_replay、两个诊断控制和额外审计费用单列，不把四分支总耗时冒称单方法部署时延，也不能把诊断开销从总研究账目中删除。模型加载/初始化、CPU 建树、置乱与序列窗构造均要列明。

每个 attempt 新建独立目录，固定运行脚本和输入 SHA，禁止覆盖运行中快照。共享 GPU7 锁；只清理本任务 `start_new_session` 产生且身份明确的进程组。失败保留 traceback、run/progress/summary；成功要在所有证据写入及写后 deadline 检查后标记。脚本不自动串下一阶段。

本开发门只筛选是否值得继续。最终目标仍是两个 seed 各自相对共享源 HM ≥+0.5pp、Base ≥−0.3pp、超过最强合法同资源控制 ≥+0.3pp，并通过机制及完整费用核验；不能用本探针通过替代正式验收。
