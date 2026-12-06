# Open3DIS 基础知识与双教师系统知识手册

> **范围**: Open3DIS 原理 → 本地工程适配 → 在 GFS-VL 学生流程中的接入环节 → 双教师协同机制 → 实验思路的落地实现。
> **依据**: Open3DIS 论文（CVPR 2024, Pham et al.）、本地代码库（`open3dis_repo` / `HOP3D/dual_teacher_v4`）、本项目审计数据（2026-08-21~25）。
> 所有数字均来自本仓库实测产物，标注了出处文件。

---

## 1. Open3DIS 原理（论文层）

### 1.1 任务定义与核心矛盾

开放词表 3D 实例分割（Open-Vocabulary 3D Instance Segmentation）：输入由带相机位姿的 RGB-D 视频序列重建的点云，输出**实例级**的 3D 分割，且类别不限于训练时见过的类——只要能用自然语言描述（如 "paper towel dispenser"）就要能分出来。

核心矛盾：3D 实例分割网络需要逐实例监督，只能学好训练集里见过的类；而测试时要分的类大部分没见过。2D 领域已有强大的开词表模型（CLIP/GroundingDINO/SAM 在数十亿图文对上预训练），但它们只在照片上工作。Open3DIS 的解法是：**让 2D 开放词表模型给 3D 几何分支当语义老师，用相机几何把两者焊在一起**。

### 1.2 输入输出规范

| | 内容 |
|---|---|
| 输入 | ① 点云（重建后的世界坐标点集）；② 若干帧 RGB-D 图像；③ 每帧相机内参 K 与外参 T（世界→相机位姿）；④ 目标词汇表（一组类名词组） |
| 输出 | 一组 3D 实例 proposal，每个含：点集成员、类别标签（可来自任意文本词汇）、置信度 |

### 1.3 架构总览

```
RGB-D 帧 + 位姿 ──┬─→ [2D 分支] Grounded-SAM(GroundingDINO+SAM) 逐帧开词表 mask
                  │         ↓ 每个mask裁剪多视角图像块 → CLIP 图像特征
                  │         ↓ 沿相机光线反投影到 3D 超点上 → "2D 提升proposal"
   点云 ──────────┼─→ [超点] 几何聚类（VCCS 式），作为 2D/3D 关联的公共单元
                  │
                  └─→ [3D 分支] ISBNet 类别无关实例网络（在基类上训练）
                            ↓ 3D 实例 proposal（几何完整、但只会基类）

   [关联与融合] 3D实例 ↔ 2D提升proposal 按超点重叠度/IoU 匹配：
        · 匹配上的 → 用 2D 侧 CLIP 分类结果覆盖/校正 3D 语义
        · 没匹配上的 2D 提升proposal → 自成新实例（补 3D 分支漏掉的小/薄/新物体）
   [开放词表分类] proposal 特征 × 类名文本 embedding 的余弦相似度 → top1/conf
```

七个阶段依次拆解如下。

### 1.4 阶段① 超点生成——把连续点云离散成"投票单元"

**做法**：用几何过分割算法（VCCS 式：体素化 + 基于颜色 Lab / 空间坐标 / 法线的区域生长）把一个场景的点云切成几万个内部均匀的小斑块，每块几十到几百个点。

**为什么需要它**：
1. **抗噪原子单元**：单点的深度噪声大，但超点是整体决策单位——"这个斑块属于哪个物体"比"这 200 个散点各自属于哪"稳健得多；
2. **跨模态公共语言**：2D mask 反投影得到的是散乱点、3D 网络输出的是实例点集，只有都映射到同一套超点编号上，才能做集合级比较；
3. **降复杂度**：后续所有匹配/聚合都在超点粒度进行，避免百万点两两计算。

### 1.5 阶段② 2D 开词表分割——Grounded-SAM 两级串联

这是整个系统的语义来源，由两个模型接力：

**第一级 GroundingDINO（知道"哪里有什么"，但框不细）**
- 架构：Swin Transformer 图像骨干 + BERT 文本编码器 + 跨模态特征增强解码器（DETR 式），在大规模检测+视觉定位数据上做语言对比预训练；
- 工作方式：输入一帧图像 + 文本 prompt（类名词表），输出一批边界框，每个框带"对应短语"和得分；
- 关键性质：因为文本侧是真正的语言编码器，prompt 里写没见过的词（"paper towel dispenser"）也能出框——这就是"开词表检测"。

**第二级 SAM（只知道边界精确在哪，不知道是什么）**
- 架构：ViT-H 图像编码器（每图一次）+ 轻量可提示掩码解码器；
- 工作方式：拿 GroundingDINO 的每个框作为 box prompt，输出像素级精细 mask；
- 关键性质：SA-1B（11 亿 mask）训练出来的分割质量极高且类别无关——它从不回答"是什么"，只回答"边界在哪"。

**组合逻辑**：GDINO 出"位置+语义"，SAM 出"精确边界"。两者单独都不够用：GDINO 的框太粗糙没法抠特征，SAM 不知道该找什么。

**工程细节**：全视频逐帧跑太贵，实际按固定间隔抽帧（或关键帧）；面积过小、贴满图像边缘的低质量 mask 直接过滤；我们仓库对应 `tools/grounding_2d.py`（注意 GDINO 配置必须绝对路径，见 §2.5 的坑）。

### 1.6 阶段③ CLIP 特征提取——给每个 mask 一张"语义身份证"

对每个 2D mask：
1. 从原图裁剪出 mask 区域（保留少量背景上下文的 crop 策略更利于识别物体归属）；
2. 缩放到 CLIP 输入尺寸，过 CLIP 图像编码器得到归一化特征向量；
3. **多视角聚合**：同一物理物体会出现在很多帧里，各帧 mask 各产出一个向量。聚合方式是设计自由度——论文消融显示 **top-5 视图平均（AP 23.7）优于单视图 top-1（21.2），也优于全部平均（22.5）**：不是越多越好，少量高质量视角最优。

这一步之后，每个 2D mask = {像素区域，CLIP 向量}，已经可以和任何文本算相似度——但它还飘在图像空间里，下一步把它搬进 3D。

### 1.7 阶段④ 2D→3D 提升——反投影 + 超点投票

**单个像素的反投影几何**：

```
① 像素(u,v) + 该像素深度 d（RGB-D 的 D 提供）
② 相机系坐标：x_cam = K⁻¹ · [u·d, v·d, d]ᵀ      ← "从光心沿视线走距离d"
③ 世界系坐标：x_world = T · x_cam                ← 相机位姿变换
```

**超点计票规则**：mask 的全部像素批量反投影成点云，统计每个超点被覆盖的比例，超过阈值 τ 的超点记为"该 mask 投票支持"。

**多帧并集**：同一物体的多个帧 mask 各自投出一批超点，取并集/加权计票后形成一个完整的立体簇——这就是 **2D 提升 proposal（2D-lifted proposal）**：出生在照片里、被相机几何抬进点云的物体候选。

**性质**：
- ✅ 无需任何 3D 训练即可产出新类别候选——tail 类召回从纯 3D 分支的 12.06% 提到 34.31% 主要靠它；
- ❌ 深度噪声 + 单帧视野受限 → 边界毛糙、薄结构可能有空洞，所以它不能取代 3D 分支，只能互补。

### 1.8 阶段⑤ 3D 分支——ISBNet 类别无关实例网络

**做法**：在 ScanNet 基类的实例标注上监督训练一个 3D 实例分割网络（Open3DIS 采用 ISBNet，CVPR 2023）。网络流程：点云 → 骨干逐点特征 → 生成实例感知的胶囊(box)表示与种子 → 以每个候选为中心的动态卷积核把邻近点聚成簇 → 输出一批类别无关的实例 proposal，同时带一个基类语义头。

**强项**：直接在点云几何上工作，实例边界贴合、大物体完整率高。
**弱点**：词表封闭（只会基类语义头认识的类）；小物件/稀疏物体漏检严重（tail 召回仅 ~12%）。

**定位**：它是系统的"几何底盘"，负责所有基类物体的可靠实例化；novel 语义完全交给 2D 侧注入。

### 1.9 阶段⑥ 两路关联与融合——三种结局的判决逻辑

把 1.7 的提升 proposal 和 1.8 的 3D 实例都映射到超点集合上，按重叠度（超点 IoU）互配，每个局部出现三种结局之一：

| 结局 | 判定 | 处置 |
|---|---|---|
| 3D 实例 ↔ 提升 proposal 匹配上 | 同一物体的两次独立观察 | 用 2D 侧 CLIP 分类校正/确认语义（尤其当 3D 语义头不认识该类时） |
| 只有提升 proposal | 3D 分支漏掉的物体（小/薄/novel） | 自立为新实例入库——novel 类的主要来源 |
| 只有 3D 实例 | 2D 侧没看到的物体（背对相机等） | 保留为基类实例 |

融合的本质是**用两个独立犯错的观察者交叉验证**：3D 分支几何好但词表窄，2D 分支词表宽但几何糙，匹配成功即互相背书。

### 1.10 阶段⑦ 开放词表分类打分

- **文本侧**：每个类名套一组 prompt 模板（"a photo of a {}" 等）过 CLIP 文本编码器，平均后归一化成类向量；
- **打分**：proposal 的图像特征（§1.6 聚合所得）与各类向量的余弦相似度；top1 即预测类，softmax（带温度）后的最大值为 conf；
- **重要警示**（我们实测）：这样产生的 conf 是**系统性虚高**的——val 审计 ECE=0.204，每个置信度箱 precision 都落后 conf 0.13~0.29。它只能当排序信号，不能当概率用，下游必须重新校准（这正是双教师校准环节存在的原因）。

### 1.11 已知短板（论文线索 + 我们实测印证）

1. **分类头是细粒度天花板**：CLIP 对兄弟类（doorframe vs door、office chair vs chair）区分力弱。我们实测（`proposal_oracle_v4_isb_full312.json`）：即使 proposal 已完美匹配 GT 实例，top1 语义正确率也只有 **42.8%@IoU0.25 / 44.1%@IoU0.50**——这是整条系统链的第一性瓶颈。
2. **置信度过估**：ECE=0.204（`b_confidence_v4_isb.json`），详见 §1.10。
3. **只输出实例类**：floor/wall/ceiling 等结构类不可数、不在其词表职责内（train 证据中预测次数为 0），导致结构点上出现大量家具误泼——`floor→chair` 单对混淆就达 500 万点（`train_point_audit_open3dis_20260825.json`）。
4. **2D 阶段主导运行成本**：SAM ViT-H 编码 × 数百帧/场景，是流水线中最贵的环节，也是断点续跑机制主要服务的对象。

---

## 2. 我们环境中的工程适配

### 2.1 数据资产现状

- 处理后点云：`/datasets/public/ScanNet200/{train,val}`（coord/color/normal/instance/**segment200.npy**；segment200 值 = CLASS_LABELS_200 **位置下标**，非原始 id）
- RGB-D 帧：HF 子集含大多数场景帧；个别场景缺帧（如 scene0533_00，已做全长度全无效 fallback）
- 仓库：`/chencen005/users/duqifei/open3dis_repo`（tools 见 §2.2）；运行环境 `/chencen005/users/duqifei/envs/open3dis`（torch 1.12.1+cu113）

### 2.2 五段流水线与脚本对应

```
① 2D mask      tools/grounding_2d.py        GDINO+SAM 逐帧 mask（注意 GDINO 配置需绝对路径）
② CLIP 特征    tools/refine_grounding_feat.py  mask 级多视角图像特征
③ 3D 实例      tools/generate_3d_inst.py     ISBNet 类别无关 3D proposal
④ 融合         opensun3d.py（由 fusion_work/run_fusion_incremental.sh 增量驱动）
               —— 带 train-split 守卫：mask2d ∩ grounded_feat ∩ ISBNet ∩ train 才允许融合
⑤ 证据抽取     tools/extract_point_evidence_v1.py
               把最终实例 pth 转成逐点 npz；INSTANCE_CAT_SCANNET_200 名称法映射到 GFS57
```

驱动方式：`run_fusion_incremental.sh` 按 scene 列表增量跑 ①→⑤，带 tracker 断点续跑与崩溃收割（`reap_stuck_2d.sh`）。产物：

```python
# point_evidence_v4/isb/train/<scene>.npz —— 教师B逐点证据（原始顶点序！）
scene_id: <U12;  top1: int32[N]  (GFS57 interleaved id 0..56)
conf: float32[N];  valid: bool[N];  instance_fc: int64[N];  n_vertices: int64
```

### 2.3 标签空间对齐（本项目最容易翻车的地方）

系统里有三套并存的空间，统一由 `dual_teacher_v4/gfs_class_space_v4.py` 管理（BASE_BN 用**类名集合**构造、BF2BN/BN2BF 映射表、表哈希 `CLASS_SPACE_TABLE_SHA256` 进所有 manifest）：

| 空间 | 使用方 | 说明 |
|---|---|---|
| CLASS_LABELS_200 位置下标 | segment200 GT、校准脚本读 GT | `seg == pos` 直接比对（gt_align=1.000 验证过） |
| GFS57 interleaved (BN) | 教师 B top1、校准门控、class_counts | Base_BN={0,1,2,3,4,6,9,12,19,24,28,40}（按名字构造！） |
| basefirst (BF) | RegionPLC orig_ai、学生锚点目标 | 前 12 个是 Base，Novel 占 12..56 |

任何跨模块比较必须显式声明空间并转换——历史上三次事故（NUM_BASE 区间检查错误、fc_map json 错用、regis 文件 id 语义误判）都源于此。

### 2.4 顶点对齐契约

教师证据必须落在**原始顶点序**上（与 coord.npy 一一对应），因为学生端 dataset 会按 `mask==1` 取原始点并断言 `original_idx == arange(n)`。长度不符即报错（scene0533_00 无帧场景走 coord.npy 定长的全无效 fallback）。

---

## 3. GFS-VL 学生管线与双教师介入位置

### 3.1 GFS-VL 流程全景

学生 = HOP3D 框架下的 **GFS-VL**（Generalized Few-Shot segmentation with Vision-Language models，`pointcept/engines/train.py::GFS_VL_Trainer`）。ScanNet200 广义小样本协议：GFS57 = 12 Base + 45 Novel，每注册 5-shot。

**训练数据的三层构成**（每个 train 场景逐点）：

| 层 | 来源 | 标签值 |
|---|---|---|
| Base 监督 | 原生 GT（segment200 经查表映射） | basefirst 0..11 |
| Novel 监督 | 仅注册支持场景里的实例补丁（5-shot，从 `sc200_regis_5_{seed}0.txt` 插入） | basefirst 12..56 |
| **背景（未标注）** | 其余全部点 | **-1** |

Novel 类除这几十个支持补丁外没有任何 GT——它们的学习信号只能靠**伪标签**。这是理解整个双教师工作的钥匙。

**每个训练步的流程**（trainer 文档字符串原文口径）：

```
batch 读入(segment含三层标签)
   ↓
target_calibrate(PS+AI)：用冻结的 3D VLM 校准目标
   ├─ PS  Pseudo-label Selection：VLM 逐点预测，按"原型相似度阈值"过滤噪声伪标签
   └─ AI  Adaptive Infilling：背景(-1)点匹配 Novel 原型，超阈值者填为 Novel 标签
   ↓
forward → 三种点型分流：
   有标签(GT+伪标签)   → seg_loss (交叉熵)
   伪标签点            → ce_loss (条件熵，鼓励低置信伪标签变自信)
   仍为背景的点        → me_loss (边际熵)
原型相似度矩阵        → orth_loss (原型间正交约束)
   ↓
loss 加权回传
```

其中冻结的 3D VLM（`build_zero_shot_model`）是 PLA/pcseg 系的稀疏卷积+CLIP 模型——文本嵌入做分类头、权重加载后全部冻结仅推理；它就是**教师 A**。Novel 分类头用的原型 `vlm_novel_proto` 也由它在注册支持集上提取（特征均值）。

**两阶段协议**：Phase-1 在基类上训练并产出共享梯度基线（`gradient_basis.pth`，OGD-GTL）；Phase-2 按注册（seed10/20/30 → regis1/2/3）各自微调，优化器分组 LR（backbone 5e-5、prototype/classifier 1e-4）。我们所有双教师实验都在 Phase-2 上进行，与原版正式结果严格同预算。

### 3.2 ★PS 阶段即战场：双教师做的就是把伪标签提质★

**关键认识**：Novel 类的学习信号 ≈ 全部来自 PS/AI 产生的伪标签。因此**伪标签质量直接就是 Novel 性能的天花板**——这正是双教师的发力点。

| | 原版 GFS-VL 的 PS 阶段 | 双教师 F2 之后 |
|---|---|---|
| 伪标签来源 | 教师 A 单独在线产生（每步推理） | 教师 A×B 离线一致 + 按类校准门，**预先固化**进数据 |
| 质量 | 52.6% 精度 @ 23.1% 覆盖（val 实测）；conf 虚高未校准 | 一致区纯度 ~88.9%（S1 臂审计） |
| 覆盖策略 | 动态填充所有 -1 背景 | 锚点只抢占高确信 Novel 点；剩余背景仍交给原版 PS/AI 动态填充 |

分工可以打个比方：**F2 锚点是先期占领制高点的精锐（离线、慢工出细活、极高纯度），原版 PS/AI 是随后扫荡余下区域的常规部队（在线、快、噪声大但保覆盖）**。两者叠加后，Novel 类吃到的监督信号整体上移。

实现上锚点走 dataset 层（见 §3.3 的合并铁律：Base 不碰、只填 -1、manifest 强校验），所以对 trainer 完全透明——`target_calibrate` 的 PS/AI 逻辑一行没改，改变的只是进入它的标签场里已经埋好了高质量的 Novel 种子。收益实测：最优注册 HM +0.0175、Novel +0.0167 且 Base 同升。

### 3.3 接入点：anchor 合并规则（代码级，`hop3d_extensions.py::ScanNet200Dataset_DualTeacherAnchorTrain.get_data`）

```python
use_anchor = (original_segment < 0) & (anchor >= NUM_BASE)   # NUM_BASE=12 (basefirst)
original_segment[use_anchor] = anchor[use_anchor]
```

三条铁律：
1. **Base 永不被教师碰**（原生 GT 监督保留）——`anchor < 12` 的值直接被拒绝加载；
2. 锚点只落在**原生标签为 -1 的未解决背景点**上（RegionPLC PS/AI 先填，填不掉的才轮到锚点）；
3. 目标包必须通过 manifest 校验（schema/f2_anchor、`validation_gt_used=false`、`novel_full_train_gt_used=false`、类空间表哈希、1201 场景集合摘要）才允许进训练。

**为什么"Base 归原生 GT 管"要设计得这么硬？** 五层理由：
1. *协议设定*：GFS-VL 本就不对称——Base 类每个场景都有完整人工标注（数千万点、100% 正确），Novel 类只有 5-shot。教师的使命是补"没有答案的地方"，Base 处无信息缺口；
2. *信息论*：对已 100% 正确的点，任何精度 <100% 的教师预测只能加噪、不可能加信息。信息增量只存在于 -1 背景处；
3. *风险免疫*：实测教师 B 从不输出 floor/wall 却把它们泼成家具（`floor→chair` 单对 500 万点），而 floor/wall 恰是 Base 类——不设防的话，B 最致命的失败模式会直接污染质量最高的监督信号；
4. *可归因*：Base 通路与原版逐字节相同 → 决策门"Base 不退化"由构造保证，HM 变化可干净归因于 Novel 锚点通道；
5. *纵深防御*：构建期丢弃 Base 一致标签（§4.4 关③）→ 加载期值域校验拒绝 `anchor<12` → 合并期双条件（`segment<0 且 anchor≥12`）缺一不可。

### 3.4 训练与评测协议

- 单卡协议：`micro_batch=2 × accum=4 → 有效 batch 8`，每 epoch 150 更新 ×600 batch 循环，共 80 epoch；
- checkpoint 每 epoch 落盘（`CheckpointSaver_MultiRegis`）；恢复必须 `CheckpointLoader` 钩子 + 显式 `weight=`（配置里默认没有此钩子，见 §5.4）；
- 评测：训练结束自动跑 312 val 场景（`GFS_MultiregTrain_PreciseEvaluator(test_last=True)` → `GFSSemSegTester`），指标 mIoU/Base_IoU/Novel_IoU/**HM_IoU**（Base 与 Novel 的调和平均，主指标）。

---

## 4. 双教师协同机制

### 4.1 两教师的统计画像（val 312 场景审计实测）

| | 教师 A：RegionPLC v8 | 教师 B：Open3DIS ISB |
|---|---|---|
| 证据形态 | 逐点语义（PS/AI，稠密） | 实例级 top1/conf 投回逐点 |
| 标签空间 | basefirst | gfs57_interleaved |
| 逐点精度 | **52.6%** | 39.6%（val）/ 26.1%（train v4） |
| 覆盖率 | 23.1% | 52.6% |
| 强项 | 精度高；覆盖结构类 | 覆盖广；实例边界好；有实例上下文 |
| 弱项 | 覆盖窄；conf 过分离谱 | 兄弟类崩塌（doorframe 5.6%、office chair 8%）；结构盲区致家具泼溅；conf 虚高 ECE 0.204 |

### 4.2 互补性 → DT-CRB 状态机

两师错误模式几乎正交：A 错得少但说得少，B 说得多但错得多。融合的本质是**风险受控的证据仲裁**，状态机四态：

```
KEEP    ：维持原状（A 的常规背景填充照旧）
ANCHOR  ：A、B 高置信一致 且 通过按类校准门 → 固化为不可覆盖的伪标签（最高纯度区）
REPAIR  ：B 给出候选、A 在同族内给出更优成员 → 用 A 修正 B 的标签（设计项，F2 未启用）
ABSTAIN ：证据不足/互相矛盾 → 不产出任何目标
```

一致区的纯度实测：**S1 臂（A∩B 一致）precision 88.9%，但覆盖率只有 3.7%**（`p1arms_v4_isb.json`）。这就是"极纯极小"困境——也是 F2 配方的立足点。

### 4.3 校准：给每个类单独定 conf"及格线"

**问题**：B 的 conf 在不同类上不可比且系统性虚高（ECE 0.204）。实测 `couch` 预测 conf≈0.6 基本都对，而 `doorframe` conf 到 0.9 正确率仍是个位数（精度仅 5.6%）。一条全局线"conf≥0.8"会同时犯两个错：放行 doorframe 的垃圾、拒掉 couch 的良品——全局阈值实测只能换来 72.6% 精度 @ 14% 覆盖。本质是**拿一把尺子量 57 种货币**。

`calibrate_f2_crossfit_v1.py` 对每个注册独立执行三步：

```
① 圈定可靠样本：取该注册 45×5 支持场景（regis2 ↔ sc200_regis_5_20.txt，225 个）
   中"A、B、GT 三者一致"的点 —— 几乎必然正确的锚样本
   （只用训练侧支持场景，与评测 val 零重叠 → manifest 强制 validation_gt_used=false）
② 按类定价：对每个 Novel 类 c，收集上述正确点的 conf 分布，取 10% 分位(q10)
   作为该类的门。例：couch 门=0.58，shoe 门=0.77。
   含义：正确点中仅 10% 低于此线 → 过门预测按分布稳定性约 90% 为真。
   兜底：支持点 < 50（min_points）统计不可靠 → 回退保守值 0.8
③ 教师 A 同法处理：其 softmax prob 中位数仅 ~0.003（绝对阈值会全灭），
   改为在正确一致点上取 prob / margin(top1-top2) 的全局 q10 作门
```

**leave-one-support-out 交叉拟合**是防"自己考自己"：每次留出 1 个支持场景、用其余 224 个拟合同，把门应用到留出场景上轮转一圈——得到门在新场景上的真实表现；最终上线门再用全量重拟合。

**产出**：`calibration/regisN.json`，43–45 个 Novel 类各有独立阈值，provenance 记录支持文件、规则、样本量、类空间表哈希，全程可复核。

一句话总结：**校准 = 用少量可靠支持场景，为每个类测出独立的 conf 及格线，使"过线"在任何类上都指向同一纯度水平。没有这一步，F2"高纯度锚点"的承诺无从谈起。**

### 4.4 F2 锚点配方：每个点过"三关考试"才能成为伪标签

`build_dual_teacher_anchor_targets_v4.py` 拿着 §4.3 的各条及格线，对 1201 个 train 场景的**每一个点**执行三关判定：

```
例：scene0011_00 的某点
教师A(RegionPLC)：说它是 shoe，prob=0.21，margin(top1−top2)=0.08
  关① A 门：prob ≥ 全局 q10 门 且 margin ≥ margin 门(如 regis2 的 0.047)？
教师B(Open3DIS)：也说 shoe，conf=0.83
  关② B 按类门：conf ≥ shoe 的校准线(如 0.77)？
  关③ 一致+Novel：A(basefirst) 与 B(gfs57_interleaved) 经映射表转换后同类？
      且该类编号 ∈ [12,56]（若是 floor/chair 等 Base 类则直接丢弃——Base 归原生 GT 管）
─────── 三关全过 ⇒ anchor[点]=shoe；任一不过 ⇒ anchor[点]=−1 ───────
```

产物：每场景一个与顶点等长的 `anchor` 数组（值域 {-1}∪{12..56}），连同 manifest（SHA256 溯源链：场景集摘要、类空间表、校准 json、参数）打成目标包；`verify_dual_teacher_targets_v4.py` 校验数量/schema/长度/值域/泄漏声明后打印 READY，训练启动器见 READY 才放行——这是决策门"溯源可审计"的物证基础。

**为什么只选 ANCHOR 态（F2）**：DT-CRB 状态机里证据有多种用法，风险不同——

| 态 | 含义 | 风险 |
|---|---|---|
| KEEP | 维持原版行为 | 无 |
| **ANCHOR** | 双师一致+双门通过 → 固化伪标签 | 几乎无（纯度~89%），产量少 |
| REPAIR | B 出候选时让 A 在同族内改判（B 说 doorframe、A 认为是 wall → 改） | **依赖上游精度**：B 未修复时改判可能引入新噪声 |
| ABSTAIN | 证据矛盾即放弃 | 保守 |

F2 是融合配方系列（F0–F6）中的**仅 ANCHOR 方案**。当时教师 B 尚未做结构掩码与兄弟族重排（见复盘报告），原始精度 26–40%，放开 REPAIR 等于让不及格的学生参与改卷。因此先以纯度最高配方验证核心因果链"锚点质量 → 学生增益"是否成立——结果成立（最优注册 HM +0.0175）。方法论类比：新药先以单一提纯成分做对照试验确认通路，再谈复方。

### 4.5 协同全链路一图流

```
RegionPLC(教师A)──┐
                  ├─→ keyed dump(basefirst) ─┐
支持场景(5-shot)──┘                          ├─→ crossfit 校准(regisN.json)
                                             │
ISBNet 3D实例──┐                             ├─→ DT-CRB 状态机(F2=ANCHOR-only)
GSAM 2D mask ──┼─→ fusion ─→ extract_point_evidence_v1(npz) ┘      │
CLIP 特征  ────┘   (train守卫)                │                    ▼
                                             │        F2 目标包(anchor.npy+manifest)
                                             ▼                    │ verify READY
                                     GFS-VL 学生训练(80ep) ◄──────┘
                                              │ anchor 合并规则(Base不动/-1才填)
                                              ▼
                                  312 val 自动评测 → mIoU/Base/Novel/HM
```

---

## 5. 实验思路如何落地（P0→P6 阶段化）

### 5.1 设计哲学：先修有效性，再谈提升

方案文档（`双教师_Open3DIS系统提升与后续实验执行方案_20260821.md`）把 P0（审计修复）定为一切结论的前置条件：类空间错位、S3 定义失效、collector 通配符猜 run 等问题不修，任何消融都不可信。随后 P1 oracle 分解确定瓶颈层级（proposal 召回 89% 不是瓶颈 → 语义精度 ~43% 才是），P2 解锁 train 证据（防 val 泄漏的守卫就是在此阶段写入 driver）。

### 5.2 三注册筛选的实现要点

- **控制变量**：同一冻结 Phase-1、同一预算、同一 F2 配方，只改注册种子（10/20/30）；
- **启动器安全件**（`launch_f2_anchor_three_regis_v4.sh`）：任一目标包非 READY / GPU 被占 / exp 目录已存在 / 出现 val 泄漏迹象 → 三条全部拒启；
- **决策门**（台账 §6）：HM 平均改善为正且 Base 不退化；≥2/3 注册同向；长尾不以牺牲 head 为代价；溯源可复核。

### 5.3 结果与判定（2026-08-25 结题）

| 注册 | HM | ΔHM vs 正式regis1(0.4420) | Base 变化 |
|---|---|---|---|
| regis1 | 0.4474 | +0.0054 | +0.0058 |
| regis2 | 0.4595 | +0.0175 | +0.0122 |
| regis3 | 0.4470 | +0.0050 | +0.0203 |
| **均值** | **0.4513±0.0071** | vs full5 0.4456 → +0.0057 | 全部 ↑ |

3/3 为正、Base 无退化、门槛全过 → 按用户决策以三注册为最终结论（正式配对汇总：`f2_screen_paired_summary_20260825.json`）。

### 5.4 重大事故与修复（工程备忘）

| 事故 | 根因 | 修复 |
|---|---|---|
| regis1 ep57 OOM 中断 | 外部用户进程 ~70GB 波动挤压共享卡 | 检查点完好；后续续训 |
| **假恢复**（resume 从 ep1 重来） | 基础配置 hooks 无 `CheckpointLoader`，`resume=True` 形同虚设 | 叶子配置注入 hooks 列表（CheckpointLoader 置于 BackboneLoader 之后）+ 显式 `weight=` |
| 检查点被覆盖为 ep1 | pkill 模式自匹配失败，残留进程活到 epoch 边界落盘 | 备份现场→torch 补丁（epoch→57、scheduler.last_epoch→8550）→真恢复至完成 |
| 远程 pkill 杀死自己会话 | 模式串出现在自身 cmdline | 用字符类防自匹配（`regis[1]\.py`）或按 PID 杀 |
| dump 启动崩溃（鸡生蛋） | F2 叶子配置要求目标包先存在 | dump 必须用原版配置驱动（它同样定义 data.regisN） |

---

## 6. 瓶颈与下一步（详见复盘报告）

当前系统的第一性瓶颈是**教师 B 的语义识别精度**（实例级 42.8%、逐点 26.1%~39.6%），而非 proposal 召回（83–89%）或融合策略（S1–S4 各臂均被同一上游天花板压住）。优先路线：

1. **P1 零训练成本**：结构掩码（消灭 floor/wall 家具泼溅）＋兄弟簇内 A 重排（救 doorframe/office chair/file cabinet 等）＋per-class isotonic 校准；
2. **P2 工程量中等**：top-5 视图平均（+12% 相对 AP）、对比式消歧 prompt、B 失效点用 A 回填（锚点产量预计 ×2–4）；
3. 上游修复后，同等 F2 配方下锚点数量级增长 → 学生端存在第二波上行空间。

---

## 附：文件索引

| 内容 | 路径 |
|---|---|
| 本文 | `双教师/Open3DIS基础与双教师系统知识手册.md` |
| 方案原文 | `双教师/双教师_Open3DIS系统提升与后续实验执行方案_20260821.md` |
| 执行台账 | `双教师/双教师_三Regis执行台账_20260821.md` |
| 结题报告 | `双教师/双教师_F2锚点_三注册结题报告_20260825.md` |
| 瓶颈复盘 | `双教师/双教师瓶颈复盘_Open3DIS识别精度分析_20260825.md` |
| 类空间模块 | 远程 `HOP3D/dual_teacher_v4/gfs_class_space_v4.py` |
| 数据集扩展 | 远程 `HOP3D/dual_teacher_v4/hop3d_extensions.py` |
