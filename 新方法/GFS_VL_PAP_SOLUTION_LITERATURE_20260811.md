# GFS-VL 瓶颈①解决方案：AI 后置净化（Post-AI Purification, PAP）
## —— 文献调研与方案设计（基于 GeoPurify + ST++）

> 日期：2026-08-11
> 状态：文献调研完成、方案设计锁定前草案（未实现）
> 目标：解决 GFS-VL/V3U 的第一瓶颈——AI 补全产生的海量伪标签噪声
> 背景数据（v3 full audit，312 scenes，34,219,919 点）：

```text
AI 后标为 Novel 的点：5,596,056
其中类别正确：4,116,645（67.1%）
类别标错：1,479,411（26.4%）← 噪声
Base 被误判成 Novel：2,397,005（B2N FP rate 11.15%）← 噪声
AI 是 GFS-VL 唯一大功臣（exact recall 54.78%→67.10%，补回 75.6 万正确点）
但每 3 个 AI 补的点里就有 1 个是错的
```

---

## 1. 为什么选这个方向（一句话）

HOP3D 用学生端改造拿了 +3.2pp Novel；它的盲区是**伪标签噪声原样进学生**。我们做"AI 输出净化"是 HOP3D 没做、我们已有大量资产（PTv3 几何、Adapter 共享空间、v3 的 affinity）的差异化战场，且文献先例（GeoPurify）证明净化本身值 **+4.9 mIoU**。

## 2. 精读论文 1：GeoPurify（ICLR 2026，Dou et al.）

**全名**：GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation
**arXiv**：2510.02186（全文已精读，本地 /tmp/geopurify_full.txt）

### 2.1 它解决的问题（与我们同构）
2D VLM 特征投影到 3D 后"语义丰富但几何不一致"，产生噪声/碎片化预测。训练-free 方法直接聚合 → 噪声；训练方法要大量标注 → 贵。**与我们 AI 补全的问题本质相同：语义判断缺少几何约束，输出噪声。**

### 2.2 核心洞察
几何信息在 2D→3D 转移中没有消失，只是变为 latent——**从噪声语义特征中恢复潜藏几何结构，比重新学几何更高效**。

### 2.3 方法
1. **Geometric Contrastive Distillation**（训练期）：
   - 冻结 3D SSL teacher（Sonata）提供几何目标空间；
   - 学生 affinity 网络（稀疏 3D CNN）学"点间几何亲和性"，不是复制特征；
   - InfoNCE：正样本 = 场景内特征最相似点；负样本 = macro（全局最不相似）+ micro（空间邻居中特征最不相似）——micro 解决边界歧义（如椅子腿 vs 地板）；
   - 无需 3D 语义标签，只用 20 个场景（~1.5% 数据）即可训练。
2. **Geometry-Guided Pooling**（推理期）：
   - 学到的几何嵌入构建稀疏亲和矩阵 A：KNN 邻域 + sharpened softmax cosine（式 3）；
   - T 步迭代传播 F(t+1) = A·F(t)（式 4），语义沿几何图扩散，噪声被平均掉。

### 2.4 关键消融证据
| 配置 | mIoU |
|---|---:|
| 无净化（直接聚合 2D 特征） | 50.2 |
| **+ GeoPurify 几何净化** | **55.1（+4.9）** |
| 仅 macro 负样本（无 micro） | 53.5（-1.6，边界歧义未解决） |
| T=1 / T=18 / T=36 | 52.3 / 55.1 / 55.1（T 太大过平滑） |

### 2.5 已知局限（引用其 limitations）
- 局部池化对小物体/薄结构不利：邻域被大表面主导时会吞掉小物体；
- 迭代过多过平滑（T=36 开始掉）。

### 2.6 与我们的映射
| GeoPurify | 我们 |
|---|---|
| 噪声语义特征 F_sem | AI 补全的伪标签/其 VLM 特征 |
| 冻结 3D SSL teacher 几何先验 | 冻结 Base-pretrained PTv3（现成） |
| 学生 affinity 网络（对比蒸馏） | v3 已有 PTv3/VLM 共享空间 + KNN affinity（现成！） |
| 几何池化净化（推理期） | 我们要新增的：AI 输出后净化层 |

**重要发现**：v3 已实现 GeoPurify 式 affinity 的"单步传播"，但只用于传播 adapter 的 residual delta（量级 ~2 万点）；把它挪到"AI 输出净化"（量级百万点）才是 GeoPurify 的原始用途。

## 3. 精读论文 2：ST++（CVPR 2022，Yang et al.）

**全名**：ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation
**arXiv**：2106.05095（全文已精读，本地 /tmp/stpp_full.txt）

### 3.1 它解决的问题
自训练中伪标签错误累积伤害学生（overfitting noisy labels + teacher/student 预测耦合）。

### 3.2 方法（可迁移部分）
**稳定性即可靠性**：训练中保存 K 个 checkpoint，对同一无标签样本预测伪标签，计算
s_i = mean over j of meanIOU(M_ij, M_iK)（式 4）作为稳定性分数；
选 top-50% 稳定样本先训（easy-to-hard 课程），再全量。
特点：不需要手动阈值、不需要额外网络、图像级选择更稳。

### 3.3 与我们的映射
我们没有"训练中的 teacher"，无法直接照搬 checkpoint 稳定性；但**"可靠性 = 多源一致性"**思想可迁移：AI 补全标签应被多个独立视角同时支持才算可靠。我们现成有三个视角：
1. 原始 VLM 预测（语义视角）；
2. PTv3 几何特征与类 prototype 匹配（几何视角）；
3. Adapter 共享空间跨模态分数（融合视角）。

## 4. 套用方案：AI 后置净化（Post-AI Purification, PAP）

### 4.1 插入位置（不动 PS/AI 内部）

```text
原有 AI（不改）
  ↓ AI 输出的 Novel mask / 补全标签
【PAP 净化层】← 新增，AI 输出之后、候选构造/学生训练之前
  ↓ 净化后的伪标签
V3U/RCPL 候选构造 → Hard Participation → 学生训练
```

### 4.2 净化层 1：PTv3 几何邻居一致性（GeoPurify 式）

对 AI 补全的每个 Novel 标签点 i：

```text
KNN(i)：坐标 K=8 邻居（v3 已有）
几何支持度 g_i = (邻居中满足以下条件的比例)
    - 邻居的 AI 标签与 i 相同
    - 且 PTv3 特征与 i 同类 prototype 的匹配（共享空间内）足够高
低 g_i 的点（g_i < τ_geo）→ 判定为几何孤立噪声
```

处理：回退为 **ignore**（不参与训练）或**原始 VLM 判断**（两档，按证据强度）。

### 4.3 净化层 2：三视角投票（ST++ 式）

对 AI 补全的每个 Novel 标签点 i，三视角一致性：

```text
视角 A：原始 VLM raw top-1 是否等于 AI 标签
视角 B：PTv3 几何 prototype 匹配 top-1 是否等于 AI 标签（m_PV）
视角 C：Adapter 共享空间跨模态分数是否支持 AI 标签
votes = A + B + C ∈ {0,1,2,3}
votes = 3 → 保留（hard 候选）
votes = 2 → 保留但降权（partial，低权重）
votes ≤ 1 → 过滤（回退 ignore / 原始 VLM）
```

### 4.4 阈值来源（不碰 val GT）

support leave-one-shot/region-out 校准（与 promotion threshold 同协议）：
- τ_geo、各 vote 阈值在留出的 shot/region 上统计"净化后 benefit/harm"；
- 目标：净化的点里"滤掉的噪声 : 误滤的正确点" ≥ 2:1（保守起步，宁可少滤不可多杀——GeoPurify 过平滑警告）。

### 4.5 与现有资产的结合（全部复用，不新增大模型）

| 资产 | 用途 |
|---|---|
| 冻结 PTv3 + Base head | 几何证据、energy |
| v3 Adapter 共享空间 + region prototype | 视角 B/C 的匹配分数 |
| v3 的 KNN/affinity（已验证） | 邻居一致性 |
| TPG 门控（v4，已实现） | 同样适用于"哪些 AI 修正值得保留" |
| Hard Participation | 净化后的高置信点直接写 hard |

### 4.6 预期效果与量级

```text
AI 噪声规模：147.9 万类错 + 239.7 万 B2N FP
若净化滤掉 50%+ 类错噪声：
    伪标签噪声率 33% → ~15%
    学生作业干净度大幅提升
GeoPurify 先例：净化 = +4.9 mIoU（其场景）
我们的场景更保守（AI 已比 raw 好），但这是百万点级改造，
远大于 adapter 的 2 万点级——这才是"大幅提升"的量级
```

### 4.7 风险与停止条件

1. 误滤 AI 补对的 75.6 万点（薄结构/小物体最危险）→ 按 GeoPurify 教训，T=1 步起步、阈值保守；
2. 净化后 benefit/harm 无改善（support 校准阶段即失败）→ 停止，不硬上；
3. hard target / checksum / count-1 不变量必须保持 0；
4. 不读 query GT / origin_segment；
5. 新 tag，不覆盖既有结果。

## 5. 待办（接手人/下一步）

- [ ] 在 AI 输出后、候选构造前定位净化插入点（novel_adapter_v3u_fusion_trainer.py 的 target 构造链）；
- [ ] 实现净化层 1（几何邻居一致性，复用 v3 KNN/affinity）；
- [ ] 实现净化层 2（三视角投票）；
- [ ] support leave-one-shot/region 校准阈值；
- [ ] 2-batch smoke → 312-scene full audit（重点看：净化后伪标签噪声率、AI 后 benefit/harm、final mIoU）；
- [ ] 全部门槛通过 → matched full20。

## 6. 参考文献

1. Dou, W., Zhang, X., Bin, Y., Liu, J., Peng, B., Wang, G., Yang, Y., Shen, H.T. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. arXiv:2510.02186
2. Yang, L., Zhuo, W., Qi, L., Shi, Y., Gao, Y. ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation. CVPR 2022. arXiv:2106.05095
