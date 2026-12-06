# GeoPurify 适配方案：P0–P1 汇总与 P6 建议（2026-08-12）

> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md`
> 范围：P0 预注册诊断 → P1 PAP-C 仲裁器 v1 实现与 P3 门槛评估
> 详细文档：`GeoPurify_P0预注册诊断结果_20260812.md`、`GeoPurify_P1P3_PAP-C仲裁器结果_20260812.md`

---

## 1. 执行总览

| 阶段 | 内容 | 结果 | 判定 |
|---|---|---|---|
| **P0** | 312 scenes 冻结审计 + 逐点证据（7,942,480 AI-Novel 点） | 证据分辨力 / 操作点 / 通道关联 | **通过（GO）** |
| **P1** | 规则式 PAP-C 仲裁器 v1 + P3 门槛评估 | precision 51.1%→52.4%、纠正率 2.2% | **未过门槛（复盘）** |
| P2 / P6 | 管道集成 smoke / full20 训练 | 门槛未过，按文档流程不进入 | 不执行 |

## 2. P0 核心结论（通过）

1. **证据分辨力**：conformal energy 对 B2N FP AUROC 0.763 ✓；组合证据对两类噪声
   0.73/0.76 ✓；**oracle（邻居 GT 投票）0.9997** —— 几何信号近乎完美。
2. **操作点净收益**：≤10% 误滤下清噪声 68.98 万、净收益 +28.4 万 ✓。
3. **通道关联**：class_wrong 100% 进 hard（真实污染）；b2n_fp 0%（基线惰性）。
4. 数字与 v3 文档对账：exact precision 51.1% vs 51.5%、噪声 48.9% vs 48.5%，一致。

## 3. P1 核心结论（负结果 + 机制诊断）

**规则式仲裁器 v1 无法同时满足 P3 验收门槛**，根因是机制级而非调参：

```text
① 连贯误标：97.7% 类错处于整块同错区域，邻居（AI 标签）投票与错误自洽 → 纠正率 2.2%
② 证据同源：可用证据全部来自产生错误的 VLM/AI，无独立"正确类"来源
③ 门槛矛盾：recall 不下降（零移除）与移除型提 precision 不可兼得
④ B2N 回退有限：energy 阈值两难（<10% 回退率）
```

**补充事实**：真正写入 hard 的污染是**类错**（148 万，VLM 低置信、连贯误标）；
b2n_fp 在最终 target 中保持正确 Base 标签（不直接污染）。

## 4. P6（matched full20）建议

**结论：暂不运行 P6。** P1 的标签级门槛（P3 验收）未通过，按 v3 文档
"不过关不实现 P1/P2" 及 §5.3 失败分支，full20 训练无意义（净化提升不足以
覆盖 full20 噪声带 ±0.005）。

**三条出路（按推荐排序）：**

| 优先级 | 路线 | 理由 |
|---|---|---|
| 高 | **路线 B：净化 VLM 特征（真 GeoPurify 适配）** | 唯一有"纠正能力"且能触及连贯误标的机制；P0 oracle 0.9997 强烈支持"几何 + 干净标签"；需重开"不动 PS/AI"协议讨论 |
| 中 | **升级仲裁器（学习式 scorer）** | 在类无关 PTv3 亲和 + energy 上打分（非文档否定的 shared-space scorer）；能识别"可疑"但**不能给正确类**，对连贯误标仍有限 |
| 低 | **有界 P1 + v6 Hard Participation 配套** | 纠正混合区域类错（~2-24%）+ B2N 回退配合 v6 通道；收益小但干净、不破坏不变量 |

**若走路线 C（低风险）**，可先做一步：开启 v6 Hard Participation + 仲裁器
CORRECT-only（recall 保持、misfilter 0.66%），验证 full20 是否因"入口质量 + 通道
吞吐"双改而超过 ΔHM ≥ +0.003。但预期增益有限（净化只修 2.2% 类错）。

## 5. 关键资产（本轮回溯可用）

```text
P0 诊断   : exp/scannet200/geopurify_p0_heldout_full_k5_regis1_20260812_run1/
             geopurify_p0_diagnosis.json + geopurify_p0_records.npz (826MB)
P1 记录   : exp/scannet200/geopurify_p1_capture_heldout_full_k5_regis1_20260812_run1/
             geopurify_p0_records.npz (984MB, 含邻居投票字段)
             + arbitrator_gates / composition / confidence_gate / correct_only 分析
逐点记录  ：7,942,480 AI-Novel 点 ×（GT、AI 标签、邻居投票、energy、VLM 置信、
             channel masks、per-class）—— 路线 B/C 的离线验证无需重跑模型

代码：
  pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py   （P0/P1 诊断 trainer）
  pointcept/engines/novel_adapter_v3u_fusion_trainer.py         （+1 处 config-gated 存储）
  tools/train.py                                                 （+1 处注册）
  scripts/analyze_p1_arbitrator.py 等 4 个分析脚本
```

## 6. 一句话给决策者

> 净化方向（PAP-C）的几何证据充足（oracle 0.9997），但规则式 v1 因**连贯误标 +
> 证据同源**只能修 2.2% 类错，达不到 P3 门槛。要继续走 GeoPurify 适配，
> 应转向**净化 VLM 特征（路线 B）**以真正获得纠正能力，或接受有界收益走
> 路线 C + v6 配套；不建议在规则式 v1 上继续调参。
