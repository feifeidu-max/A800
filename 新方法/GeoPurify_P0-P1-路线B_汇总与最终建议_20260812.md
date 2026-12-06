# GeoPurify 适配方案：P0–P1–路线B 汇总与最终建议（2026-08-12）

> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md`
> 范围：P0 预注册诊断 → P1 PAP-C 仲裁器（路线 C）→ 路线 B（VLM 特征净化）全部实验
> 详细文档：
> - `GeoPurify_P0预注册诊断结果_20260812.md`
> - `GeoPurify_P1P3_PAP-C仲裁器结果_20260812.md`
> - `GeoPurify_路线B_VLM特征净化结果_20260812.md`

---

## 1. 执行总览

| 阶段 | 内容 | 结果 | 判定 |
|---|---|---|---|
| **P0** | 312 scenes 冻结审计 + 逐点证据（7,942,480 AI-Novel 点） | 证据分辨力 / 操作点 / 通道关联 | **通过（GO）** |
| **P1（路线 C）** | 规则式 PAP-C 仲裁器（邻居投票纠正 + energy 回退） | precision 51.1%→52.4%、纠正率 2.2% | **未过门槛** |
| **路线 B** | GeoPurify 式 VLM 特征净化（几何引导平滑，312 scenes） | precision 51.1%→51.0%（反降） | **负结果** |
| **有界路线 C** | CORRECT-only（保 recall）+ 强 B2N 回退 | 最优 precision 63% 但 misfilter 50.7%、recall 73%→37% | **负结果** |
| P2 / P6 | 管道集成 smoke / full20 训练 | 门槛未过，不进入 | 不执行 |

## 2. 四条独立证据链，同一根因

| 机制 | 作用对象 | 对 class_wrong 的效果 | 结论 |
|---|---|---|---|
| 邻居投票纠正（路线 C） | 离散 AI 标签 | 纠正率 2.2%（连贯误标区邻居与错误自洽） | 修不动 |
| VLM 特征净化（路线 B） | 连续 VLM 特征 | ~0（平滑对 prototype 匹配近似等变，决策不变） | 修不动 |
| VLM 置信门控（P1 消融） | 低置信 Novel 赋值 | 可移除类错但**必降 recall**（正确/类错在置信上重叠） | 非免费 |
| 有界 C（纠正 + 强 B2N 回退） | 标签 + energy 回退 | energy 阈值抓 b2n 时误伤一半正确点 | 非免费 |

**统一根因（四重确认，数学上钉死）**：AI 噪声的污染主体是**连贯区域误标**
（class_wrong，148 万，VLM 置信中位数 0.10）——整块区域被 VLM/AI 归入同一错误类。
"正确类"信息不存在于任何可用证据中（全部与产生错误的 VLM/AI 同源）。
- 纠正型（保 recall）只修 2% 类错 → precision 提不动（门槛①不可达）；
- 移除型（提 precision）必伤正确点 → recall/misfilter 爆炸（门槛②③不可达）。

## 3. P0 结论（仍成立且是核心资产）

1. 证据分辨力：energy 对 B2N 0.763 ✓；组合证据 0.73/0.76 ✓；**oracle（邻居 GT 投票）
   0.9997** —— 几何信号足够，缺的是干净标签源。
2. 操作点净收益 ≤10% 误滤下 +28.4 万 ✓。
3. 通道关联：class_wrong 100% 进 hard（真实污染路径），b2n_fp 0%。

## 4. 最终建议

**净化路线（路线 B/C/PAP-C 全部方向）在现有证据体系内不可行**——瓶颈不是
"AI 输出/输入太脏可净化"，而是"产生错误标签的信号本身（VLM 同源）无法提供正确类"。

**诚实的下一步选项（按可行性排序）：**

| 选项 | 内容 | 预期 | 性质 |
|---|---|---|---|
| **A. 收紧 AI 置信门控** | class_wrong 点 VLM 置信中位数 0.10，AI 对低置信点补全过激进；给 AI 补全加 VLM 支持下限 | 减少 class_wrong 生成，precision-recall 权衡 | 低风险，可快速测 |
| **B. 自监督几何 teacher（Sonata 式）** | 用无 Base 偏置的几何模型为邻居投票提供干净标签源（仿 GeoPurify 20 场景微调 affinity） | 有真正纠正能力的长期路线 | 工程量大 |
| **C. 有界净化 + v6 通道配套** | CORRECT-only（+0.24pp、recall 保持）+ v6 Hard Participation，跑 full20 验证 | 预期 ΔHM 接近 0（纠正量 2.2% 太小） | 3.5h full20，预计边际 |

**不建议**：继续调规则式仲裁器阈值或特征净化参数（两处均已到机制上限）。

## 5. 关键资产（可回溯）

```text
逐点记录   : exp/scannet200/geopurify_p{0,1}_capture_*_run1/geopurify_p0_records.npz
            （826MB / 984MB，含 GT/AI 标签/邻居投票/energy/VLM 置信/channel）
路线 B 记录 : exp/scannet200/geopurify_routeB_strong_full_*_run1/geopurify_p0_records.npz（986MB）
分析脚本   : scripts/analyze_p1_arbitrator.py / _composition / _confidence_gate / _correct_only
代码       : pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py（诊断）
            + novel_adapter_v3u_fusion_trainer.py（P0 邻居存储 + 路线 B 特征净化，均默认 OFF）

结论一句话：
  PAP-C 净化方向（B/C 全系）因"连贯区域误标 + 同源证据无法提供正确类"而不可行；
  污染主体是低 VLM 置信的 class_wrong 直接写 hard（148 万，26.8% 硬监督）。
```
