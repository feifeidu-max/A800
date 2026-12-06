# GeoPurify E1：因果瓶颈阶梯 结果报告（2026-08-14/15）

> 依据：`GFS_VL_GeoPurify_系统实验评估_20260814.md` §Recommendations E1
> 全部实验：GPU 3/5/7，matched full20 协议（NUM_GPUS=1、20 epochs、batch=12、val/test batch=1）
> 配对 seed 集：5032528 / 20260812 / 5032529 / 5032530 / 5032531（v8 已预注册）
> 每个 run：真实负载验证 → wait_remote_experiment.py 阻塞（单次 ≤30min）→ done=0

---

## 0. 执行摘要

**E1 因果阶梯完成（20 个新 full20 + 6 个 smoke）**。核心判定：

```text
1. AI-off（B1）: ΔHM −0.0156（5/5 负，t=−8.68）——AI 补全价值巨大，不能关闭；
2. v7 置信门控（B2/B3）: +0.0046 / +0.0051（5/5 正）；
3. matched random-drop（B4）: +0.0049（4/5 正）——与置信度选择无显著差异（B4−B2 t=0.24）；
   → 预注册规则 R3「matched random-drop 不复现 v7 主要收益」被证伪；
   → v7 收益机制修正为「abstention 剂量（coverage-risk 权衡）」，而非「VLM 置信度选择」；
4. oracle-drop 92%（B5）: −0.0005 中性；AI-off 100%（B1）: −0.0156 → 剂量响应曲线；
5. oracle-correct（B6）: 训练崩溃（HM 0.3189）——RCPL 候选/partial 结构与大量 hard-GT
   替换结构性不兼容（logit 对齐修复无效），语义纠错上限在本框架内不可直接训练测量；
6. 预注册主瓶颈规则 R1/R2 因 B6 崩溃不可评估；R3 证伪 → 「AI 是全局主瓶颈」判定不成立，
   路线应转向 coverage-risk 优化与多源噪声（与报告 Synthesis 一致）。
```

---

## 1. 实验矩阵与结果（HM）

| seed | B0 | B1 AI-off | B2 v7a | B3 v7b | B4 rand-drop | B5 oracle-drop | B6 oracle-correct |
|---|---|---:|---:|---:|---:|---:|---:|
| 5032528 | 0.4445 | 0.4278 | 0.4476 | 0.4486 | 0.4502 | 0.4390 | 0.3189† |
| 20260812 | 0.4437 | 0.4219 | 0.4460 | 0.4460 | 0.4429 | 0.4402 | — |
| 5032529 | 0.4283 | 0.4143 | 0.4348 | 0.4353 | 0.4355 | 0.4311 | — |
| 5032530 | 0.4326 | 0.4217 | 0.4405 | 0.4413 | 0.4373 | 0.4349 | — |
| 5032531 | 0.4260 | 0.4112 | 0.4290 | 0.4293 | 0.4339 | 0.4273 | — |

† B6 崩溃（训练-测试 Novel 崩塌，monitor/couch/tv 等高频类 −0.23~−0.63）——诊断点。

## 2. 配对 Δ（vs 同 seed B0）与统计

| 臂 | Δ 序列 | 均值 | sd | t | 正/5 |
|---|---:|---|---:|---:|---:|
| B1 AI-off | −0.0167/−0.0218/−0.0140/−0.0109/−0.0148 | **−0.0156** | 0.0040 | −8.68 | 0/5 |
| B2 v7a gate | +0.0031/+0.0023/+0.0065/+0.0079/+0.0030 | **+0.0046** | 0.0025 | 4.11 | 5/5 |
| B3 v7b gate+HP | +0.0041/+0.0023/+0.0070/+0.0087/+0.0033 | **+0.0051** | 0.0027 | 4.24 | 5/5 |
| B4 random-drop | +0.0057/−0.0008/+0.0072/+0.0047/+0.0079 | **+0.0049** | 0.0034 | 3.21 | 4/5 |
| B5 oracle-drop | −0.0055/−0.0035/+0.0028/+0.0023/+0.0013 | **−0.0005** | 0.0037 | −0.31 | 3/5 |

关键对照：
- **B4 − B2（随机 vs 置信度选择）**: +0.0026/−0.0031/+0.0007/−0.0032/+0.0049，均值 +0.0004，t=0.24 → 无显著差异；
- **B2 − B5（19% 置信度删 vs 92% oracle 删）**: 均值 +0.0051，t=4.41 → 删除剂量显著影响；
- **剂量响应**（infill 删除比例 → ΔHM）：18.9% → +0.0046~0.0049；92.1% → −0.0005；100% → −0.0156。

## 3. 预注册判定规则逐条

| 规则 | 判定 | 证据 |
|---|---|---|
| R1: AI oracle AGR 最大且 CI 下界高于 raw/PS | 不可评估 | B6 崩溃（oracle-correct 无法训练） |
| R2: AI oracle 解释 all-oracle gap ≥40% | 不可评估 | 同上 |
| R3: matched random-drop 不复现 v7 收益 | **证伪** | B4 +0.0049 ≈ B2 +0.0046（t=0.24） |
| R4: AI-off 损失不能只由 coverage 解释 | 成立 | B1 −0.0156；保留 8% 正确 infill（B5）即回补至 −0.0005 |

**综合判定**：「AI 是全局主瓶颈」**不成立**（无法通过预注册规则）。AI 是重要且可干预的
污染源（B1 证明其价值、B5 证明错误监督移除在中等剂量有效），但 v7 的收益机制是
**abstention 数量/覆盖率权衡**而非置信度选择——选择器（置信度 or 随机）无差异。

## 4. 机制洞察

1. **v7 收益归因修正**：v8 曾归因于"VLM 置信度选择有效"。E1 证明同等 per-class 配额下
   随机删除效果相同 → 增益来自删除配额（正则化/精度-覆盖权衡），不来自选择质量。
   这与报告 §v7 的「名称应是 VLM-confidence selective infilling/abstention」表述一致，
   但进一步表明 **selector 可以被简化**（甚至统一比例）而不损失增益——直接支持
   class-conditional coverage/risk 框架（C_c(τ)/R_c(τ)）而非更复杂的选择器。
2. **oracle-correct 结构性失败**：RCPL 的候选集基于 AI 预测构建（candidate_mask 由
   seg_preds 派生）；target 后修正 hard-GT 与 partial 候选冲突（B6v1），logit 注入
   未达候选构建路径（B6v2 无效）。语义纠错上限在本框架内不可直接训练测量；
   E1-offline 的 cache 级 oracle（hard precision 73.2%→100%）作为替代上限证据。
3. **B5 中性 vs B1 大损**：删除 92% 错误 + 保留 8% 正确 ≈ 中性；删除 100% → −0.0156。
   差值 ≈ 8% 正确 infill 的监督价值 → AI 补全的正确部分是高价值监督，abstention
   应保持"低置信拒绝"而非"全删"。

## 5. 实施细节（可复现）

```text
代码（config-gated，默认全 OFF，基线 bit-identical 不受影响）：
  pointcept/datasets/scannet.py       +novel_gt oracle 字段（BASETrain novel_lookup、
                                      REGISTrain get_data、_augment_with_novel_samples）
  pointcept/datasets/transform.py     Collect/RandomDropout/GridSample/SphereCrop
                                      自动携带 novel_gt（无 novel_gt 时不变）
  pointcept/engines/novel_adapter_v3u_fusion_trainer.py
                                      _ai_vlm_floor_gate 扩展 E1 四臂：
                                      adapter_fusion_ai_infill_enable (B1)
                                      adapter_fusion_ai_vlm_floor_random_drop + ratios (B4)
                                      adapter_fusion_ai_oracle_drop_enable (B5)
                                      adapter_fusion_ai_oracle_correct_enable (B6)
  备份：*.pre_e1_20260814
configs（继承 v3 k5 regis1）：
  e1_b1_ai_off_full20_20260814.py / e1_b4_random_drop_full20_20260814.py
  e1_b5_oracle_drop_full20_20260814.py / e1_b6_oracle_correct_full20_20260814.py
B4 per-class 配额：v7 gate（floor 0.08+17 豁免）离线审计的 per-class blocked 比例
（28 类非零，总删除 18.9% of infill）。
运行：scripts/run_geopurify_v7_full20_20260812.sh（CONFIG/TAG/CUDA_DEVICES/SEED 覆盖）
产物：exp/scannet200/geopurify_e1_b{1,4,5,6}_full20_k5_regis1_20260814_seed*_run1/
      （model/ + final_test/ + adapter_fusion_runtime_report.json，全部 done=0）
```

## 6. E0 审计交付（同轮完成）

```text
evidence_manifest_20260814.json（/tmp 与本地保留）：
  baseline records npz SHA256、routeB records npz SHA256、
  baseline checkpoint SHA256、adapter checkpoint SHA256
Route B 311/312 对账结论：
  audit 层一致（312 batches / 34,219,919 点，evaluation_data_key=val）；
  差异在 P0 capture 层：routeB 丢 1 个捕获 batch，几何净化同时使已知点 +43,198
  （coverage 扩张）；RouteB 百分点变化为近似值，严格结论需重跑 capture。
E1-offline（cache 级 oracle 阶梯，与 v7 报告数字逐点一致）：
  B0 hard prec 73.22% → B5 oracle-drop 100% / B6 oracle-correct 100%
  B7 raw/PS 修正 84.46%（infill cw 860,791 仍存）
  risk-coverage：τ=0.08 → coverage 53.2%、cw_rate 42.0%
  noise topology：cw 92.4% coherent（nbr_vote_top1_frac≥0.6）、7.6% mixed、0.01% fragmented
  dose-response（离线）：correction 0/25/50/75/100% → hard prec 73.2/79.9/86.6/93.3/100%
```

## 7. 下一步（按报告顺序）

```text
E2（独立确认）：regis2-5 支持 adapter 尚不存在（仅 regis1），需先训练
  ucgra_v3_rcssa_support_full_k5_regis{2..5}；然后 regis2-5 × ≥3 seed × (B0+v7b) 配对
  （≥12 对 ≈ 60h GPU）。本阶段仅完成资产盘点，未启动（资源边界）。
E3（忠实 GeoPurify）：Sonata teacher 权重不存在于服务器 → 不可行（需外部资源）。
E4（RCSI）：依赖独立区域教师（Open3DIS/RegionPLC）→ 不可行（需外部模型）。
```

**E1 结论对主线的指导**：v7 门控可简化为「per-class 固定 abstention 配额」而不损失
增益；重点应转向 coverage-risk 的 class-conditional 校准（E4 U3 方向）与多源噪声
（raw/PS 修正 84.46% 上限）。oracle-correct 不可训练测量是本框架的已知边界。
