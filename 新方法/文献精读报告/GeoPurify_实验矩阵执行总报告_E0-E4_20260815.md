# GeoPurify 实验矩阵执行总报告（E0–E4，2026-08-14/15）

> 依据：`GFS_VL_GeoPurify_系统实验评估_20260814.md` §Recommendations 实验矩阵（E0→E4）
> 执行环境：a800 GPU 3/5/7，阻塞用 wait_remote_experiment.py（单次 ≤30min，先验证 GPU 负载）
> 详细 E1 结果见 `GeoPurify_E1_因果瓶颈阶梯结果_20260814.md`

---

## 执行总览

| 阶段 | 内容 | 状态 | 产出 |
|---|---|---|---|
| E0 | manifest/checksum/分母审计 + Route B 对账 | ✅ 完成 | evidence_manifest_20260814.json |
| E1-offline | oracle 阶梯 / risk-coverage / noise topology / dose-response | ✅ 完成 | 全部与 v7 报告逐点一致 |
| E1-full | B1/B2/B3/B4/B5 × 5 seed + B6 诊断（20 full20 + 6 smoke） | ✅ 完成 | 配对统计 + 预注册判定 |
| E2 | regis2-5 独立确认 | ⚠️ 前置障碍 | regis2-5 adapter 校准失败（已诊断）；regis1 adapter 意外覆盖已恢复 |
| E3 | 忠实 GeoPurify（Sonata teacher） | ❌ 不可行 | 服务器无 Sonata/affinity teacher 权重 |
| E4 | RCSI（独立区域教师） | ❌ 不可行 | 无 Open3DIS/RegionPLC 外部模型资源 |

---

## E0 审计结论

1. **Route B 311/312 对账**：audit 层一致（312 batches / 34,219,919 点）；差异在 P0 capture 层
   （routeB 丢 1 个捕获 batch，几何净化同时 +43,198 已知点 coverage 扩张）→
   RouteB 百分点为近似值；
2. **manifest 固化**：baseline/routeB records npz、baseline checkpoint、adapter checkpoint
   SHA256 已记录；
3. **分母口径**：entry precision（51.05%）≠ hard precision（73.22%），B2N 保持正确 Base 标签
   不计入 hard 噪声——报告口径确认。

## E1 核心结论（详见 E1 报告）

```text
B1 AI-off        ΔHM −0.0156（5/5 负，t=−8.68）→ AI 补全价值巨大
B2 v7a gate      ΔHM +0.0046（5/5 正）
B3 v7b gate+HP   ΔHM +0.0051（5/5 正）
B4 random-drop   ΔHM +0.0049（4/5 正）→ 与置信度选择无差异（B4−B2 t=0.24）
B5 oracle-drop   ΔHM −0.0005（中性；92% 删除剂量）
B6 oracle-correct HM 0.3189（崩）→ RCPL 候选/partial 结构与大量 hard-GT 替换不兼容
剂量响应：删除 19% → +0.005；92% → 0；100% → −0.016

预注册判定：
  R3「matched random-drop 不复现 v7 收益」→ 证伪（B4 ≈ B2/B3）
  → v7 收益机制修正：abstention 剂量（coverage-risk 权衡）而非置信度选择
  R1/R2（AI oracle AGR）→ 不可评估（B6 崩）
  R4（AI-off 损失含 coverage 成分）→ 成立
综合：「AI 是全局主瓶颈」不成立；路线转向 coverage-risk 优化与多源噪声。
```

## E2 前置评估（重要发现）

1. **regis2-5 support adapter 校准失败**：residual 网络在 regis2-5 support 集上
   AUC≈0.51~0.57（近随机），无法满足 v3 risk 约束（target_ratio=2.5,
   base_fp_tolerance=0.0015）→ calibration_pass=False, accepted=0。
   regis1 同管线 calibration_pass=True。这是 support 注册集的数据固有差异，
   不是代码缺陷。**E2 在现协议下不可直接执行**；需先放宽/重构校准约束
   （协议修改，需用户决策）或使用降级 adapter（校准关闭，promotion_enabled=False）。
2. **事故记录与修复**：E2 前置 adapter 训练曾覆盖 regis1 的
   novel_class_adapter_ucgra_v3_last.pth（`_checkpoint_path()` 复用
   adapter_checkpoint 配置作保存路径，regis2-5 config 继承 regis1 路径）。
   **已通过同配置重训恢复**（mtime 2026-08-15 12:01，calibration_pass=True，
   v7b 1-epoch smoke HM 0.4299 行为正常）；regis2-5 config 的 adapter_checkpoint
   已改为各自目录，防止再覆盖。

## E3/E4 不可行性依据

- E3 需要 Sonata/PTv3 teacher 蒸馏 affinity 网络（K=96/temp=0.05/T=18 忠实复现）；
  服务器 pretrain_weights 仅 backbone_weights/sparseunet32_636.pth，无 Sonata 权重；
- E4 需要独立区域语义教师（Open3DIS/RegionPLC 等）构造条件误差相关度 ρ_err；
  服务器无此类外部模型与多视图 2D 管线。

## 交付清单

```text
报告：
  文献精读报告/GeoPurify_E1_因果瓶颈阶梯结果_20260814.md（E1 全量）
  文献精读报告/GeoPurify_实验矩阵执行总报告_E0-E4_20260815.md（本文件）
代码（config-gated，默认 OFF，基线不受影响）：
  pointcept/datasets/scannet.py        +novel_gt oracle 字段
  pointcept/datasets/transform.py      Collect/Dropout/GridSample/SphereCrop 携带 novel_gt
  pointcept/engines/novel_adapter_v3u_fusion_trainer.py  E1 四臂 gate（B1/B4/B5/B6）
  备份：*.pre_e1_20260814
configs：e1_b{1,4,5,6}_*_20260814.py（4 个）、rcssa_support_regis{2,3,4,5}_20260815.py（4 个）
训练产物（服务器，全部 done=0）：
  geopurify_e1_b{1,4,5}_full20_k5_regis1_20260814_seed{5032528,20260812,5032529,5032530,5032531}_run1/
  geopurify_e1_b6_full20_*_seed5032528_run1/（诊断）
  geopurify_v7a_matched_full20_*_20260814_seed{5032530,5032531}_run1/（B2 补全）
  ucgra_v3_rcssa_support_full_k5_regis{1(恢复),2,3,4}_20260815_run1/（E2 前置）
```

## 建议的下一步（需用户决策）

1. **E2 协议调整**：决定 regis2-5 校准约束（放宽 target_ratio/base_fp_tolerance 或
   接受 promotion_enabled=False 的降级 adapter）后，执行 regis2-5 × ≥3 seed 配对
   （B0+v7b，≥12 对 ≈ 60h GPU）；
2. **E4 U0-U1 离线可先做**：U0（v7 score precision/recall/coverage）已有数据；
   U1（superpoint/component 聚合）需要连通分量实现——可作为本地分析先行；
3. **E3**：需外部获取 Sonata teacher（或等效 affinity 蒸馏权重）后启动。
