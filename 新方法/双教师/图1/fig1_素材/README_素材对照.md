# 图 1 素材包（Dual-Teacher Collaborative Distillation 框架图）

生成：2026-09-08 ｜ 全部素材来自项目真实数据，场景 = **scene0040_01**（ScanNet200 train，regis1 锚点包 v2c），
与草图一致地贯穿左半管道（无标注场景 → 教师 → 锚点 → 监督场），右下输出用我们模型在验证场景 scene0064_01 的预测。

## 素材 → 图 1 模块对应表

| 文件 | 对应图 1 位置 | 内容与数据出处 |
|---|---|---|
| `01_input_unlabeled.png` | 最左 "Unlabeled 3D Scene (Point Cloud)" | scene0040_01 原始 RGB 点云（data/ScanNet200/train） |
| `02_teacherA_pseudo.png` | Teacher A 框内彩色缩略图（"Point-wise pseudo-labels + confidence"） | RegionPLC 逐点伪标签（`regionplc_train_evidence/v1/regis1/scene0040_01.npz` 的 ps_pred，basefirst 空间按 57 类色板着色；覆盖 4.0 万点） |
| `03_teacherB_instances.png` | Teacher B 框 "3D instances + geometric cues" | Open3DIS 类别无关实例（`open3dis_cache/p2_bprime_v1/regis1/...` 的 instance_fc，tab20 实例色；17.1 万有效点） |
| `04_consensus_anchors.png` | 中央 "Consensus Anchors" 大图 | 锚点包 `f2_anchor_isb_regis1_v2c/scene0040_01.npz`：灰底=全部点，橙点=9,562 个锚点，清晰落在白板/沙发/桌面/显示器上；全包数字 4,117,620 锚点 / 174M 点 = 2.36%（manifest.json），纯度 76.7% |
| `05_merged_supervision.png` | "Merged Supervision Field" | 三源同图：蓝=base 人工标注（segment200∈12 基类，untouched），浅灰=教师在线伪标签，橙=离线共识锚点。与草图图例一一对应 |
| `06_predicted_segmentation.png` | 右下 "Predicted 3D Segmentation" | 我们的双教师模型（K5 regis1，HM 0.4661）对验证场景 scene0064_01 的逐点预测（figs/vis_dt_k5r1） |
| `07_audit_mass_precision.png` | 底部 "Teacher Audit (class-wise precision / pseudo-label mass)" | 全训练集教师审计 `train_point_audit_open3dis_20260825.json`：45 新类 precision×mass 散点，**红色 = 训练配置里真实的 22 个高噪声类 𝓻**（noise_class_ids），ω=0.4 |
| `08_complementary_teachers.png` | "Cross-Teacher Agreement / Complementary error modes" 数据证据 | 120 个训练场景现算：两教师逐类 precision 散点，43 个新类几乎全部偏离对角线（单师独强），韦恩图旁可直接引用 |
| `09_class_weights.png` | "Class scarcity weight / High-noise suppression" 模块旁 | 冻结配置的 57 类稀缺度权重条形图（绿），红色标出 𝓻 类（其 VLM 伪标签另乘 ω=0.4 压制）；权重 0.5–1.75 截断可见 |
| `10_calibrated_gates.png` | "Per-Class Calibrated Gate θ_c" 模块旁 | `calibration_v2/regis1.json` 的逐类标定门限 θ_c（橙），红色为 𝓻 类；couch 0.58、shoe 0.86 与冻结报告一致 |

候选场景比选副产品：`fig1mat_cand_scene*.png`（可删）。

## 数字速查（图 1 标注可直接用）

- 锚点：≈4.12M / 注册 ≈ 全集 4,117,620 点，覆盖 2.36%，包纯度 76.7%，离线冻结
- 双师互补：312 场景审计中两师一致区精度 92.5%（p1_audit_isb.json agreement_precision）
- 噪声压制：𝓻 = 22/45 新类（prec<0.5 且 mass≥2×10⁵ 全量审计口径），ω=0.4
- 再加权：锚点有效监督份额 1.93% → 4.24%（×2.20），长尾加权锚点量 ×51.8，高噪声梯度质量 −33.2%
- 学生输出：HM IoU 0.4661（K5 regis1）vs HOP3D baseline 0.4430

## 配色约定（与草图一致）

锚点/强调 = 橙 #ff7a1a ｜ base 标注 = 蓝 #4a90d9 ｜ 在线伪标签 = 浅灰 #c9c9c9 ｜ 𝓻/噪声 = 红 #d94f2b ｜ 稀缺度权重 = 绿 ｜ Teacher A 蓝 / Teacher B 黄 / Student 绿（矢量部分）

## 复现

```bash
# 在 800 上：
python3 /duqifei/duqifei/fewshot/HOP3D/figs/make_fig1_materials.py
# 输出 -> /duqifei/duqifei/fewshot/HOP3D/figs/fig1mat/
```

渲染/色板库与图 2/3 共用：`figs/pcd_panel.py`。改场景只改脚本顶部 `SCENE`；改视角改 `ELEV/AZIM`。

## 注意事项

1. 07 面板刻意**不画**判据虚线：该 json 是 open3dis 教师口径，个别红点不完全落在 prec<0.5 区域（𝓻 由训练时全量双师审计导出）；判据公式建议放矢量文字而非画进数据。
2. 08 的口径是"120 个训练场景、对 GT 现算"（README 注明即可，与审计算法一致）。
3. 素材均为 300 dpi PNG；点云面板已栅格化，直接拖入 PPT/Illustrator 与矢量框图组合即可，建议图 1 整体导出 PDF。
