# 全验证场景素材包（整图零泄漏版）

## 这套素材解决什么问题

原版图的 **Predicted 3D Segmentation** 面板用了训练场景 scene0040_01，图注若不加说明，
审稿人可质疑"用训练集画面充当定性结果"（数据泄漏）。本包把**整张图的全部点云面板**重建在
**同一个验证场景**上，输出面板即该场景的 held-out 预测，全图无泄漏、无房间切换。

## 两套房间可选（同一脚本一行切换）

| 版本 | 房间 | 共识锚点 | 模型 novel IoU | 特点 |
|---|---|---|---|---|
| **`fig1_素材_全验证场景_0645/`（推荐）** | scene0645_00 | **14,013** 点，5 个新类物体簇（couch 7,927 / bathtub 2,661 / toilet 1,840 / tv 1,172 / picture 413） | 0.513 | 锚点面板丰富、多物体，叙事完整 |
| `fig1_素材_全验证场景/` | scene0064_01 | 790 点，全部为 couch | 0.68 | 房间最漂亮、模型最强，但锚点仅一簇 |

## 面板对照（文件名两套一致）

| 图位 | 文件 | 数据出处 |
|---|---|---|
| Unlabeled 3D Indoor Scene | `V1_input_scene.png` | 验证场景原始 RGB 点云 |
| Teacher A 小图（2D mask） | `V2_teacherA_2dmask.png` | RGB + 单件物体投影框（armchair） |
| Teacher A "pseudo-labels" | `V2b_teacherA_pseudolabels.png` | RegionPLC 验证集证据 `ps_pred`（0645：77,115 新类点） |
| Teacher B "3D instances" | `V3b_teacherB_instances.png` | Open3DIS 目标 `v2_open3dis_only`（0645：22,439 点），按 0.08 m 体素连通域着实例色 |
| Teacher B "superpoints" | `V3c_teacherB_superpoints.png` | 0.12 m 体素分组（示意） |
| Cross-Teacher Agreement 左 | `V4a_agreement_all.png` | 双师伪标签散点（蓝=A / 黄=B） |
| Cross-Teacher Agreement 右 | `V4b_agreement_consensus.png` | 双师一致 + 门控后的共识点（橙）+ 虚线圈 |
| Consensus Anchors | `V5_consensus_anchors.png` | 浅蓝结构 + 橙色共识锚点 |
| Masked Supervision Field（+放大） | `V6_masked_supervision_field.png` / `V6b_..._zoom.png` | 灰=background(masked) / 蓝=base(labels) / 橙=novel(consensus) |
| Base Supervision (Unchanged) | `V7_base_supervision.png` | 蓝=base GT 标注点，虚线圈标密集区 |
| Anchor-Guided Weighting | `V8_anchor_guided.png` | 密集点云 + 少量粗橙共识点 |
| 3D Semantic Segmentation Output | `V11_output_segmentation.png` | **本模型对该验证场景的真实预测**（held-out） |
| 类别色例 / 图例合成 | `V12_legend.png` / `V12_output_with_legend.png` | 0645 预测出现 42 类，前 16：wall/floor/bed/armchair/couch/door/curtain/shower wall/backpack/shower curtain/mirror/cabinet/ceiling/window/clothes/pillow |
| Class-Aware Weighting / Teacher Audit | `S9_classaware_bars.png` / `S10_audit_hist.png` | 与场景无关的全局统计（与 v2 包同源） |

## 共识锚点的构造（与训练侧门控一致）

训练侧建包规则（`build_dual_teacher_anchor_targets_v4.py`）：

```
anchor = agreement(A_label, B_label) ∧ novel
       ∧ (conf_B ≥ θ_c)            # 逐类标定门（calibration_v2）
       ∧ (prob_VLM ≥ min_regionplc_prob) ∧ (margin_VLM ≥ min_regionplc_margin)
```

验证集缓存缺 **B 的逐点置信**（`conf_B`），因此本包应用了可复现的三项：
**双师一致 ∧ VLM 概率门 ∧ VLM 边际门**（`min_regionplc_prob = 4e-06`、`min_regionplc_margin = 0.032764`，
取自 `calibration_v2/regis1.json`）。逐类 θ_c 门在训练包中生效（面板数字以训练包为准：4.12M 锚点 / 2.36% / 纯度 76.7%）。
README 与图注如需严格表述，建议写 "consensus points after the two-teacher agreement and VLM gates"。

## 数字

- scene0645_00：A 新类伪标签 77,115 ｜ B 22,439 ｜ 一致 14,029 ｜ **共识 14,013**
- scene0064_01：A 14,412 ｜ B 6,968 ｜ 一致 965 ｜ **共识 790**
- 模型对该场景实测 novel IoU（我们 K5 regis1 模型，312 验证场景之一）

## 复现 / 换房间

```bash
# 800 上：
sed "s/^S = 'scene0645_00'/S = 'scene0064_01'/" make_fig1_val645.py > make_fig1_val.py && python3 make_fig1_val.py
# 输出 -> figs/fig1mat_val{645}/  ；换任意验证场景只改第一行 S
```

## 图注建议

> **Fig. 1.** ... The predicted segmentation is produced by our model on a held-out validation scene.

若沿用"机制面板用训练场景、输出用验证场景"的混合方案，则图注写：
> ... the rightmost panel shows a held-out validation scene.

## 与旧包的关系

- `fig1_素材_v2/`、`fig1_素材/`、`assets/`：机制面板来自训练场景 scene0040_01（锚点最丰富：9,562 点 / 8 类，
  是训练真正使用的锚点包），输出面板如需 held-out 请用本包或 `S11_output_segmentation.png`（scene0064_01）。
- 本包是全验证版：观感统一、零泄漏，代价是锚点数量比训练包少（验证场景上教师 B 覆盖更窄）。
