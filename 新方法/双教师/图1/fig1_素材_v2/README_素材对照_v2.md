# 图 1 v2 素材包（按新版框架图的点云图位逐个渲染）

生成：2026-09-08 ｜ 全部真实数据 ｜ 300 dpi PNG，可直接贴上去覆盖示意图

## 场景策略（重要）

- **机制类面板**（教师/共识/锚点/监督场）：用训练场景 **scene0040_01**——锚点只存在于训练集，这批面板必须是它才有真实锚点。
- **输入与输出**：用验证场景 **scene0064_01**（同一房间进、同一房间出），且是我们模型的真实预测，**无训练集泄漏**。
- 两处房间不同是刻意为之：机制面板展示训练侧监督构成，输入/输出展示验证侧结果。若你坚持全图同一房间，可把 S1/S11 也换成 scene0040_01，但那样输出面板来自训练场景，审稿人有理由质疑。

## 图位 → 素材对照

| 图位（按 v2 版式） | 文件 | 说明 |
|---|---|---|
| 最左 "Unlabeled 3D Indoor Scene" | `S1_input_scene.png` | scene0064_01 原始 RGB 点云 |
| Teacher A 框左侧小图 | `S2_teacherA_2dmask.png` | RGB + 蓝色 2D mask 框（框住单把扶手椅的真实投影） |
| Teacher A 框右 "semantic pseudo-labels" | `S2b_teacherA_pseudolabels.png` | 教师 A 逐点伪标签散点（4.0 万点，无背景） |
| Teacher B 框 "3D instances" | `S3b_teacherB_instances.png` | Open3DIS 实例彩色马赛克（全屋 17.1 万有效点） |
| Teacher B 框 "superpoints" | `S3c_teacherB_superpoints.png` | 局部区域超点分组色块 |
| Cross-Teacher Agreement 左簇 | `S4a_agreement_all.png` | 双师伪标签散点（蓝=A / 黄=B），可见错开 |
| Cross-Teacher Agreement 右簇 | `S4b_agreement_consensus.png` | 双师一致点（橙）+ 虚线共识圈 |
| Consensus Anchors 大图 | `S5_consensus_anchors.png` | 浅蓝房间结构 + 橙色锚点（9,562 点，落在白板/沙发/桌面/显示器） |
| Masked Supervision Field 全景 | `S6_masked_supervision_field.png` | 灰=background(masked) / 蓝=base(labeled) / 橙=novel(anchors) |
| Masked Supervision Field 放大 | `S6b_supervision_field_zoom.png` | 同上，锚点最大簇区域放大 |
| Base Supervision (Unchanged) | `S7_base_supervision.png` | 蓝=base 标注点（灰=其余忽略），虚线圈标出密集区 |
| Anchor-Guided Weighting 小图 | `S8_anchor_guided.png` | 密集浅蓝点云 + 少量粗橙锚点（“强监督只给干净锚点”） |
| Class-Aware Weighting 小图 | `S9_classaware_bars.png` | 57 类权重条：橙=𝓗 类（降权），灰=其余 |
| Full-Set Teacher Audit 小图 | `S10_audit_hist.png` | 45 新类精度直方：灰=可靠类，粉=噪声类 𝓗 |
| 右端 "3D Semantic Segmentation Output" | `S11_output_segmentation.png` | 我们模型对 scene0064_01 的逐点分割（蓝=扶手椅/橙=茶几/棕金=书架/绿=地面/红=门） |

配色与草图一致：base 蓝 `#3b7dd8`、masked 灰、锚点橙 `#ff7a1a`、教师 A 蓝、教师 B 黄、噪声粉 `#e8617a`。

## 复现

```bash
# 800 上：
python3 /duqifei/duqifei/fewshot/HOP3D/figs/make_fig1_v2_materials.py
# 输出 -> /duqifei/duqifei/fewshot/HOP3D/figs/fig1mat_v2/
```

改场景：脚本顶部 `SC`（机制场景，训练集）、`SV`（输入/输出场景，验证集）；改视角：`ELEV/AZIM`。

## 备注

1. `S3c` 的超点分组是按 0.12 m 体素量化渲染的示意（真实超点缓存未在本地留存），如需严格一致可用 Open3DIS 的 superpoint 输出替换。
2. `S2` 的蓝框是"2D mask"的示意投影（真实 2D mask 是图像域产物，点云图上用物体投影框表达）。
3. `S9/S10` 为紧凑版（无坐标轴），尺寸按占位小图设计，直接缩放贴合即可。
4. 上一版素材（`fig1_素材/`）中的 04/05/07/08/09/10 仍是有效参考，如需旧版式可继续使用。
