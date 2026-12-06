# 兼容旧命名（scene0645_00 全验证场景）

本文件夹是 `fig1_素材_全验证场景_0645/` 的**同名别名拷贝**，文件名沿用最早的 `NN_` 命名，
方便画图脚本原样替换、不用改引用。内容与上级目录的 V*/S* 文件**逐字节相同**。

| 旧命名（本文件夹） | 上级目录原名 | 内容 |
|---|---|---|
| `01_input_unlabeled.png` | `V1_input_scene.png` | Unlabeled 3D Indoor Scene（RGB） |
| **`02_teacherA_pseudo.png`** | **`V2b_teacherA_pseudolabels.png`** | **Teacher A 伪标签散点（77,115 新类点）** |
| `02b_teacherA_2dmask.png` | `V2_teacherA_2dmask.png` | Teacher A 小图：RGB + 2D mask 框 |
| `03_teacherB_instances.png` | `V3b_teacherB_instances.png` | Teacher B 实例彩色 |
| `03c_teacherB_superpoints.png` | `V3c_teacherB_superpoints.png` | Teacher B 超点（示意） |
| `04a_agreement_all.png` | `V4a_agreement_all.png` | 双师伪标签散点（蓝 A / 黄 B） |
| `04b_agreement_consensus.png` | `V4b_agreement_consensus.png` | 门控后共识点 + 虚线圈 |
| `04_consensus_anchors.png` | `V5_consensus_anchors.png` | Consensus Anchors（浅蓝结构 + 橙点，14,013 个） |
| `05_merged_supervision.png` | `V6_masked_supervision_field.png` | 三源监督场（灰 masked / 蓝 base / 橙 novel） |
| `05b_merged_supervision_zoom.png` | `V6b_supervision_field_zoom.png` | 同上，锚点最大簇放大 |
| `07_base_supervision.png` | `V7_base_supervision.png` | Base Supervision（蓝 = base 标注点） |
| `08_anchor_guided.png` | `V8_anchor_guided.png` | Anchor-Guided Weighting（密点云 + 粗橙点） |
| `06_predicted_segmentation.png` | `V11_output_segmentation.png` | **我们模型对该验证场景的预测分割**（held-out） |
| `09_class_weights.png` | `S9_classaware_bars.png` | 类权重条（橙 = 𝓗） |
| `10_audit_hist.png` | `S10_audit_hist.png` | 教师审计直方（灰可靠 / 粉噪声） |
| `11_legend.png` | `V12_legend.png` | 该场景 42 类色例条（无点云） |
| `11b_output_with_legend.png` | `V12_output_with_legend.png` | 输出分割 + 色例条合成图 |

注意：**本包（0645）没有 `S` 前缀文件**。`S2b_teacherA_pseudolabels.png` 属于 `fig1_素材_v2/`
（那套机制面板用的是训练场景 scene0040_01）；本包统一用 `V` 前缀 + 这里提供的旧命名别名。
