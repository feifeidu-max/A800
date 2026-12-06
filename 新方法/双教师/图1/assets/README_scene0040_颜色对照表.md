# scene0040_01 预测分割的「颜色 → 类别」对照表

模型：双教师 K5 regis1（`dualteach_f2_anchor_v2a12_k5_regis1_20260902`，HM 0.4661）
数据：`figs/vis_dt_sc0040/scene0040_01/query_pred.npy`（266,218 点，35 个类别出现）
渲染：`S11_scene0040_prediction.png`（视角 elev −52° / azim −70°，点径 0.09）

## 交付文件（assets/）

| 文件 | 用途 |
|---|---|
| `S11_scene0040_prediction.png` | **Predicted 3D Segmentation 面板用图**（替换占位图） |
| `S11_scene0040_legend.png` | 该场景专用类别色例条（35 类，按点数排序），可直接贴图例区 |
| `S11_scene0040_prediction_with_legend.png` | 上图 + 色例条合成版（一图搞定面板+图例） |
| `S5_consensus_anchors.png` | 本轮已换上的 Consensus Anchors 浅蓝底版（一并归档） |

## 建议的图例取用（面板很小，取前 8–10 个即可）

| 类别 | 颜色 | 点数 |
|---|---|---|
| Wall 墙 | `#a9c8e8` | 56,643 |
| Bookshelf 书架 | `#8c6d31` | 46,287 |
| Floor 地面 | `#b5dfb3` | 41,756 |
| Desk 书桌 | `#ffe0a3` | 22,250 |
| Couch 沙发 | `#00b64f` | 10,040 |
| Computer tower 主机 | `#4a2545` | 8,854 |
| Chair 椅子 | `#f2a0bd` | 8,515 |
| Office chair 办公椅 | `#d6616b` | 8,422 |
| Window 窗 | `#9d8fd8` | 7,521 |
| Table 桌子 | `#ffb26b` | 7,262 |
| Monitor 显示器 | `#3a3a3a` | 6,123 |
| Whiteboard 白板 | `#f5f5f5`（近白，建议加灰描边） | 5,057 |

> ⚠️ 你现在图例上的 armchair / coffee table 是从 scene0064_01 那张抄的，在 scene0040_01 里
> armchair 没有预测点、coffee table 只有 8 点，务必替换。这个房间的主要看点是
> **书架 / 沙发 / 长桌 / 白板 / 显示器 / 办公椅**。

## 完整 35 类（按点数降序，供你按版面取舍）

| # | 类别 | 颜色 | 点数 | | # | 类别 | 颜色 | 点数 |
|---|---|---|---|---|---|---|---|---|
| 1 | wall | `#a9c8e8` | 56,643 | | 19 | trash can | `#7f7f7f` | 1,548 |
| 2 | bookshelf | `#8c6d31` | 46,287 | | 20 | keyboard | `#a9a9a9` | 1,036 |
| 3 | floor | `#b5dfb3` | 41,756 | | 21 | shoe | `#7b3f00` | 816 |
| 4 | desk | `#ffe0a3` | 22,250 | | 22 | backpack | `#61b29f` | 748 |
| 5 | couch | `#00b64f` | 10,040 | | 23 | object | `#c7c7c7` | 527 |
| 6 | computer tower | `#4a2545` | 8,854 | | 24 | mirror | `#d9e8f5` | 512 |
| 7 | chair | `#f2a0bd` | 8,515 | | 25 | lamp | `#ffd92f` | 477 |
| 8 | office chair | `#d6616b` | 8,422 | | 26 | clothes | `#4a90d9` | 365 |
| 9 | window | `#9d8fd8` | 7,521 | | 27 | bag | `#d4a0c8` | 187 |
| 10 | table | `#ffb26b` | 7,262 | | 28 | recycling bin | `#4472c4` | 158 |
| 11 | telephone | `#993fa0` | 6,898 | | 29 | box | `#5254a3` | 133 |
| 12 | monitor | `#3a3a3a` | 6,123 | | 30 | shelf | `#b08968` | 131 |
| 13 | ceiling | `#e5e5f0` | 5,653 | | 31 | tv | `#696969` | 111 |
| 14 | cabinet | `#98df8a` | 5,617 | | 32 | plant | `#3a9d5f` | 43 |
| 15 | door | `#d62728` | 5,253 | | 33 | file cabinet | `#6b8e23` | 36 |
| 16 | whiteboard | `#f5f5f5` | 5,057 | | 34 | curtain | `#17becf` | 25 |
| 17 | book | `#e7b416` | 4,515 | | 35 | coffee table | `#e8975a` | 8 |
| 18 | picture | `#3d8f8f` | 2,691 | | | | | |

## 复现（如需换视角或点径）

```bash
# 800 上：
python3 - <<'EOF'
import numpy as np, sys
sys.path.insert(0,'/duqifei/duqifei/fewshot/HOP3D/figs')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pcd_panel import render_panel, PALETTE
q = np.load('/duqifei/duqifei/fewshot/HOP3D/figs/vis_dt_sc0040/scene0040_01/query.npy')
p = np.load('/duqifei/duqifei/fewshot/HOP3D/figs/vis_dt_sc0040/scene0040_01/query_pred.npy')
col = np.array([matplotlib.colors.to_rgb(PALETTE[i]) for i in p])
fig, ax = plt.subplots(figsize=(4.4,3.6), dpi=300)
render_panel(ax, q[:,:3], col, elev=-52, azim=-70, s=0.09)
fig.savefig('out.png', bbox_inches='tight', facecolor='white')
EOF
```

推理落盘命令见 `fig1_素材_v2/README_素材对照_v2.md`「场景校验工具」一节。

## 场景说明（图注用）

该房间属于 ScanNet200 **训练集**，因此这张预测图适合作为**框架图内的示意面板**；
若需作为正文 held-out 定性结果，请改用验证场景版 `fig1_素材_v2/S11_output_segmentation.png`（scene0064_01）。
建议图注写法：*"Illustrative prediction on the same scene used in the pipeline."*
