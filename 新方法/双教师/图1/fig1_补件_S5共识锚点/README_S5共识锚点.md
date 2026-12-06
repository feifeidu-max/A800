# 补件：S5 共识锚点面板（Consensus Anchors）

本文件夹独立存放框架图 Consensus Anchors 面板的素材，共 1 张图。

## 文件

- `S5_consensus_anchors.png` — 浅蓝色房间结构 + 橙色共识锚点（300 dpi，可直接贴在 Consensus Anchors 框内）

## 内容与数据出处

- 场景：**scene0040_01**（ScanNet200 训练集，创客空间：书架、沙发、长桌、白板、显示器）
- 锚点来源：`/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1_v2c/scene0040_01.npz`
  的 `anchor` 字段（-1 = 非锚点）
- 本场景锚点数：**9,562** 个，覆盖 8 个新类（白板 3,156 / 沙发 2,878 / 显示器 2,296 / 书架 1,144 / 键盘 91 …）
- 全量锚点包规模：**4,117,620 / 174,350,109 = 2.36%** 训练点覆盖，包纯度 76.7%，离线冻结
  （`manifest.json`，1201 个训练场景）

## 为什么这张图有说服力

灰色/浅蓝的海 = 无标注场景；橙色岛屿 = 双师三关门控（VLM 概率+边际门 → 逐类标定门 θ_c → 双师一致）后幸存的少数高纯锚点。
它们**成簇落在完整的新类物体上**（而非散落在墙地结构上），直观证明教师知识只在新类无标注区以高纯度注入，
对应图注 "few-but-precise anchors"。

## 配色

- base / 结构点：浅蓝 `#a8c8e8`
- 共识锚点：橙 `#ff7a1a`
- 背景：白

## 复现

```bash
# 800 上：
python3 /duqifei/duqifei/fewshot/HOP3D/figs/make_fig1_v2_materials.py
# 输出 -> /duqifei/duqifei/fewshot/HOP3D/figs/fig1mat_v2/S5_consensus_anchors.png
```

## 备注

- 旧素材包 `fig1_素材/04_consensus_anchors.png` 是同场景同数据的**灰底**版本（灰底 + 橙锚点），
  如果最终版式想弱化"base 结构"、只突出锚点，用旧版更干净；想体现"锚点落在结构之上"则用本图（浅蓝底）。
- 若换场景，改 `make_fig1_v2_materials.py` 顶部 `SC` 后重跑即可。
