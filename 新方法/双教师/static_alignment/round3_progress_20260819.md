# 第三轮执行记录（2026-08-19，Goal round 3/256）

## 本轮完成项

### 1. 最小可运行正式 cell 三臂全部挂起（并行 GPU 0/1/2）
| cell | student | AI | 配置/预算 | 状态 |
|---|---|---|---|---|
| **S0-H** | HOP3D | off | 80ep, regis1, bs2, GPU0 | ✅ 训练中（本轮 ep2/80 step~488，~38h EAT，loss/orth/ce/me 正常） |
| **S0-H-on** | HOP3D | on | 80ep, regis1, bs2, GPU1 | ✅ 训练中（GPU1 ~79GB/20%，AI-on 路径） |
| **S0-G** | GFS-VL 原版 | off | 20ep（原生预算）, regis1, bs2, GPU2 | ✅ 训练中（~3.2h EAT，loss 正常） |

- 覆盖 plan §7.4 中不依赖 train-side Open3DIS cache 的最小集合；S1-H/S4-H 仍 blocked（§8.2）。
- S0-G 使用 GFS-VL 原生 20ep 预算 = **不同训练预算参考对比**（plan §9.2 明确标注口径）。

### 2. P1-v3 修正（known-GT 口径）+ Arm 级 target 审计（§10-P1）
上一版把 `segment200=-1` 计入分母 → 精度被低估。修正为只在 annotated 点上计算（标准 hard-precision）：

| 核心指标 | GSAM | ISB |
|---|---:|---:|
| B 精度 (all/obj/PS) | 39.2/63.4/58.6% | 39.6/62.2/58.9% |
| A 精度 (PS/AI) | 52.7/44.5% | 52.7/44.5% |
| agreement | 77.3% | 77.1% |
| Q_OR | 38.3% | 38.4% |
| rho_err | 0.380 | 0.377 |

| arm (GSAM, val-desc) | precision | coverage | B2N-FP |
|---|---:|---:|---:|
| S0 vanilla PS | 0.5265 | 0.231 | 0.292 |
| **S1 agreement-only** | **0.9016** | 0.031 | 0.065 |
| S2 selective-override | 0.7074 | 0.105 | 0.028 |
| S3 agreement+veto | 0.9016 | 0.031 | 0.065 |
| S4 matched-random(S1 覆盖) | 0.5823 | 0.031 | 0.258 |

结论：S1 agreement-only 是**高分可审 anchor 臂**（90.2% @ 3.1%，相对同覆盖随机 +32pp）；Q_OR 38% → override 仍非主机制（< S0 52.7%）。cross-check：S0 == P1-v3 A-ps = 0.5265 ✅。
报告：`P1v3_known_G修正_20260819.md`。产物：`static_alignment/p1v3_known_{gsam,isb}.json`、`p1arms_{gsam,isb}.json`。

### 3. 新增服务器配置/脚本
- `HOP3D/configs/scannet200/s0hon_formal_regis1_*.py`、`s0h_formal_regis1_*.py`；`gfs-vl-official/configs/scannet200/s0g_formal_regis1_*.py`；对应 run_*.sh。
- 审计脚本：`server_p1v3_final.py`（known-only）、`server_p1_arms2.py`。

## 下一轮起点
1. 校验三正式 cell 健康；S0-G（~3.2h）完成后收其终端指标；S0-H / S0-H-on 长跑跨轮。
2. S0-G 完成后在空 GPU 排 S0-G 无需重跑？——按 plan 需要 regis2-5；先收 regis1。
3. regis2-5 + 配对统计（§11.3）在 regis1 全部完成后按期推进。
4. S1 arm（val-desc 90.2%）的 train 侧可行性仍取决于 train cache（§8.2 blocked 不变）。
