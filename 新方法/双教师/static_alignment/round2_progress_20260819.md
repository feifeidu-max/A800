# 第二轮执行记录（2026-08-19，Goal round 2/256）

## 本轮完成项

### 1. Smoke 三臂全部跑通（1 epoch / bs2 单卡 / regis1 —— 接口验证，非正式指标）
| arm | student | AI | Eval result: Final (mIoU/BASE/NOVEL/HM) | 状态 |
|---|---|---|---|---|
| S0-H | HOP3D | **off** | 0.2793 / 0.6542 / 0.1793 / 0.2815 | ✅（第1轮） |
| **S0-H-on** | HOP3D | **on** | **0.3041 / 0.6800 / 0.2039 / 0.3137** | ✅（本轮） |
| **S0-G-v2** | GFS-VL 原版 | **off** | **0.2439 / 0.6681 / 0.1308 / 0.2188** | ✅（本轮） |

- 说明：1-epoch/bs2 smoke 只验收接口（loss 有限、OGD/熵损失正常、PS 过滤在跑、312 场景验证出终端 Eval、无 NaN/OOM）。数字不跨等比较；正式 80ep 才回答 AI/HOP 因子。
- S0-G 初版用的是 k1-smoke 配置（2 样本、无 evaluator hooks）→ 仅训练接口通过；为本轮用全 hooks 重跑 v2 得完整终端结果。

### 2. S0-H 正式训练已挂起（长任务，跨轮继续）
- `RUN_ID=s0h_formal_regis1_scannet200_k5_aioff_20260819`（HOP3D Phase-2, 80ep, regis1, AI-off, bs2, GPU 0）
- 进度：epoch 2/80（15:45，step 59/600），EAT ~33:50:17（≈34h）；loss/orth/ce/me 全部正常。
- 产物：config `s0h_formal_regis1_scannet200_k5_aioff_20260819.py` + `run_s0h_formal_regis1_20260819.sh`（均已落盘服务器）。

### 3. 本轮新增代码/配置（`双教师/static_alignment/` + 服务器）
- `patch_gfsvl_ai_off.py`：给 **gfs-vl-official** GFS_VL_Trainer.target_calibrate 加 `enable_ai` 门（默认 True 保留官方路径）→ 支撑 S0-G 的 AI-off。
- `s0hon_phase2_bs2_..._smoke_20260819.py` / `s0g_v2_phase2_k5_..._smoke_20260819.py` / `s0h_formal_regis1_..._20260819.py` + 对应 run scripts。
- 服务器：`HOP3D/configs/scannet200/`、`gfs-vl-official/pointcept/engines/train.py`（enable_ai 门已打补丁并验证）。

## 状态
- **P0 ✅（v8 证据 gt_align=1.0）｜P1-v3 ✅（agreement 66%、Q_OR 21%、B-PS 48.8% vs A 39.3%）｜P2 smoke S0-H / S0-H-on / S0-G ✅**。
- **S0-H 正式（80ep/regis1）后台运行中**（~34h，跨多轮）；S0-G 正式、S0-H-on 正式、以及 regis2-5 待 S0-H 完成后按计划排期。
- S1-H / S4-H 仍受 train-side Open3DIS cache 缺失阻塞（§8.2）。
- GPU 占用：0=我们 formal，1/2=smoke 已结束，等待下一轮排正式 cell。

## 下一轮起点
1. 校验 S0-H 正式是否持续健康（epoch 数 / loss / 无 OOM）。
2. 在 smoke 结束后空出的 GPU 1/2 上排 **S0-H-on 正式（regis1, 80ep）** 与 **S0-G 正式（regis1, 80ep）**，保持 factor 分解的最小 cell 集合。
3. S0-H 完成后跑 regis2-5 及配对统计（§11.3）。
