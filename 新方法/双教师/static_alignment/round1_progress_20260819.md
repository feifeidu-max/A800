# 双教师+静�态v3+HOP3D 执行轮次记录（2026-08-19）

> Goal round 1/256 ｜ 目标：按 `Open3DIS_PS修复_HOP3D学生端实验计划_20260819.md` 用 ssh a800 严格执行实验，
> 显卡限定 0-2，网络慢需耐心重试，阻塞等待用 `wait_remote_experiment.py`（≤1h/次）。
> 本文件记录本轮完成项、关键修复、P1-v3 数字与下一步阻塞点。静态对齐基线 = `静态对齐重做报告_20260819.md`。

## 1. 本轮完成项（全部可复核）

### 1.1 P0 数据与协议层
- 确认官方掉落仍为 val-only；`point_evidence_v3/{gsam,isb}`（312×2 npz）已在服务器（上一轮已建）。
- **v8 RegionPLC 证据重生成（关键修复）**：
  - 根因1：`OriginAwareSphereCrop` 裁剪列表不含 `point_index` → 数组与顶点 id 错位（旧 v1 dump 同样错位）。
    修复：在该裁剪的 key 表加 `point_index`（`novel_adapter_v3u_fusion_audit_trainer.py`）。
  - 根因2：fork 的 GT/lookup 用 **base-first** 顺序（wall=11,chair=9,floor=10…），不是
    `CLASS_LABELS_BASE_NOVEL`（wall=1,chair=3,floor=0…）。审计时按名称 bijection 转换（`bf2bn`）。
  - 产物：`/chencen005/users/duqifei/regionplc_val_evidence/v8/`（312 npz + 312 check.json）；
    **外部对齐自校验 `gt == seg2gfs(segment200[point_index])` 均值 = 1.000**。
  - 代码：`novel_adapter_v3u_geopurify_p1_keyed_v2_trainer.py`
    （GFS_VL_GeoPurifyP1KeyedV2_Trainer）+ 配置 `_p1_keyed_v2_20260819.py` + `run_p1_keyed_v2_dump_20260819.sh`。

### 1.2 P1-v3（计划 §7/§10-P1 强制重算，已完成）
312 val × 双变体，A=RegionPLC v8、B=Open3DIS v3，GT 对齐可信（gt_align=1.0）：

| 指标 | GSAM | ISB |
|---|---:|---:|
| B 覆盖（all/object/PS/AI） | 59.2%/56.2%/52.1%/46.1% | 62.7%/60.9%/55.2%/52.8% |
| B 精度（all/object/PS/AI） | 33.1%/48.8%/48.8%/26.6% | 33.2%/47.7%/48.7%/25.8% |
| A 精度（PS/AI） | 39.3%/16.6% | 同 |
| agreement precision | 65.9% | 65.2% |
| Q_OR = P(B 对|A 错) | 21.0% | 20.7% |
| rho_err | 0.531 | 0.533 |

旧 P1（52.6%/77%/92.6%/74.5%/80-83%）全部作废 → 新真相见
`P1v3_重算结果_20260819.md`。结论：B 在 PS 区仍是第二证据源（+9.5pp），但
Q_OR 21% → S2 selective-override 按计划 §12.1 门槛**不通过**；S1 agreement-only 精度≈66%
仍可作安全 anchor 臂；C 阈值需按新 Q_OR 重校。

### 1.3 训练栈准备（HOP3D）
- Phase-1 checkpoint 确认存在：`HOP3D/exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth`（723MB）+ `gradient_basis.pth`。
- HOP3D Phase-2 官方配置（w_orth=0.1, bs8fallback, me_mode=kl, w_me=0.2, w_ce=0.1）已读取并理解。
- **AI-off 实现**：给 HOP3D `GFS_VL_Trainer.target_calibrate` 加了配置门 `enable_ai`
  （默认 True 完全保持官方路径；False 时只保留 PS 过滤后的目标，-1 不补全）——
  对应计划 §5.1 AI-off 主线。补丁脚本 `patch_hop3d_ai_off.py`（已验证落盘）。
- S0-H smoke 配置：`s0h_phase2_scannet200_k5_regis1_aioff_smoke_20260819.py`
  （继承官方 bs8fallback，加 enable_ai=False，epoch=1, regis1）。

## 2. S0-H smoke 状态与阻塞

- 已两次尝试 `run_s0h_smoke_v2`（GPU 1）：
  - 第一次：GPU 1 当时被他人占 55GB → `orthogonal_decompose` 需单张 ~35GB → OOM。
  - 第二次：同样在启动瞬间 GPU 1 再次被他人 55GB 占用 → 同样 OOM。
- **根因**：HOP-Rep `orthogonal_decompose`（`default.py` L288 `proj2.unsqueeze(2)*s2` → [N,K_n,C]）单卡峰值大；
  bs8 → [819200,45,256] ≈ 38GB；GPU 0-2 有间歇 55GB 外来任务抢占。官方单卡 smoke 即用 bs2。
- **✅ S0-H smoke 已通过（bs2, 1 epoch, regis1, AI-off）**：
  - 训练 600/600 步完成，`seg_loss/orth_loss/ce_loss/me_loss` 全部有限且正常（OGD 正交损失 0.08，HOP-Ent 条件/边际熵均在跑）；
  - 验证 312/312 完成，逐类报表生成；`Eval result: Final mIoU=0.2793, BASE=0.6542, NOVEL=0.1793, HM=0.2815`（**smoke 非正式指标，仅验收接口**）。
  - 运行：`RUN_ID=s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819`（GPU 1）；
    日志 `HOP3D/exp/scannet200/RUN_ID/train.out`。
- **下一步（正式实验）**：
  1. S0-H 正式 Phase-2（80 epoch, regis1-5）需在低占用窗口用 bs2（或重构 chunked orthogonal_decompose 后 bs8）；
  2. S0-H-on（AI-on 对照）、S0-G（GFS-VL 学生对照）同口径；
  3. S1-H/S4-H 仍受 train-side Open3DIS cache 缺失阻塞（§8.2）。

## 3. 关键文件/产物索引

- 报告：`静态对齐重做报告_20260819.md`、`P1v3_重算结果_20260819.md`
- 审计 JSON（本地）：`p1v3_final_{gsam,isb}.json`；服务器：`/tmp/p1v3f_*.json`
- v8 证据（服务器）：`/chencen005/users/duqifei/regionplc_val_evidence/v8/`
- 代码：`static_alignment/novel_adapter_v3u_geopurify_p1_keyed_v2_trainer.py`、
  `patch_hop3d_ai_off.py`、`s0h_phase2_*.py`、`run_s0h_smoke*.sh`
- 服务器 HOP3D 改动：`HOP3D/pointcept/engines/train.py`（enable_ai 门）、
  `HOP3D/configs/scannet200/s0h_phase2_scannet200_k5_regis1_aioff_smoke*.py`
- 服务器 RCPL 改动：`gfs-vl-rcpl-incremental-exp/pointcept/engines/novel_adapter_v3u_fusion_audit_trainer.py`
  （OriginAwareSphereCrop 加 point_index）

## 4. 下一次 continue 的起点

1. 清除残留/空跑进程；检查 GPU 0-2 空闲窗口。
2. 以低点预算或 chunked HOP-Rep 重放 S0-H smoke（1 epoch, regis1, AI-off）；通过后验证
   finite loss / hard 点数 / Novel 非空 / OGD 投影 / 无 NaN。
3. P2 按优先顺序：S0-H、S0-H-on（AI-on 对照）、S0-G（GFS-VL 学生对照）。
4. P1-v3 新数字驱动的 S1/S3 规则（agreement-only ~66%）与 §7.3 阈值校准。
