# 第六轮执行记录（2026-08-19，Goal round 6/256）

## 本轮事件与处理
1. **瞬时 OOM 事故**：16:21 前后有外部 ~47GB 进程落到 GPU0/GPU1，S0-H（ep3/80, ~70GB 峰值）与
   S0-H-on（ep1 末）双双 `CUDA out of memory` 退出；S0-G（GPU2）不受影响。
2. **checkpoint 恢复**：两臂均有 `exp/.../model/regis1_model_last.pth`（S0-H @ep3 边界、S0-H-on @ep1 边界）
   → 已用 `train.sh -r true` 真恢复（`cp regis1_model_last.pth model_last.pth`，读 `exp/<EXP>/config.py`）。
3. **共存内存策略**：为与 25-28GB 外部任务共存，把两臂**训练期** SphereCrop `point_max` 102400→**65536**
   （test crop 不动）。
   - 记录：该变更是文档化口径偏离（三 HOP 臂内部仍一致可比；S0-G 为不同预算参考，§9.2）。
   - 恢复后 epoch 计数从 [1/80] 重新开始（权重已载入、scheduler 重启 → 实际仍会完整跑 80 ep）。
4. **恢复后状态**：S0-H（GPU0）/ S0-H-on（GPU1）各以 `train_resume1.out` 续训；
   GPU0/1/2 = 35/36/45GB 稳定共存，23 个 train 进程，loss/orth/ce/me 正常，无再 OOM。

## 当前三 cell 健康
| cell | GPU | EAT（恢复后） | 备注 |
|---|---|---|---|
| S0-H | 0 | ~27.7h（ep1/80 重计数） | resume+65536 |
| S0-H-on | 1 | ~19h（ep1/80 重计数） | resume+65536 |
| S0-G | 2 | ~1h 内完成 regis1 | 0.37s/step 提速 |

## 自动链
- `supervise_chain.py s0g ... s0g_formal_regis1_..._aioff_20260819 2 5 120` 已在跑：
  S0-G regis1 出 Final 后自动在 GPU2 挂 regis2→5（每 regis ~1h）→ S0-G full5 当晚自动完成。
- 注：rd6 之前有个 v1 supervisor 因首 wait run_id 名字错位而空转，无害（下轮可清理）。

## 下一步起点
1. S0-G regis1 终端（预计 ~17:20）→ 链 regis2-5 由 supervisor 自动执行；收各 regis 指标。
2. S0-H / S0-H-on 长跑跨轮（~20-28h），epoch 末确认 ckpt 持续写。
3. 之后 S0-H 系 regis2-5 + 配对统计（§11.3）+ HM 因子拆解。
