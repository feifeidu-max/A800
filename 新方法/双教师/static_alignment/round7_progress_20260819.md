# 第七轮执行记录（2026-08-19，Goal round 7/256）

## 本轮完成项
1. **S0-H / S0-H-on 链 supervisor 修复并重启（重要 bug）**：
   - 原 supervisor 只看 `.train.out`，而恢复后的两臂把日志写在 `train_resume1.out` → 会永久等不到 Final。
   - `supervise_chain.py` 的 `is_done`/`wait_done` 改为同时检查 `.train.out` 与 `.train_resume*.out`；
   - 清理旧 supervisor（按 PID 精确杀），已重启全部 3 个链 supervisor：
     - `s0g`(GPU2, pid 2763806) / `s0h`(GPU0, pid 2827385) / `s0hon`(GPU1, pid 2827386) — 各自 regis1 出 Final 后自动链 regis2-5。
2. **点预算对齐（配对一致性）**：把 HOP 两臂共享祖先 `codex_smoke_phase2_entropy_256_k5_regis1_bs2.py` 的
   **训练期** `SphereCrop point_max` 102400→**65536**（test crop 保持 102400）→ regis1-5 全链训练口径一致
   （与已恢复的 regis1 相同；文档化为与 S0-G"不同预算参考"的差异，§9.2）。
3. **训练健康**（GPU 0/1/2 = 62.8/74.6/41.4GB，无 OOM）：
   - S0-H（resume, ep1/80 step 419, ~28.8h EAT）
   - S0-H-on（resume, ~30h EAT）
   - S0-G（ep7/20 step 300, ~1.7h 后 regis1 完成 → 链 regis2）

## 下一步起点（自动）
1. S0-G regis1（~18:25）→ s0g supervisor 自动挂 regis2-5（GPU2）。
2. S0-H/S0-H-on 长跑（~1-2 天）→ 出 Final 后各自 chained regis2-5（GPU0/1）。
3. 全部 regis 收集后：配对统计（§11.3）、HM 因子拆解、成功/失败标准判定（§12）。
