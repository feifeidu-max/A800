# 第五轮执行记录（2026-08-19，Goal round 5/256）

## 本轮完成项
1. **三正式 cell 持续健康确认**（OOM=0 / Traceback=0）：
   - S0-H: ep3/80 step ~38（GPU0, ~35h EAT）
   - S0-H-on: ep1/80 step ~589（GPU1, ~32h EAT）
   - S0-G: ep3/20 step ~80（GPU2, ~3.5h EAT；预计 19:45 UTC 前后完成 regis1）
2. **Checkpoint 耐久性确认**：S0-H 与 S0-G 已在逐 epoch 写 `regis1_model_last.pth`（S0-H 725MB / S0-G 555MB）；
   S0-H-on 在 ep1 末（epoch boundary）写首 ckpt —— 即长跑可续、可恢复。
3. **per-cell 归档（plan §9.3）**：`/chencen005/users/duqifei/experiment_provenance_cells.json` + 本地镜像
   `static_alignment/experiment_provenance_cells.json`（arm/variant/ai/budget/run_id/gpu/config/repo/launched/phase1/running/has_final/最后日志行）。
4. **终端收集助手**：`static_alignment/collect_terminal.py`（输入 run_id → 提取 "Eval result: Final"），
   后续轮次收 S0-G / S0-H / S0-H-on 终端指标即调即用。

## 下一步起点（自动）
1. S0-G regis1 完成（~19:45）→ `collect_terminal.py s0g_...` 收终端指标 → `run_formal_cell_generic.sh s0g 2 2` 链 regis2。
2. 持续监控 S0-H / S0-H-on（80ep，~1.5 天）；epoch 末收 ckpt 确认。
3. S0-H 系 regis1 完成后再链 regis2-5，最后配对统计（§11.3）+ HM 因子拆解（§12）。
