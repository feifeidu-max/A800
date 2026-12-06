# 第八轮执行记录（2026-08-19，Goal round 8/256）

## 本轮完成项
1. **持久化结果登记表 + 配对统计 harness（§11.3/§12）就绪**：
   - `collect_results.py`：扫描 s0h/s0hon/s0g × regis1-5 的日志（含 resume 日志），把 "Eval result: Final"
     的 mIoU/Base/Novel/HM 写入 `/chencen005/users/duqifei/results_regis.json`（当前全为占位 '-'）。
   - `paired_analysis.py`：读该表 → 每 arm 每 regis HM + mean±std；配对 Δ：
     - AI 因子（HOP3D）: S0-H(off) − S0-H-on(on)；
     - 学生因子（AI-off）: S0-H(HOP3D) − S0-G(GFS-VL)（注明不同训练预算口径 §9.2）。
   - 两脚本已部署并跑通（当前无完成的 regis）。

## 训练状态（16:44 UTC）
- S0-G：ep7/20 step 479，~1.7h 后 regis1 完成 → s0g supervisor（pid 2763806）自动链 regis2-5（GPU2）。
- S0-H：resume ep1/80 step 487（~28.5h EAT）
- S0-H-on：resume ep2/80 step 142（~19.4h EAT）
- 3 个 chain supervisor 均存活。

## 下一步起点（自动）
1. S0-G regis1（~18:25）→ supervisor 自动挂 regis2；每完成一个 regis，`collect_results.py` 即记录一行。
2. S0-H/S0-H-on 长跑后各自链 regis2-5；`paired_analysis.py` 自动出配对统计。
3. 集齐后按 §12 判定：repair+?（S1 需 train cache，暂缺）→ 当前最小可判定：AI 因子（S0H vs S0Hon）与学生因子（S0H vs S0G）。
