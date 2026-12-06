# 第 95-96 轮执行记录（2026-08-19，Goal round 95-96/256）—— S0-G full5 3/5 完成

## S0-G（GFS-VL 学生, AI-off, 20ep）逐 regis HM
| regis | HM |
|---|---:|
| 1 | 0.3988 |
| 2 | 0.4038 |
| 3 | **0.4203** |
| 4 | 训练中（自动链，pid 3981689，~2h） |
| 5 | 待链 |

- 三 regis mean ≈0.4076，单调上升，稳定性好 → S0-G full5 baseline（AI-off × GFS-VL 学生）今晚完成。
- 自动链全程无人值守已验证（regis1→2→3→4）。

## 其他
- S0-H(bs1)：ep10/80（~16h EAT）；S0-H-on：ep32/80（~8.8h）—— 均稳定。
- results 表镜像：`static_alignment/results_regis.json`。

## 下一步
1. S0-G regis4-5 自动完成入库（~4h 内 full5 齐）。
2. S0-H-on 预计再 ~9h 完成；S0-H 再 ~16h → 届时 AI 因子（S0H vs S0Hon）首对配对可算。
