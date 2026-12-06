# 第 63-64 轮执行记录（2026-08-19，Goal round 63-64/256）—— S0-G full5 自动链稳步推进

## S0-G（原 GFS-VL 学生, AI-off, 20ep）逐 registration 结果
| regis | mIoU | BASE | NOVEL | HM |
|---|---:|---:|---:|---:|
| 1 | 0.3647 | 0.6623 | 0.2853 | **0.3988** |
| 2 | 0.3700 | 0.6821 | 0.2868 | **0.4038** |
| 3 | 训练中（自动链） | - | - | - |
| 4/5 | 待链 | - | - | - |

- 两 regis 高度一致（mean HM 0.4013 ± 0.0035）→ S0-G full5 有望给出稳定 baseline（AI-off × GFS-VL 学生）。
- 已验证自动链 end-to-end：regis1→2→3 全程无人值守（supervisor pid 2763806, GPU2）。

## 其他
- S0-H(bs1 resume)：ep2/80（~29h EAT）；S0-H-on：ep20/80（~11.8h EAT）— 均稳定。
- results 表已更新（`/chencen005/users/duqifei/results_regis.json` 本地镜像 `static_alignment/results_regis.json`）。

## 下一步
1. S0-G regis3-5 自动完成入库（预计今晚全部完成）。
2. S0-H-on（AI-on）预计先于 S0-H 完成（~12h）；届时可做 AI 因子第一个配对（S0H-on vs S0H 仍需 S0H 完成）。S0-G 完成 vs S0-H-on 提供跨学生初步对比（注意不同预算口径）。
