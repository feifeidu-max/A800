# 第三十二轮执行记录（2026-08-19，Goal round 32/256）—— 首个正式终端指标落库

## 里程碑：S0-G regis1 正式结果（20ep, AI-off, 原 GFS-VL 学生）
```
Eval result: Final mIoU: 0.3647, BASE: 0.6623, NOVEL: 0.2853, HM: 0.3988
```
- 对比 S0-G smoke（1ep）：mIoU 0.2439 / HM 0.2188 → 正式 20ep 明显收敛（HM 0.40）。
- ✅ 首个正式 cell 终端数据点，已写入 `/chencen005/users/duqifei/results_regis.json`（s0g/regis1=0.3988）。

## 自动链验证：S0-G full5 端到端跑通
- supervisor 检测到 regis1 Final → **自动 launch regis2（pid 3138705, gpu 2）**，已开始训练（1/20, ~2.6h EAT）。
- 将依次自动跑 regis3-5（每晚自动完成 S0-G full5），供 §11.3 配对统计。

## 修复
- `collect_results.py` parse_final 兼容 GFS-VL `hm_mIoU` 与 HOP3D `HM_IoU` 两种格式（此前 GFS-VL 格式未匹配）。

## 当前数据
| arm | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|
| s0h | - | - | - | - | - |
| s0hon | - | - | - | - | - |
| s0g | **0.3988** | (训练中) | - | - | - |

## 下一步（自动）
1. S0-G regis2-5 自动链；每完成一个 regis 入库。
2. S0-H/S0-H-on 长跑（~26-28h）后各自链 regis2-5；`paired_analysis.py` 出 AI/学生因子配对统计。
