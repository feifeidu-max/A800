# 第四轮执行记录（2026-08-19，Goal round 4/256）

## 本轮完成项
1. **static-v3 mapping manifest 冻结（plan §6.1/P0 provenance）**：
   `static_alignment/static_v3_manifest_v1.json`（含两张映射表 SHA256、锚点、解码规则、fc 计数）。
2. **通用 regis 链启动器就绪**：`run_formal_cell_generic.sh <arm> <regis> <gpu>`
   （arm ∈ s0h|s0hon|s0g；在服务器自动写每 cell 配置、改 regis_train_list、按 arm 选 HOP3D/GFS-VL 启动范式）。
   → regis2-5 具备 drop-in 排期能力，GPU 一空即挂。
3. **三正式 cell 健康确认（S0-H / S0-H-on / S0-G）**：health_check（OOM=0，Traceback=0），进度：
   - S0-H: ep2/80 step 586/600（GPU0, ~39h EAT）
   - S0-H-on: ep1/80（GPU1）
   - S0-G: ep2/20（GPU2, ~3.1h EAT，预计 ~19:15 完成 regis1）

## 计划状态（对照 §14 checklist）
- [x] 冻结 static v3 mapping manifest（本轮）
- [x] train-side cache 确认缺失 → val-only diagnostic 路径（§8.2）
- [x] point_uid/类别范围/校验审计（v8 gt_align=1.0，P0→P1 完成）
- [x] S0/S1/S2/S3 + matched-random target（val-desc）生成与审计（S1=90.2%@3.1%）
- [x] 复用同一 HOP3D Phase-1 checkpoint（S0-H/S0-H-on 均用 formal Phase-1；S0-G 用 GFS-VL 原 backbone=不同预算参考）
- [x] 1-epoch smoke（S0-H/S0-H-on/S0-G）
- [ ] 最小 cell 正式 full5（S0-H/S0-H-on 跨轮 80ep 进行中；S0-G 20ep regis1 快完成；regis2-5 待排）
- [ ] AI-on/off 与 GFS-VL/HOP3D 因子拆解（待正式结果）
- [ ] regis1-5 配对统计 + bootstrap（待全 regis 完成）
- [ ] 按停止/成功标准写结论

## 下一轮起点（自动）
1. 收 **S0-G regis1** 终端 Eval（预计完成）；立即用通用启动器挂 **S0-G regis2**（GPU2）。
2. 校验 S0-H / S0-H-on 长跑跨轮健康；GPU0/1 长时间被占（80ep）。
3. S0-H/S0-H-on regis1 完成后逐个链 regis2-5 并收指标，最后做配对统计与 HM 因子拆解。
