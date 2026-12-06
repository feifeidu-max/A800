# 第 52-54 轮执行记录（2026-08-19）—— S0-H 二次 OOM 与 bs1 稳健化

## 事件
- 20:11 S0-H 再次 `CUDA out of memory`（外部 32.9GB 进程挤占 GPU0；峰值 ~75GB 无处可让）。
- S0-H-on（GPU1, ep16/80）与 S0-G regis2 不受影响，继续训练。

## 处理（稳健化）
1. **batch_size 2→1**（HOP 双臂）：patch 源配置 + 运行中 exp/config.py（train.sh -r true 读取）。
   - 理由：65536 point → 峰值仍 ~75GB；bs1 使批图显著减小，可与 ~30-60GB 外部队列共存。
   - 记录：训练口径偏离（1201 步/epoch 而非 600；80ep 总预算不变），跨臂（S0H/S0Hon）一致，与 S0-G 仍为不同预算参考。
2. **S0-H 恢复**：`cp regis1_model_last→model_last` + `-r true` 续训（GPU0 now 62GB 空闲，峰值大幅回落）。
   - 注意：恢复后 epoch 计数器从 [1/80] 重计（权重已载入，为完整 80ep 训练；前 ~ep11 的“进度计数”丢失但无质量损失）。
3. S0-H-on 仍在原进程继续（bs2）；其链 regis2-5 将用 bs1（源配置已改）。

## 当前运行（20:21 UTC）
- S0-H：resume 后 ep1/80（bs1, 1201 步/ep, ~32h EAT）；GPU0 内存大幅回落（19-40GB 区间，多出余量）。
- S0-H-on：ep16/80 step 575（bs2, ~14h EAT）；GPU1 ~55GB。
- S0-G regis2：训练中（~40min 后完成→链 regis3）。
- 3 supervisors 存活；results 表 s0g/regis1=0.3988。

## 下一步
1. 监控 S0-H（bs1）是否稳定跨多个 epoch（重点：不再因外部队列 OOM）。
2. S0-G regis2 完成 → 自动链 regis3；逐 regis 入库。
3. S0-H-on 若再 OOM，用同样 bs1 resume 路径（已备好）。
