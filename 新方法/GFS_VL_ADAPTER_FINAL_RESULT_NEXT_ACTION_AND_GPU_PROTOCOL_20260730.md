# GFS-VL Novel-Class Adapter: Final Result and Next Action

日期：2026-07-30

## 结论先行

当前完整 Adapter final 已经完成，使用物理 GPU 4、5、6、7，训练和测试返回码均为 0。它确实提高了 Novel 与 HM，但没有保持 Base：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| selective AI protection final | 67.23 | 31.83 | 39.28 | 43.21 |
| selective Adapter - baseline | -0.26 | +0.57 | +0.39 | +0.48 |

因此，当前方法应被定义为“有效但存在 Base/Novel trade-off 的研究原型”，不能表述为 generalized few-shot segmentation 的无损改进。prototype 对齐和低秩残差实现本身已经通过验证；主要瓶颈在伪标签进入 PTv3 学生后的分布传播，而不是 Adapter 参数量不足。

## 现象的本质解释

1. frozen teacher 阶段已经出现稳定但很小的净收益，说明 PTv3 几何特征确实提供了可利用的 reliability 信号；prototype 对齐的同类 diagonal cosine 为 `0.971292`，但这不能直接证明全场景分类决策已被改善。
2. candidate-transfer 的主要作用是利用 VLM top-2 和 VLM prototype 决定 Novel candidate，再用 PTv3 几何可靠性控制 bounded zero-sum residual。它不是普通分类头，也没有替换原始 VLM logits。
3. 学生阶段的共同风险是 unknown 区域的 AI 传播。完整 provenance audit 中，约 `69.47M` 点来源为 `-1`，baseline 本身就会把约 `52.66M` 个 unknown-source 点变成 Novel target。Adapter 改变了这条传播链的类别路由，少量 teacher 净收益会被 PTv3 的交叉熵训练放大成 Base 下降。
4. selective AI protection 能将部分高置信 Base 几何 anchor 下的错误 Novel target 拦截，同时保留大部分 unknown Novel coverage，但最终 Base 仍为 `67.23`。这说明 Base 损失不是单一的 Base-anchor 重叠问题，而是 pseudo-label class identity、AI propagation、场景级类别先验和学生优化共同造成的分布偏移。
5. 下一步不应继续增大 rank、residual 或 flip budget。当前证据支持先做严格的 target-provenance/counterfactual 实验，定位哪一类 target 改变导致 Base 损失，再决定是否修改 AI 或学生损失。

## 已完成实验和产物

- final checkpoint：
  `/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_selective_ai_changed_only_final_k5_regis1_gpu4567_20260729_run1/model/regis1_model_last.pth`
- final log：
  `/duqifei/duqifei/fewshot/logs/adapter_selective_ai_protection_final_20260729/`
- final summary：
  `/duqifei/duqifei/fewshot/logs/adapter_selective_ai_protection_final_20260729/summary_codex_selective_ai_changed_only_final_k5_regis1_gpu4567_20260729_run1.txt`
- local summary：
  `D:/AI/A800/gfs_vl_adapter_work/codex_selective_ai_changed_only_final_k5_regis1_gpu4567_20260729_run1.summary.txt`
- Adapter 参数量：`5,704`；rank：`8`。

## 下一步行动

### P0：固定当前结果，不重复 baseline

保留 baseline、candidate-transfer final 和 selective final 三组结果。任何新实验都必须使用新 tag，并独立保存 start/done/summary/checkpoint，不能覆盖已有结果。

### P1：做一次最小 counterfactual student audit

只改变学生 supervision，不改变 VLM、Adapter、PS、AI 的其它逻辑。对同一批 Novel-Base Mix、同一 seed、同一 optimizer trace 记录：

- baseline target；
- candidate-transfer target；
- selective protection target；
- 仅禁止 unknown-source Novel target 改变的 control target。

按 GT 来源、GT 类别、预测类别和 scene 分组统计 `Base -> Novel`、`Novel -> Base`、`unknown -> Novel`、Novel class rerouting，并计算每种 target 变化对最终 Base/Novel 的贡献。若不能建立这种 provenance 对照，不应再声称 Base 下降来自某一个阈值。

### P2：只保留一个后续方法方向

优先测试“保留 candidate identity、限制 AI 的类别传播”而不是扩大 Adapter：

- 不把 `-1` 当作 Base 负样本；
- 不给 unknown 点强行赋 Base；
- 只对高置信、局部几何一致且 Adapter 实际改变的点进行 abstention；
- 记录 coverage，防止以大规模丢弃 Novel target 换取表面 Base 恢复；
- frozen-teacher 阶段先过 `benefit/harm >= 1.20`、pre-PS/post-PS/post-AI Novel 增益门槛，再运行 20 epoch student。

如果该方向仍无法达到 `mIoU-N >= baseline + 0.30 pp`、`HM >= baseline + 0.20 pp` 且 `mIoU-B >= baseline - 0.10 pp`，应停止把当前 Adapter 作为无损 GFS-VL 改进继续扩展，转而报告其 Novel/HM 与 Base 的明确 trade-off。

## GPU 与等待协议

当前旧 final 结束后，GPU 4、6、7 空闲；GPU5 的约 5.5GB 显存来自另一个 PID（`1980183`），没有终止它。这个空载状态是任务结束后的正常释放，不代表 final 未启动。

新的四卡 launcher 已固定：

```text
CUDA_VISIBLE_DEVICES=4,5,6,7
--num-gpus 4
```

`wait_remote_experiment.py` 的保护规则：

- 默认监控物理 GPU `4,5,6,7`；
- 默认严格模式要求唯一 `--tag`，并拒绝 `--gpu-ids 4` 这类单卡配置；
- 默认轮询间隔为 `60` 秒，传入超过 60 的值也会被强制压到 60；
- launcher 在训练前写入 `start_<tag>.status`，包含 tag、launcher PID、四卡映射和时间戳；
- 等待器按 tag 的 PID 树归属显存，不把其他用户的 GPU 负载当成本实验负载；
- 只有 start marker 之后新写入的 rank marker 才能作为本次四卡活动证据；
- 启动后进程仍存在但 GPU 暂时空闲时继续等待，不立即返回；
- 完成时缺少任意一张物理 GPU 的活动证据，严格模式返回非零；
- 不执行 GPU0--3，不终止其他用户进程。

正式运行顺序必须是：启动唯一新 tag 的远端 launcher 后，立即在 Codex 前台执行下面唯一的阻塞器；阻塞器退出前不执行其它检查命令、补启动命令或短周期轮询。

```powershell
python D:\AI\A800\wait_remote_experiment.py `
  --host a800 `
  --tag <unique_tag> `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/<log_group> `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --require-seen-gpu-active `
  --require-seen-all-gpu-active `
  --strict-completion
```

如果启动后 300 秒内既没有匹配 PID、start/done/summary 证据，也没有四卡活动，等待器返回失败；这时先分析 launcher/log，不得把等待器重新启动当作恢复。当前等待器的 `interval 3600` 回归测试已验证会输出安全 cap 并使用 60 秒；对已完成旧 tag 的事后接管会返回 `6`，避免把历史 marker 当作本次 GPU 活动。

## 修改文件

- `D:/AI/A800/wait_remote_experiment.py`
- `D:/AI/A800/d2_patch/run_adapter_candidate_transfer_final_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_selective_ai_protection_final_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_candidate_transfer_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_candidate_transfer_base_safe_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_candidate_transfer_base_safe_final_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_selective_ai_protection_audit_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_selective_ai_protection_validation_20260729.sh`
- `D:/AI/A800/d2_patch/run_adapter_student_provenance_audit_20260729.sh`

验证：`wait_remote_experiment.py` 已通过 `py_compile`；已对完成 tag 做只读远端验证，严格事后接管返回码为 `6`，未启动新训练。
