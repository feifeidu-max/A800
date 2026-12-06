# HOP3D / LiBRA / GW comparison update

生成时间：2026-07-04

## 阻塞等待诊断

训练已经结束但旧阻塞没有及时返回，主要不是远程训练仍在运行，而是等待策略和日志协议不完全匹配：

1. 旧等待命令使用了很长的 `--interval 3600`，任务结束后最多还会睡接近一小时。
2. HOP3D launcher 写的是 `{tag}.exit` 和 `{tag}.end`，而早期等待逻辑主要按 GFS-VL 的 `done_{tag}.status`、summary 和 test final 判断。
3. 如果没有显式传入 `--repo /duqifei/duqifei/fewshot/HOP3D`，等待脚本会默认去 `gfs-vl-rcpl-incremental-exp` 找 `train.log`，可能误以为没有训练进度。
4. 全目录 OOM 扫描会扫到旧 bs16 OOM 日志，因此正式 HOP3D 等待应加 `--no-oom-scan-all-log-dir`，只看当前 tag。

已用正确参数复测：`--repo /duqifei/duqifei/fewshot/HOP3D --log-dir /duqifei/duqifei/fewshot/results/hop3d_formal_repair_20260701/logs_formal --gpu-ids 4,5,6,7 --no-oom-scan-all-log-dir` 可以立即识别 `state=completed` 并退出。

后续推荐等待命令保持 10 分钟级长等待，而不是 1 小时级睡眠：

```bash
python scripts/wait_remote_experiment.py --host 800 --tag <tag> \
  --root /duqifei/duqifei/fewshot \
  --repo /duqifei/duqifei/fewshot/HOP3D \
  --log-dir /duqifei/duqifei/fewshot/results/hop3d_formal_repair_20260701/logs_formal \
  --gpu-ids 4,5,6,7 --interval 600 \
  --require-seen-gpu-active --require-all-gpus-active \
  --require-train-log-progress --no-oom-scan-all-log-dir
```
