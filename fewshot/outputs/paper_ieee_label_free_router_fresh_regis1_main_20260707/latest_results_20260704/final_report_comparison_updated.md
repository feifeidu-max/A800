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

## Main comparison

| scope | A | A HM | A GPU-h | B | B HM | B GPU-h | delta | saving | role |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| ScanNet200 5-shot full5 | HOP3D official default w_orth=0.1 bs8 fallback | 0.4456 | 201.363333 | Route32 local GFS-VL baseline bs12 | 0.4242 |  | 0.021380 |  | formal_full5_precision |
| ScanNet200 5-shot full5 | HOP3D official default w_orth=0.1 bs8 fallback | 0.4456 | 201.363333 | GFS-VL paper reference | 0.4312 |  | 0.014380 |  | external_reference |
| ScanNet200 5-shot regis1 | LiBRA frozen deployment/reference fallback | 0.4280 | 6.697500 | HOP3D official default w_orth=0.1 bs8 fallback | 0.4420 | 31.827778 | -0.014000 | 0.789571 | same_split_deployable_cost_comparison |
| ScanNet200 5-shot regis1 | LiBRA frozen deployment/reference fallback | 0.4280 | 6.697500 | HOP3D conventional five-config sweep estimate | 0.4420 | 158.219445 | -0.014000 | 0.957670 | same_split_candidate_selection_efficiency |
| ScanNet200 5-shot regis1 | LiBRA c05 selected diagnostic | 0.4313 |  | HOP3D official default w_orth=0.1 bs8 fallback | 0.4420 | 31.827778 | -0.010700 |  | diagnostic_only |
| ScanNet200 5-shot regis1 | LiBRA frozen deployment/reference fallback | 0.4280 | 6.697500 | GW-PTv3 exhaustive H-search | 0.4258 | 18.404444 | 0.0022 | 0.6361 | gw_supplementary_regis1_only |

## Interpretation

正式 HOP3D full5 精度很强：ScanNet200 5-shot HM=0.4456，比本地 Route32 GFS-VL baseline 高 2.14pp。但 HOP3D 在候选配置选择上成本很高：regis1 单个官方配置 Phase-2 已经是 31.83 GPU-hours，五配置搜索估算为 158.22 GPU-hours。

LiBRA 在同一 ScanNet200 5-shot regis1 的可部署 frozen setting 下，HM=0.4280，比正式 HOP3D regis1 HM=0.4420 低 1.40pp；但候选选择成本为 6.70 GPU-hours，相对 HOP3D 单配置节省 78.96%，相对传统五配置搜索节省 95.77%。因此当前最稳妥的表述是：LiBRA 的优势是预算路由效率，精度接近但不超过正式 HOP3D official default。

LiBRA short-route selected c05 的 HM=0.4313 只能作为 diagnostic evidence；它不是 frozen deployment 主结果，因为最终 gate 回退到 reference fallback。

GW-PTv3 的同目录补充结果显示 ScanNet200 5-shot regis1 上 LiBRA HM=0.4280，GW H-search best HM=0.4258，节省 GPU-hour=0.6361。

## What should not be claimed

- 不要再使用 smoke Phase-1 的 HOP3D 数值作为正式精度。
- 不要把 `w_orth=0` regis1 探针写成 HOP3D exhaustive best。
- 不要把估算五配置成本写成实测 exhaustive search。
- 不要把 LiBRA c05 diagnostic 当成正式 frozen deployment。
- 不要使用旧 `baseline_original full5` 作为 GFS-VL baseline。
