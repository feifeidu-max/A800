# 自动监督训练脚本使用指南

后续长训练建议从上层监督脚本启动：

```bash
scripts/auto_resume_train.py
```

它负责启动 `tools/train.py`、监控训练输出、发现 CUDA OOM 后自动换更小 batch size，并从最新 checkpoint 继续训练。

## 1. 脚本位置

```bash
/mnt/sda1/feifei/FewShot/gfs-vl-official/scripts/auto_resume_train.py
```

## 2. 推荐启动方式

从项目根目录执行：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

新实验从 bs6 开始，OOM 后自动降到 bs4、bs3、bs2、bs1：

```bash
setsid /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python scripts/auto_resume_train.py \
  --dataset scannet200 \
  --config semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  --exp-name p4_hybrid_k5_regis1_auto \
  --gpu 1 \
  --num-gpus 1 \
  --python /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python \
  --bs-list 6,4,3,2,1 \
  --option empty_cache=True \
  > exp/scannet200/p4_hybrid_k5_regis1_auto_launcher.out 2>&1 < /dev/null &
```

从已有 checkpoint 续训，并让脚本接管后续 OOM 降 batch size：

```bash
setsid /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python scripts/auto_resume_train.py \
  --dataset scannet200 \
  --config semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  --exp-name p4_hybrid_k5_regis1_auto_resume \
  --gpu 1 \
  --num-gpus 1 \
  --python /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python \
  --bs-list 4,3,2,1 \
  --resume-from ./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth \
  --option empty_cache=True \
  > exp/scannet200/p4_hybrid_k5_regis1_auto_resume_launcher.out 2>&1 < /dev/null &
```

## 3. 输出目录结构

监督脚本会创建一个总控目录：

```bash
exp/scannet200/<exp-name>
```

里面保存：

```bash
supervisor.log
supervisor_state.json
```

每一次尝试会单独建目录：

```bash
exp/scannet200/<exp-name>_attempt01_bs6
exp/scannet200/<exp-name>_attempt02_bs4
exp/scannet200/<exp-name>_attempt03_bs3
```

每个 attempt 目录里会有：

```bash
train.log
supervisor_train.out
model/regis1_model_last.pth
```

## 4. 它如何处理 OOM

脚本会检查训练输出和 `train.log`，发现以下关键词就判定为 OOM：

```text
CUDA out of memory
torch.cuda.OutOfMemoryError
OutOfMemoryError
CUBLAS_STATUS_ALLOC_FAILED
CUDA error: out of memory
```

OOM 后处理流程：

1. 停掉当前训练进程组。
2. 查找当前 attempt 的 `model/regis1_model_last.pth`。
3. 自动生成 resume config。
4. 把 `BackboneLoader` 替换为 `CheckpointLoader`。
5. 使用下一个更小 batch size 继续训练。

如果当前 attempt 还没来得及保存 checkpoint，脚本会沿用上一次可用 checkpoint。

## 5. 自动生成的 resume config

脚本会在：

```bash
configs/scannet200/
```

生成类似文件：

```bash
auto_resume_<exp-name>_<base-config>_bs4.py
```

核心内容是：

```python
_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1.py"]

batch_size = 4
empty_cache = True
empty_cache_per_epoch = True

hooks = [
    dict(type="CheckpointLoader", strict=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver_MultiRegis", save_freq=None),
    dict(type="GFS_MultiregTrain_PreciseEvaluator", test_last=True),
]
```

这个设计是为了避免之前续训踩过的坑：不能让 `BackboneLoader` 在 resume 时覆盖完整 checkpoint。

## 6. 监控命令

查看监督器状态：

```bash
cat exp/scannet200/<exp-name>/supervisor_state.json
```

查看监督器日志：

```bash
tail -f exp/scannet200/<exp-name>/supervisor.log
```

查看当前 attempt 训练日志：

```bash
tail -f exp/scannet200/<exp-name>_attempt01_bs6/train.log
```

查看 GPU：

```bash
nvidia-smi
```

## 7. 重要注意事项

- `--gpu 1` 会设置 `CUDA_VISIBLE_DEVICES=1`，这里的 `1` 是物理 GPU1。
- `--num-gpus 1` 只表示训练进程使用 1 张卡。
- 后续正式长训练优先从该脚本启动，不再手动套 `scripts/train.sh -r true`。
- 如果非 OOM 错误导致训练失败，脚本会停止，不会盲目降 batch size。
- `exp/` 仍然不建议纳入 git；脚本和文档可以纳入 git。
