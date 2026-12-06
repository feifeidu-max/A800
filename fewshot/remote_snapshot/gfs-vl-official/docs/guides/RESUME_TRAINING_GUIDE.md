# GFS-VL 续训避坑手册

本文记录本次 ScanNet200 `bs6 -> bs4` 续训踩过的坑，以及后续从 checkpoint 恢复训练时的推荐做法。重点结论：GFS-VL 的多 regis 训练不能简单套用普通 `scripts/train.sh -r true`，否则很容易“看起来在 resume，实际上没有正确恢复训练状态”。

## 1. 本次问题概览

原正式实验：

```bash
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
```

在 epoch 15 附近 OOM，中断前最后可靠 checkpoint 为：

```bash
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

该 checkpoint 记录的 epoch 是 `14`，所以正确续训应从 `[15/20]` 开始。

本次改用：

```bash
batch_size=4
CUDA_VISIBLE_DEVICES=1
```

新续训实验目录：

```bash
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14
```

## 2. 最大的坑：`-g 1` 不是物理 GPU1

`scripts/train.sh -g 1` 或 `tools/train.py --num-gpus 1` 只表示使用 1 张 GPU，不表示使用物理 1 号显卡。

如果要固定用物理 GPU1，必须写：

```bash
CUDA_VISIBLE_DEVICES=1
```

在 PyTorch 内部，这张物理 GPU1 会被重新映射成 `cuda:0`。这是正常现象，不代表跑到了物理 GPU0。

训练前建议确认：

```bash
nvidia-smi
```

训练中建议确认：

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
```

## 3. 不推荐直接用 `scripts/train.sh -r true`

这次发现 `scripts/train.sh -r true` 对当前场景不合适，原因有两个。

第一，它会强制把 config 改成当前新实验目录下的：

```bash
${EXP_DIR}/config.py
```

第二，它会强制把权重改成：

```bash
${EXP_DIR}/model/model_last.pth
```

但我们的源 checkpoint 在旧实验目录，而且名字是多 regis 保存逻辑下的：

```bash
regis1_model_last.pth
```

因此如果直接在新实验目录用 `-r true`，很容易找错 config 或找错 checkpoint。

相关脚本逻辑在 `scripts/train.sh`：

```bash
if ${RESUME}
then
  CONFIG_DIR=${EXP_DIR}/config.py
  WEIGHT=$MODEL_DIR/model_last.pth
fi
```

结论：跨实验目录、跨 batch size、从 `regis1_model_last.pth` 续训时，不要直接依赖 `scripts/train.sh -r true`。

## 4. 另一个隐蔽坑：`BackboneLoader` 会覆盖 checkpoint backbone

原始 GFS-VL regis 训练 config 里使用的是：

```python
dict(type="BackboneLoader", strict=False)
```

这适合从预训练 backbone 开始训练，但不适合完整 resume。

错误流程会变成：

1. `build_model()` 先加载我们传入的 checkpoint。
2. hook 阶段 `BackboneLoader` 又加载 backbone 预训练权重。
3. backbone 被覆盖，optimizer / scheduler / scaler / start_epoch 也没有按完整训练状态恢复。

这样日志可能看起来加载了权重，但训练并不是严格从中断点恢复。

完整 resume 应使用：

```python
dict(type="CheckpointLoader", strict=False)
```

它会恢复：

- model 权重
- optimizer
- scheduler
- AMP scaler
- 当前 epoch / start_epoch

## 5. 正确做法：单独建 resume config

本次新增的正确 resume config：

```bash
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py
```

内容应保持尽量小，只覆盖必要项：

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

关键点：

- 继承原始实验 config，避免参数漂移。
- 只改 `batch_size` 和显存安全项。
- 把 `BackboneLoader` 换成 `CheckpointLoader`。
- 保留 `CheckpointSaver_MultiRegis`，否则保存文件名可能不符合多 regis 逻辑。

## 6. 推荐续训命令模板

在项目根目录执行：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

推荐用 `tools/train.py` 直接启动：

```bash
setsid env CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. \
/mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python tools/train.py \
  --config-file configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py \
  --num-gpus 1 \
  --options \
  save_path=./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14 \
  resume=True \
  weight=./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth \
  > exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/direct_resume.out 2>&1 < /dev/null &
```

如果目录不存在，先建目录：

```bash
mkdir -p exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14
```

## 7. 如何判断 resume 是否真的成功

必须在 `train.log` 中看到类似信息：

```text
Loading weight at: ./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
=> Loaded weight '...' (epoch 14)
Missing keys: []
Resuming train at eval epoch: 14
>>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>
Train: [15/20][1/300]
```

其中最关键的是：

```text
Resuming train at eval epoch: 14
Train: [15/20]
```

如果从 `[1/20]` 开始，说明没有正确恢复 epoch。

如果没有 `Resuming train at eval epoch`，说明很可能只是加载了模型权重，没有恢复完整训练状态。

## 8. 续训后的监控命令

查看进程：

```bash
ps -p <PID> -o pid,stat,etime,cmd
```

实时看日志：

```bash
tail -f exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/train.log
```

查看最近日志：

```bash
tail -80 exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/train.log
```

查看 GPU：

```bash
nvidia-smi
```

查看 checkpoint 是否保存：

```bash
ls -lh exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/model
```

注意：刚开始续训时 `model/` 为空是正常的，要等当前 epoch 保存 checkpoint 后才会出现新权重。

## 9. OOM 后的处理顺序

如果再次 OOM，不要先怀疑方法崩了，按下面顺序排查。

1. 看是不是 GPU 上有其他进程：

```bash
nvidia-smi
```

2. 确认是不是跑在目标物理 GPU：

```bash
CUDA_VISIBLE_DEVICES=1
```

3. 如果 GPU1 仍然 OOM，优先降 batch size：

```python
batch_size = 3
```

或：

```python
batch_size = 2
```

4. 如果 batch size 已经很低仍 OOM，再考虑优化 RCPL 相似度计算：

```text
把 target_calibrate_rcpl 中一次性 cosine similarity 改成 chunk 计算。
```

这属于实现层面的显存峰值优化，不是优先牺牲方法强度。

## 10. 文件保存建议

需要纳入 git 的文件：

- `configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py`
- `RESUME_TRAINING_GUIDE.md`
- 其他阶段性报告或实验说明文档

不建议纳入 git 的文件：

- `exp/`
- `data/`
- `pretrain_weights/`
- checkpoint 权重
- 训练日志大文件

保存代码和文档：

```bash
git status --short
git add configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py RESUME_TRAINING_GUIDE.md
git commit -m "Add resume training guide for ScanNet200 RCPL"
```

如果要打标签：

```bash
git tag resume-bs4-scannet200-20260507
```

## 11. 下次续训最短 checklist

每次续训前按这个顺序过一遍：

1. 找到源 checkpoint，确认是 `regis1_model_last.pth` 还是 `model_last.pth`。
2. 确认 checkpoint 的 epoch。
3. 新建 resume config，把 `BackboneLoader` 换成 `CheckpointLoader`。
4. 设置新的 `batch_size`。
5. 用 `CUDA_VISIBLE_DEVICES=<物理卡号>` 固定显卡。
6. 直接调用 `tools/train.py`，不要跨目录套用 `scripts/train.sh -r true`。
7. 启动后立刻检查日志是否出现 `Resuming train at eval epoch`。
8. 确认下一行训练 epoch 是否从中断后继续，例如 checkpoint epoch 14 后应进入 `[15/20]`。
