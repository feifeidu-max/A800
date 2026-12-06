# 下一步行动指南：ScanNet200 轻量验证、OOM 修复与 ScanNet++ 准备

日期：2026-05-07

本文档基于：

```text
/mnt/sda1/feifei/FewShot/gfs-vl-official/SCANNET200_STAGE_REPORT.md
/mnt/sda1/feifei/FewShot/fewshot/gfs_vl_innovotion_v2.md
```

目标是把当前阶段的实验现状转成下一步可以直接执行的行动手册，重点回答：

1. 当前哪些数据不理想。
2. 这些问题可能由什么原因导致。
3. OOM 应该如何解决。
4. GPU1 是否可以作为后续固定实验卡。
5. 如果 46GB A40 仍然 OOM，是否说明当前参数或实现过重。
6. ScanNet200 如何先做轻量化验证。
7. ScanNet++ 当前是否可以 smoke test。

## 1. 当前结论先行

当前 RCPL 方向有正信号，但还不能宣称已经超过原文 GFS-VL。

核心原因是：

1. `smoke_rcpl_k5_regis1_loaderfix` 的结果不错，但它是 1 epoch、batch size 1 的链路验证，不是公平正式实验。
2. `p4_hybrid_k5_regis1` formal run 没有跑满 20 epoch，在第 2 个 epoch 因 OOM 中断。
3. formal epoch-1 checkpoint 的结果低于原文 GFS-VL 5-shot baseline，尤其是 base mIoU 下降明显。

因此下一阶段的优先级不是立刻冲最终分数，而是：

```text
固定 GPU1 -> 修复或规避 OOM -> 跑满轻量实验 -> 补本地公平 baseline -> 再扩大到 ScanNet++
```

## 2. 当前不理想数据

### 2.1 原文 GFS-VL ScanNet200 5-shot baseline

原文 Table 2 中，GFS-VL 在 ScanNet200 5-shot 下的结果为：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| GFS-VL 原文 5-shot | 67.57 | 31.67 | 39.23 | 43.12 |

### 2.2 当前 formal RCPL epoch-1

实验：

```text
exp/scannet200/p4_hybrid_k5_regis1
```

结果：

| 方法 | epoch | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|---:|
| formal RCPL 5-shot regis1 | 1 | 61.73 | 30.57 | 37.13 | 40.89 |

相对原文 GFS-VL：

| 指标 | 差值 |
|---|---:|
| mIoU-B | -5.84 |
| mIoU-N | -1.10 |
| mIoU-A | -2.10 |
| HM | -2.23 |

这个结果不理想的点主要是：

1. base mIoU 掉得明显，从 67.57 降到 61.73。
2. novel mIoU 接近原文，但没有超过原文。
3. HM 低于原文，说明 base/novel 平衡不够好。
4. 该结果只来自 epoch 1，不能代表完整训练后的趋势。

### 2.3 当前 smoke RCPL

实验：

```text
exp/scannet200/smoke_rcpl_k5_regis1_loaderfix
```

结果：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| smoke RCPL 5-shot regis1 | 64.85 | 34.33 | 40.75 | 44.89 |

相对原文 GFS-VL：

| 指标 | 差值 |
|---|---:|
| mIoU-B | -2.72 |
| mIoU-N | +2.66 |
| mIoU-A | +1.52 |
| HM | +1.77 |

这个结果是积极信号，但不能作为最终结论，原因是：

1. 训练设置不是原文正式设置。
2. 只跑了 1 epoch。
3. batch size 与正式配置不同。
4. 只验证了 regis1，没有做 5 个 support set 平均。

可以在组会或阶段汇报中这样表达：

```text
smoke setting 下，RCPL 在 novel mIoU 和 HM 上出现超过原文 GFS-VL 的信号；
但正式配置尚未跑满，当前不能将该结果作为最终有效性结论。
```

## 3. 可能原因分析

### 3.1 base mIoU 下降的可能原因

formal epoch-1 中 base mIoU 下降最明显，可能原因包括：

1. `partial-label loss` 对 base/novel 决策边界产生干扰。
2. candidate set 过宽，导致监督信号不够确定。
3. `rcpl_beta_pl=0.5` 对当前早期训练可能偏大。
4. `rcpl_k_max=3` 可能允许过多模糊候选参与训练。
5. 当前 `rcpl_beta_anchor=0.0`，没有约束 base head 避免漂移。
6. formal run 只跑到 epoch 1，模型可能尚未稳定。

### 3.2 novel mIoU 有正信号但不稳定的原因

smoke 中 novel mIoU 为 34.33，高于原文 31.67；formal epoch-1 中 novel mIoU 为 30.57，接近但低于原文。

可能原因包括：

1. RCPL 对 novel 类确实有效，但训练设置和随机性导致早期波动。
2. formal run 在 batch size 2 下触发 OOM，中断前没有进入完整收敛过程。
3. 当前候选标签构造可能对部分 novel 类有效，对细粒度类别仍然不稳。
4. hard target 与 partial target 的比例可能需要重新平衡。

### 3.3 OOM 的直接原因

OOM 出现在：

```text
pointcept/engines/train.py
target_calibrate_rcpl()
F.cosine_similarity(...)
```

当前逻辑会一次性计算：

```python
similarities = F.cosine_similarity(
    feat_target[:, None, :],
    updated_prototypes[None, :, :],
    dim=-1,
)
```

这会隐式构造较大的中间张量，规模与下面几个量相关：

```text
target points 数量 x novel class 数量 x feature dimension
```

在大 scene 或 batch size 较大时，显存峰值会突然上升。

## 4. GPU0 / GPU1 判断

### 4.1 当前 GPU 状态

当前机器有两张 A40。最近一次检查显示：

| GPU | 型号 | 已用显存 | 空闲显存 | 利用率 |
|---|---|---:|---:|---:|
| 0 | NVIDIA A40 | 约 37.4GB | 约 8.0GB | 高负载 |
| 1 | NVIDIA A40 | 约 1.0GB | 约 44.4GB | 空置 |

因此，后续实验应该优先固定在 GPU1。

### 4.2 之前 OOM 是否因为在 GPU0 上跑

大概率是重要原因之一。

formal run OOM 日志显示，当时 GPU0 上已有多个进程，训练进程只剩约 2GB free 时又尝试申请 2.59GB，最终 OOM。

因此，不能直接得出“46GB A40 都不够”的结论。更准确的判断是：

```text
第一次 formal OOM 主要是 GPU0 被其他任务占用叠加 RCPL 相似度计算峰值显存过高导致的。
```

### 4.3 `-g 1` 不等于使用 1 号卡

这个点非常关键。

在当前脚本中：

```text
-g 1
```

表示使用 1 张 GPU，不表示使用物理 GPU1。

如果要固定使用物理 1 号卡，必须在命令前加：

```bash
CUDA_VISIBLE_DEVICES=1
```

此时程序内部看到的 GPU 会变成 `cuda:0`，但物理上实际使用的是机器的 GPU1。

## 5. 下一步执行顺序

## 第 1 步：固定只用 GPU1 跑 ScanNet200

先不要直接恢复之前的 formal run。建议新开一个实验名，避免覆盖旧日志：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_bs1 \
  -g 1 \
  -o batch_size=1 \
  -o empty_cache=True
```

这个实验的目的不是最终刷分，而是确认：

1. GPU1 是否能稳定跑过第 2 个 epoch。
2. batch size 1 是否可以避免 OOM。
3. RCPL 的训练曲线是否稳定。
4. 1 epoch 评估是否能复现 smoke 中的正信号。

运行前后都记录：

```bash
nvidia-smi
```

确认训练进程只出现在物理 GPU1。

## 第 2 步：如果 GPU1 + batch size 1 仍 OOM，先修实现

如果 GPU1 仍然 OOM，说明问题不只是 GPU0 被占用，而是当前 RCPL 的 similarity 计算实现峰值显存太高。

这时优先修改实现，而不是继续盲目调低所有创新参数。

建议在配置中新增：

```python
rcpl_similarity_chunk_size = 32768
```

并将 `target_calibrate_rcpl()` 中的一次性 similarity 计算改为分块计算。

当前一次性计算：

```python
similarities = F.cosine_similarity(
    feat_target[:, None, :],
    updated_prototypes[None, :, :],
    dim=-1,
)
```

建议改为逻辑等价的 chunk 计算：

```python
chunk_size = getattr(self.cfg, "rcpl_similarity_chunk_size", 32768)
similarities_list = []
for chunk_start in range(0, feat_target.shape[0], chunk_size):
    chunk_feat = feat_target[chunk_start : chunk_start + chunk_size]
    chunk_sim = F.cosine_similarity(
        chunk_feat[:, None, :],
        updated_prototypes[None, :, :],
        dim=-1,
    )
    similarities_list.append(chunk_sim)
similarities = torch.cat(similarities_list, dim=0)
```

这个改法不改变 RCPL 的方法定义，只降低瞬时显存峰值。

## 第 3 步：如果 46GB 仍 OOM，再降参数

如果在 GPU1、batch size 1、similarity chunk 之后仍然 OOM，才说明当前方法或参数对 A40 过重。

推荐保守参数组合：

```bash
-o batch_size=1 \
-o empty_cache=True \
-o rcpl_k_max=2 \
-o rcpl_beta_pl=0.3 \
-o rcpl_max_support_points=2048 \
-o rcpl_similarity_chunk_size=32768
```

对应含义：

| 参数 | 当前默认 | 保守值 | 目的 |
|---|---:|---:|---|
| batch_size | 2 | 1 | 直接降低训练显存 |
| rcpl_k_max | 3 | 2 | 减少过宽候选集合 |
| rcpl_beta_pl | 0.5 | 0.3 | 降低 partial loss 对 base 的干扰 |
| rcpl_max_support_points | 4096 | 2048 | 降低 support prototype 相关开销 |
| rcpl_similarity_chunk_size | 未设置 | 32768 | 降低 similarity 峰值显存 |

保守实验命令：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_safe \
  -g 1 \
  -o batch_size=1 \
  -o empty_cache=True \
  -o rcpl_k_max=2 \
  -o rcpl_beta_pl=0.3 \
  -o rcpl_max_support_points=2048 \
  -o rcpl_similarity_chunk_size=32768
```

## 第 4 步：先在 ScanNet200 做轻量验证

ScanNet200 当前已经跑通，因此下一阶段应该先用它做轻量化验证，不急着迁移到 ScanNet++。

推荐三组轻量实验：

| 组别 | 目的 | epoch | batch size |
|---|---|---:|---:|
| official GFS-VL baseline | 本地公平 baseline | 1-3 | 1 |
| RCPL 默认 | 验证默认 RCPL 趋势 | 1-3 | 1 |
| RCPL safe | 验证保守参数是否更稳 | 1-3 | 1 |

### 4.1 本地 official GFS-VL baseline

先跑一个本地 baseline，避免只和论文平均结果比：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5 \
  -n b0_gfsvl_k5_regis1_gpu1_e3 \
  -g 1 \
  -o epoch=3 \
  -o eval_epoch=3 \
  -o batch_size=1 \
  -o empty_cache=True \
  -o regis_train_list='["regis1"]' \
  -o backbone_weight=./pretrain_weights/backbone_weights/scannet200/model_best.pth \
  -o vlm_3d_weight=./pretrain_weights/sparseunet32_636.pth
```

### 4.2 RCPL 默认轻量实验

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_e3 \
  -g 1 \
  -o epoch=3 \
  -o eval_epoch=3 \
  -o batch_size=1 \
  -o empty_cache=True
```

### 4.3 RCPL safe 轻量实验

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_safe_e3 \
  -g 1 \
  -o epoch=3 \
  -o eval_epoch=3 \
  -o batch_size=1 \
  -o empty_cache=True \
  -o rcpl_k_max=2 \
  -o rcpl_beta_pl=0.3 \
  -o rcpl_max_support_points=2048 \
  -o rcpl_similarity_chunk_size=32768
```

轻量实验评价标准：

1. 优先看 Novel mIoU。
2. 第二看 HM。
3. 同时观察 Base mIoU 是否继续大幅下降。
4. 如果 Novel 提升但 Base 掉太多，下一步启用 base-anchor。
5. 如果 Novel 和 Base 都下降，说明 candidate set 或 loss 权重需要回退。

## 第 5 步：跑满 ScanNet200 正式主实验

只有当轻量实验满足下面条件后，才进入 20 epoch：

1. GPU1 上无 OOM。
2. 1-3 epoch 内 Novel mIoU 不低于本地 official GFS-VL baseline。
3. HM 不明显低于 baseline。
4. Base mIoU 下降可控。

正式实验建议命令：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_full \
  -g 1 \
  -o batch_size=1 \
  -o empty_cache=True \
  -o rcpl_similarity_chunk_size=32768
```

如果 base mIoU 仍然下降明显，再尝试：

```bash
-o rcpl_beta_anchor=0.01
```

或：

```bash
-o rcpl_beta_anchor=0.05
```

## 6. ScanNet++ 当前状态与下一步

### 6.1 当前状态判断

当前文件：

```text
/mnt/sda1/feifei/FewShot/downloads/ScanNetpp.tar.gz
```

当前大小约：

```text
20.87 GB
```

但之前记录的预期大小约：

```text
23.14 GB
```

同时当前没有：

```text
/mnt/sda1/feifei/FewShot/data/ScanNetpp
```

也没有正在运行的下载进程。

因此当前判断：

```text
ScanNet++ 大概率还没有完整下载，暂时不能进行 smoke test。
```

### 6.2 ScanNet++ 下一步处理

先续传并校验：

```bash
cd /mnt/sda1/feifei/FewShot/downloads

export http_proxy=http://127.0.0.1:44831
export https_proxy=http://127.0.0.1:44831
export HTTP_PROXY=http://127.0.0.1:44831
export HTTPS_PROXY=http://127.0.0.1:44831
export all_proxy=socks5h://127.0.0.1:7891
export ALL_PROXY=socks5h://127.0.0.1:7891

# 续传命令需要使用之前 HuggingFace 数据文件的真实下载 URL。
# 如果使用 wget，务必加 -c 断点续传。
wget -c -O ScanNetpp.tar.gz "<HF_SCANNETPP_TAR_GZ_URL>"
```

下载完成后，先检查压缩包：

```bash
tar -tzf /mnt/sda1/feifei/FewShot/downloads/ScanNetpp.tar.gz | sed -n '1,40p'
```

然后解压：

```bash
tar -xzf /mnt/sda1/feifei/FewShot/downloads/ScanNetpp.tar.gz \
  -C /mnt/sda1/feifei/FewShot/data
```

确认目录：

```bash
ls -lh /mnt/sda1/feifei/FewShot/data/ScanNetpp
```

### 6.3 ScanNet++ smoke test

ScanNet++ 不建议直接正式训练，先跑 1-shot、1 epoch、batch size 1 smoke：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p "conda run -n pointcept python" \
  -d scannetpp \
  -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl \
  -n smoke_scannetpp_k1_rcpl_gpu1 \
  -g 1 \
  -o epoch=1 \
  -o eval_epoch=1 \
  -o batch_size=1 \
  -o empty_cache=True \
  -o rcpl_similarity_chunk_size=32768
```

ScanNet++ smoke 的通过标准：

1. 能正常加载 ScanNet++ dataset。
2. 能正常加载 ScanNet++ backbone。
3. 能跑完 1 epoch。
4. 能保存 checkpoint。
5. 能完成 evaluation。

## 7. 日志检查命令

### 7.1 查看训练是否还在跑

```bash
ps -u "$USER" -o pid,stat,etime,%cpu,%mem,cmd | \
  rg 'train.py|test.py|conda run|ScanNetpp|wget'
```

### 7.2 查看 GPU

```bash
nvidia-smi
```

或更简洁：

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader,nounits
```

### 7.3 抽取关键结果

```bash
rg -n "Val result|Eval result|OutOfMemory|Traceback|Train: \\[[0-9]+/[0-9]+\\]\\[[0-9]+/[0-9]+\\]" \
  exp/scannet200/*/train.log \
  exp/scannet200/*/test.log
```

### 7.4 查看某个实验最后日志

```bash
tail -n 120 exp/scannet200/<EXP_NAME>/train.log
tail -n 120 exp/scannet200/<EXP_NAME>/test.log
```

## 8. 下一阶段决策规则

### 8.1 如果 GPU1 + batch size 1 不 OOM

继续完成 ScanNet200 轻量实验，并补 official GFS-VL baseline。

### 8.2 如果 GPU1 + batch size 1 仍 OOM

立即实现 `rcpl_similarity_chunk_size`，不要继续硬跑。

### 8.3 如果 chunk 后仍 OOM

使用 safe 参数：

```text
batch_size=1
rcpl_k_max=2
rcpl_beta_pl=0.3
rcpl_max_support_points=2048
rcpl_similarity_chunk_size=32768
```

### 8.4 如果 Novel mIoU 提升但 Base mIoU 明显下降

优先尝试：

```text
rcpl_beta_anchor=0.01
rcpl_beta_pl=0.3
rcpl_k_max=2
```

### 8.5 如果 Novel 和 Base 都下降

说明当前 candidate set 构造或 loss 权重不稳，优先回退：

```text
rcpl_beta_pl 从 0.5 降到 0.3
rcpl_k_max 从 3 降到 2
提高候选阈值约束
减少 partial-label 覆盖区域
```

## 9. 当前最推荐执行路线

推荐路线如下：

```text
1. 用 GPU1 跑 ScanNet200 RCPL e3 bs1。
2. 如果 OOM，先加 similarity chunk。
3. 用 GPU1 跑 ScanNet200 official GFS-VL e3 bs1 baseline。
4. 对比本地 baseline 与 RCPL。
5. 选择默认 RCPL 或 safe RCPL 跑 20 epoch。
6. 同步续传 ScanNet++。
7. ScanNet++ 完整解压后，只做 k1 smoke。
8. ScanNet200 结果稳定后，再迁移到 ScanNet++。
```

这条路线最稳，因为它先在已经跑通的 ScanNet200 上验证方法可行性，避免同时被新数据集、OOM、参数不稳三个问题缠住。
