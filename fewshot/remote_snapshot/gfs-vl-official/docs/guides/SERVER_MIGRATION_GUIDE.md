# 服务器迁移一键部署指南

本文档用于把当前 GFS-VL/RCPL 项目迁移到新服务器，目标是尽量避免重新搭环境、重新下载权重、重新整理配置。

## 当前建议

推荐迁移方式是：

1. 项目代码和实验产物打成一个包。
2. `pointcept` conda 环境用 `conda-pack` 打成可搬迁环境包。
3. `data/` 数据集目录单独用 `rsync` 搬迁，除非确实想打成一个很大的压缩包。

当前本机大致体积：

- 项目：`/mnt/sda1/feifei/FewShot/gfs-vl-official`，约 5.8G，包含 `exp/` 实验产物。
- 数据：`/mnt/sda1/feifei/FewShot/data`，约 53G。
- 环境：`/mnt/sda1/feifei/miniconda3/envs/pointcept`，约 11G。

## 打包命令

在当前服务器执行：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
chmod +x scripts/migration_pack.sh scripts/migration_restore.sh
bash scripts/migration_pack.sh --out-dir /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl
```

这会生成：

```text
/mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/
  archives/
    gfs-vl-official.tar.gz
    pointcept_conda_env.tar.gz
  metadata/
    git_state.txt
    pointcept_environment.yml
    pointcept_pip_freeze.txt
    nvidia_smi.txt
    disk_usage.txt
    data_rsync_command.txt
  scripts/
    migration_restore.sh
  RESTORE_QUICKSTART.txt
```

如果你希望把 `data/` 也一起压缩进去：

```bash
bash scripts/migration_pack.sh \
  --out-dir /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl_with_data \
  --include-data
```

不推荐默认打包数据，因为数据目录较大，单独 `rsync` 更容易断点续传。

## 数据迁移

推荐用 `rsync`：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/data/ \
  USER@NEW_SERVER:/mnt/sda1/feifei/FewShot/data/
```

如果新服务器路径不同，例如 `/data/feifei/FewShot`，则同步到：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/data/ \
  USER@NEW_SERVER:/data/feifei/FewShot/data/
```

项目配置中多数路径使用相对路径 `data/...`，只要新服务器保持：

```text
FewShot/
  gfs-vl-official/
  data/
```

一般不需要改配置。

## 新服务器恢复

把整个迁移包复制到新服务器后执行：

```bash
cd /path/to/migration_bundle_gfs_vl_rcpl_parent
bash migration_bundle_gfs_vl_rcpl/scripts/migration_restore.sh \
  --bundle-dir migration_bundle_gfs_vl_rcpl \
  --target-root /mnt/sda1/feifei/FewShot \
  --env-root /mnt/sda1/feifei/miniconda3/envs
```

恢复后激活环境：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

验证：

```bash
python -V
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m py_compile scripts/auto_resume_train.py pointcept/engines/train.py
```

## 继续实验

如果要继续使用自动监督训练脚本，优先使用：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
CUDA_VISIBLE_DEVICES=1 python scripts/auto_resume_train.py --help
```

如果要补 ScanNet++ 最终评估，可参考：

```bash
bash scripts/tmp_resume_scannetpp_final_eval.sh
```

注意这个脚本目前写死了旧路径：

```text
/mnt/sda1/feifei/FewShot/gfs-vl-official
/mnt/sda1/feifei/miniconda3/envs/pointcept
```

如果新服务器路径不同，需要先改脚本里的 `ROOT`、`PYTHON_BIN`、`WEIGHT`。

## 迁移前检查

迁移前建议确认：

```bash
tail -n 80 exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1/test.log
ps -ef | rg 'tools/test.py|auto_resume_train.py'
git status --short
```

如果有正在跑的实验，优先等当前 epoch 或当前 evaluation 结束，再打包最新 `exp/`。

## 常见问题

### conda-pack 不存在

`migration_pack.sh` 默认会自动安装 `conda-pack` 到 base conda。如果网络不通，可以先手动安装：

```bash
/mnt/sda1/feifei/miniconda3/bin/python -m pip install conda-pack
```

### 新服务器 CUDA 驱动不同

`conda-pack` 会搬走 PyTorch/CUDA runtime，但仍依赖新服务器 NVIDIA driver。恢复后用：

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

如果 `torch.cuda.is_available()` 为 `False`，先检查驱动，不要急着重装整个项目。

### 路径不同

项目内部大多数数据路径是相对路径，推荐新服务器也保持：

```text
FewShot/gfs-vl-official
FewShot/data
```

如果不能保持，需要重点检查：

- 临时脚本中的绝对路径。
- `exp/` 日志中记录的旧 checkpoint 路径。
- 续训命令里的 `--resume-from` 或 `weight=...`。
