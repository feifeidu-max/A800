# GFS-VL/RCPL 服务器迁移完整手册

本文档用于把当前服务器上的 GFS-VL/RCPL 项目无缝迁移到新服务器。目标是：新服务器不重新搭项目、不重新配 Python 环境，直接解压项目包和 conda 环境包，复制数据后即可继续训练、评估或续训。

## 0. 当前迁移包内容

当前迁移包路径：

```bash
/mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl
```

目录结构：

```text
migration_bundle_gfs_vl_rcpl/
  MIGRATION_FULL_GUIDE.md
  RESTORE_QUICKSTART.txt
  archives/
    gfs-vl-official.tar.gz
    pointcept_conda_env.tar.gz
  logs/
    conda_pack_pointcept.log
    conda_pack_pointcept.pid
  metadata/
    SHA256SUMS.txt
    data_rsync_command.txt
    disk_usage.txt
    git_state.txt
    nvidia_smi.txt
    pointcept_environment.yml
    pointcept_pip_freeze.txt
    system_uname.txt
  scripts/
    migration_pack.sh
    migration_restore.sh
```

核心文件：

```text
archives/gfs-vl-official.tar.gz       # 项目代码、配置、文档、exp、checkpoint、日志和评估结果
archives/pointcept_conda_env.tar.gz   # 已打包好的 pointcept conda 环境
scripts/migration_restore.sh          # 新服务器恢复脚本
metadata/SHA256SUMS.txt               # 两个核心压缩包的 SHA256 校验值
```

当前包大小：

```text
migration_bundle_gfs_vl_rcpl 约 9.6G
data/ 数据集目录约 53G，未打进迁移包，建议单独 rsync
```

## 1. 在旧服务器上复制迁移包

先把迁移包拷贝到新服务器。假设新服务器用户名和地址为：

```text
USER@NEW_SERVER
```

推荐用 `rsync`，支持断点续传：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/ \
  USER@NEW_SERVER:/mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/
```

如果新服务器没有 `/mnt/sda1/feifei/FewShot`，可以换成你自己的路径，例如：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/ \
  USER@NEW_SERVER:/data/feifei/FewShot/migration_bundle_gfs_vl_rcpl/
```

后文默认使用：

```bash
/mnt/sda1/feifei/FewShot
```

如果你的新服务器使用其他路径，把命令中的这个路径整体替换即可。

## 2. 在旧服务器上复制数据集

数据集目录没有打进迁移包，建议单独搬：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/data/ \
  USER@NEW_SERVER:/mnt/sda1/feifei/FewShot/data/
```

如果新服务器根路径不同，例如 `/data/feifei/FewShot`：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/data/ \
  USER@NEW_SERVER:/data/feifei/FewShot/data/
```

推荐新服务器保持如下结构：

```text
FewShot/
  gfs-vl-official/
  data/
  migration_bundle_gfs_vl_rcpl/
```

这样项目配置里的相对路径 `data/...` 可以继续工作。

## 3. 在新服务器上校验迁移包

进入迁移包目录：

```bash
cd /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl
```

校验压缩包：

```bash
sha256sum -c metadata/SHA256SUMS.txt
```

预期看到：

```text
archives/gfs-vl-official.tar.gz: OK
archives/pointcept_conda_env.tar.gz: OK
```

如果校验失败，说明传输过程中包损坏，需要重新 `rsync` 对应文件。

当前 SHA256：

```text
06a9e56bd4a894ac07b2b142512fac28fb75a78c5a5ef9ca351cb5a05b9069c7  archives/gfs-vl-official.tar.gz
8ba12373cec8b81370150decd5fc14dfd38d2a11b5ec0ddc7293443864ddd783  archives/pointcept_conda_env.tar.gz
```

## 4. 在新服务器上一键恢复项目和环境

推荐恢复路径：

```text
项目根目录: /mnt/sda1/feifei/FewShot
环境目录:   /mnt/sda1/feifei/miniconda3/envs
环境名:     pointcept
```

执行：

```bash
cd /mnt/sda1/feifei/FewShot

bash migration_bundle_gfs_vl_rcpl/scripts/migration_restore.sh \
  --bundle-dir migration_bundle_gfs_vl_rcpl \
  --target-root /mnt/sda1/feifei/FewShot \
  --env-root /mnt/sda1/feifei/miniconda3/envs \
  --env-name pointcept
```

恢复完成后会得到：

```text
/mnt/sda1/feifei/FewShot/gfs-vl-official
/mnt/sda1/feifei/miniconda3/envs/pointcept
```

如果新服务器路径不同，例如 `/data/feifei/FewShot` 和 `/data/feifei/miniconda3/envs`：

```bash
cd /data/feifei/FewShot

bash migration_bundle_gfs_vl_rcpl/scripts/migration_restore.sh \
  --bundle-dir migration_bundle_gfs_vl_rcpl \
  --target-root /data/feifei/FewShot \
  --env-root /data/feifei/miniconda3/envs \
  --env-name pointcept
```

## 5. 激活环境并做基础验证

激活环境：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
```

进入项目：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

检查 Python：

```bash
python -V
```

当前迁移环境应为：

```text
Python 3.8.20
```

检查 PyTorch 和 CUDA：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

检查核心脚本语法：

```bash
python -m py_compile scripts/auto_resume_train.py pointcept/engines/train.py
```

检查项目能否 import：

```bash
PYTHONPATH=$(pwd):${PYTHONPATH:-} python -c "import pointcept; print('pointcept import ok')"
```

查看 GPU：

```bash
nvidia-smi
```

## 6. 检查数据是否到位

进入项目根目录：

```bash
cd /mnt/sda1/feifei/FewShot
```

检查数据目录：

```bash
du -sh data
find data -maxdepth 2 -type d | head -n 40
```

至少应存在项目需要的数据，例如：

```text
data/ScanNet200
data/ScanNetpp
```

具体目录名以当前配置为准。ScanNet++ 配置中使用的是：

```text
data/ScanNetpp
```

如果新服务器路径不同，只要保持：

```text
FewShot/gfs-vl-official
FewShot/data
```

一般无需改配置。

## 7. 检查已迁移实验结果

进入项目：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

ScanNet++ 当前补评估结果在：

```bash
exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1/test.log
```

查看最终指标：

```bash
rg "Eval result|Val result" exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1/test.log
```

当前已知最终结果：

```text
Final mIoU: 0.2661
BASE:       0.4158
NOVEL:      0.1663
hm_mIoU:    0.2376
```

ScanNet200 相关实验结果在：

```bash
exp/scannet200/
```

查看最近训练日志：

```bash
find exp/scannet200 -name train.log | sort | tail -n 20
```

## 8. 继续运行自动监督训练

进入项目并激活环境：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

查看自动训练脚本帮助：

```bash
python scripts/auto_resume_train.py --help
```

如果要继续在 GPU1 跑 ScanNet++，需要先确认新服务器 GPU 编号：

```bash
nvidia-smi
```

示例命令：

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/auto_resume_train.py \
  --dataset scannetpp \
  --config semseg-pt-v3m1-0-gfsregistrain_k1_rcpl \
  --exp-name scannetpp_k1_rcpl_auto_gpu1_resume_new_server \
  --gpu 1 \
  --num-gpus 1 \
  --python /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python \
  --bs-list 5,4,3,2,1 \
  --rcpl-chunk-list 32768,16384,8192,4096,2048,1024 \
  --retry-oom-exhausted \
  --oom-exhausted-wait-seconds 1800
```

如果新服务器路径不同，把 `--python` 改成新环境路径，例如：

```text
/data/feifei/miniconda3/envs/pointcept/bin/python
```

## 9. 继续补评估或重新评估

当前迁移包中包含一个临时补评估脚本：

```bash
scripts/tmp_resume_scannetpp_final_eval.sh
```

注意：这个脚本里写了旧服务器绝对路径。如果新服务器路径仍是：

```text
/mnt/sda1/feifei/FewShot
/mnt/sda1/feifei/miniconda3/envs/pointcept
```

可以直接运行：

```bash
bash scripts/tmp_resume_scannetpp_final_eval.sh
```

如果新服务器路径不同，先修改脚本中的：

```text
ROOT
PYTHON_BIN
WEIGHT
SAVE_PATH
LOG_DIR
```

也可以不用脚本，直接手动评估：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

python tools/test.py \
  --config-file configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k1_rcpl.py \
  --num-gpus 1 \
  --options \
  save_path=./exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1 \
  weight=/mnt/sda1/feifei/FewShot/gfs-vl-official/exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1/model/regis1_model_last.pth \
  empty_cache=True \
  rcpl_similarity_chunk_size=8192
```

## 10. 新服务器路径不同怎么办

最推荐保持旧路径：

```text
/mnt/sda1/feifei/FewShot
/mnt/sda1/feifei/miniconda3/envs/pointcept
```

如果无法保持旧路径，也可以迁移到其他路径，但需要注意：

1. 项目配置多数使用相对路径，保持 `FewShot/gfs-vl-official` 和 `FewShot/data` 的相对关系即可。
2. 临时脚本中可能有绝对路径，需要手动改。
3. 旧日志和旧 supervisor state 中记录的 checkpoint 路径是旧路径，续训时建议显式传入新路径。
4. `conda-pack` 解压后必须执行 `conda-unpack`，恢复脚本已自动执行。

快速查找旧路径：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
rg "/mnt/sda1/feifei/FewShot|/mnt/sda1/feifei/miniconda3" scripts configs docs exp -g "*.sh" -g "*.py" -g "*.json" -g "*.txt" -g "*.md"
```

如果项目迁移到 `/data/feifei/FewShot`，可重点改临时脚本和新命令，不建议批量改历史日志。

## 11. 常见问题

### 11.1 `torch.cuda.is_available()` 是 False

先看驱动：

```bash
nvidia-smi
```

如果 `nvidia-smi` 不可用，优先修新服务器 NVIDIA driver。不要先重装项目。

### 11.2 `ModuleNotFoundError: No module named 'pointcept'`

进入项目根目录后设置：

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH:-}
```

再运行脚本。

### 11.3 `conda-unpack` 报错

确认环境包完整：

```bash
sha256sum -c metadata/SHA256SUMS.txt
```

如果校验没问题，再手动执行：

```bash
/mnt/sda1/feifei/miniconda3/envs/pointcept/bin/conda-unpack
```

### 11.4 数据找不到

检查配置里的 `data_root`：

```bash
rg "data_root" configs/scannetpp configs/scannet200
```

检查数据目录：

```bash
ls -lah /mnt/sda1/feifei/FewShot/data
```

保持 `gfs-vl-official` 和 `data` 同级，一般最省事。

### 11.5 OOM

先确认物理 GPU：

```bash
nvidia-smi
```

注意：

```text
-g 1 只表示使用 1 张 GPU，不表示物理 1 号卡。
```

要指定物理 GPU1：

```bash
CUDA_VISIBLE_DEVICES=1 ...
```

如果 `batch_size=1` 仍 OOM，优先降低：

```text
rcpl_similarity_chunk_size
```

推荐序列：

```text
32768, 16384, 8192, 4096, 2048, 1024
```

当前 `scripts/auto_resume_train.py` 已支持自动尝试更小 batch size 和更小 `rcpl_similarity_chunk_size`。

## 12. 迁移成功判定

完成下面几项，就可以认为迁移成功：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

python -V
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m py_compile scripts/auto_resume_train.py pointcept/engines/train.py
rg "Eval result" exp/scannetpp/scannetpp_k1_rcpl_auto_gpu1_bs1_chunk8192_resume_attempt01_bs1/test.log
du -sh ../data
```

如果这些都正常，新服务器已经可以继续当前实验。

## 13. 搬迁后建议做一次 Git 存档

新服务器恢复后建议立刻做一次存档：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
git status --short
git add pointcept scripts configs docs
git commit -m "archive migrated rcpl project state"
```

如果不想提交实验产物，不要 `git add exp`。

## 14. 最短操作版

旧服务器：

```bash
rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/ \
  USER@NEW_SERVER:/mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl/

rsync -aH --info=progress2 \
  /mnt/sda1/feifei/FewShot/data/ \
  USER@NEW_SERVER:/mnt/sda1/feifei/FewShot/data/
```

新服务器：

```bash
cd /mnt/sda1/feifei/FewShot/migration_bundle_gfs_vl_rcpl
sha256sum -c metadata/SHA256SUMS.txt

cd /mnt/sda1/feifei/FewShot
bash migration_bundle_gfs_vl_rcpl/scripts/migration_restore.sh \
  --bundle-dir migration_bundle_gfs_vl_rcpl \
  --target-root /mnt/sda1/feifei/FewShot \
  --env-root /mnt/sda1/feifei/miniconda3/envs \
  --env-name pointcept

source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m py_compile scripts/auto_resume_train.py pointcept/engines/train.py
```
