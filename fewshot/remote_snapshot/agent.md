# Agent 项目指南

本文档给后续进入本仓库的 AI agent / 开发者快速定位项目、环境和实验流程。当前仓库根目录为：

```bash
/mnt/sda1/feifei/FewShot
```

## 项目概览

这是一个围绕 GFS-VL / RCPL 的 few-shot 3D 点云语义分割实验工作区。原始主代码来自 `gfs-vl-official/`，任务背景是 generalized few-shot 3D point cloud segmentation，核心数据集包括 ScanNet200 和 ScanNet++。

根目录下同时包含数据、权重、迁移包、新隔离实验副本和一些临时/辅助目录。做代码修改时必须先判断目标：复现原文 baseline 用 `gfs-vl-official/`；新的 incremental RCPL 实验用 `gfs-vl-rcpl-incremental-exp/`，不要把探索性改动误合回 official。

## 目录说明

- `gfs-vl-official/`：主项目代码，包含 Pointcept 风格训练框架、configs、scripts、tools、docs 和实验输出。
- `gfs-vl-official/pointcept/`：核心 Python 包；训练逻辑、数据集、模型、工具函数都在这里。
- `gfs-vl-official/pointcept/engines/train.py`：当前 RCPL 训练逻辑的关键实现位置。
- `gfs-vl-official/configs/`：训练配置，按 `scannet`、`scannet200`、`scannetpp` 分目录。
- `gfs-vl-official/scripts/`：训练、测试、自动恢复和迁移脚本。
- `gfs-vl-official/tools/`：训练/测试入口脚本。
- `gfs-vl-official/docs/RCPL_METHOD_WRITEUP.md`：RCPL 方法说明和论文写作素材。
- `gfs-vl-official/RCPL_EXPERIMENTS.md`：当前 RCPL 实验命令和路径约定。
- `gfs-vl-rcpl-incremental-exp/`：当前新的隔离实验副本，用于验证“RCPL 作为 baseline 增量模块”的修正版；它共享根目录 `data/`、`pretrain_weights/`，并把 `exp/scannet200/ptv3_bk` 链接到 official 的 clean backbone。
- `gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py`：新 incremental RCPL 的实际实现位置，不等同于 official 里的旧实现。
- `gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl*.py`：新 incremental RCPL 配置，当前 `k5` 的 `rcpl_beta_pl=0.3`。
- `docs/监督脚本经验总结.md`：当前项目监督脚本经验手册；写新 supervisor / chain 前先读。
- `data/`：大型预处理数据集目录，体积很大，不要无故遍历、格式化或加入无关改动。
- `pretrain_weights/`：预训练权重目录，体积较大，不要移动或改名。
- `downloads/`、`tmp/`、`tmp_scannetpp_check/`：下载和临时检查目录。
- `migration_bundle_gfs_vl_rcpl/`：迁移包，包含项目代码归档、conda 环境包、恢复脚本和元数据。
- `fewshot/`：论文、备忘和想法文档。
- `clash-for-linux-install/`：看起来是无关的 Clash 安装项目，除非用户明确要求，否则不要动。

`gfs-vl-official/data`、`gfs-vl-official/pretrain_weights`、`gfs-vl-rcpl-incremental-exp/data`、`gfs-vl-rcpl-incremental-exp/pretrain_weights` 都是到根目录 `data/`、`pretrain_weights/` 的符号链接。

`gfs-vl-rcpl-incremental-exp/exp/scannet200/ptv3_bk` 是到 `gfs-vl-official/exp/scannet200/ptv3_bk` 的符号链接；不要随手移动或删除。

## 环境与依赖

官方 README 给出的基础要求：

- CUDA 11.8+
- PyTorch 1.13.0+
- 项目曾在 RTX 3090 和 A100 上测试

当前迁移包中提到的 conda 环境名是 `pointcept`。常用检查命令：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
python -V
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m py_compile scripts/auto_resume_train.py pointcept/engines/train.py
```

如果迁移到新机器，优先阅读：

- `migration_bundle_gfs_vl_rcpl/RESTORE_QUICKSTART.txt`
- `migration_bundle_gfs_vl_rcpl/MIGRATION_FULL_GUIDE.md`

## 关键数据与权重路径

实验文档中约定的路径：

- 主代码：`/mnt/sda1/feifei/FewShot/gfs-vl-official`
- ScanNet200：`data/ScanNet200`
- ScanNet++：`data/ScanNetpp`
- 3D VLM 权重：`pretrain_weights/sparseunet32_636.pth`
- ScanNet200 clean backbone：`gfs-vl-official/exp/scannet200/ptv3_bk/model/model_best.pth`
- ScanNet++ backbone：`pretrain_weights/backbone_weights/scannetpp/model_best.pth`

在 `gfs-vl-official/` 内部运行命令时，这些路径通常可通过符号链接写成 `./data/...` 和 `./pretrain_weights/...`。

### ScanNet200 clean base-only backbone 特别说明

截至 2026-05-09，ScanNet200 few-shot 实验应使用作者官方开源的 base-only backbone：

- 官方仓库说明页：`https://github.com/zhaochongan/gfs-vl`
- 官方 HuggingFace 目录：`https://huggingface.co/ZhaochongAn/GFS_VL/tree/main/backbone_weights/scannet200`
- 官方文件：`backbone_weights/scannet200/model_best.pth`
- 官方文件 SHA256：`09f5f6ceb08c2b93c657349e66f45bfbe9c59bc78235a1d4ec66bd55b4233301`
- 本地 clean 目标路径：`gfs-vl-official/exp/scannet200/ptv3_bk/model/model_best.pth`

校验 clean backbone 的关键标准：

```bash
/mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python - <<'PY'
import torch
p = "gfs-vl-official/exp/scannet200/ptv3_bk/model/model_best.pth"
ckpt = torch.load(p, map_location="cpu")
sd = ckpt.get("state_dict", ckpt)
print("epoch", ckpt.get("epoch"))
for k, v in sd.items():
    if "seg_head" in k:
        print(k, tuple(v.shape))
PY
```

clean 官方权重应显示：

- `epoch 81`
- `module.seg_head.weight (12, 64)`
- `module.seg_head.bias (12,)`

如果显示 `module.seg_head.weight (200, 64)`，这不是 paper-comparable 的 clean base-only backbone，而是全 200 类监督 checkpoint，会污染 ScanNet200 few-shot baseline / RCPL 对比。

## 常用命令

进入主项目：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

ScanNet200 5-shot baseline，仅 `regis1`：

```bash
sh scripts/train.sh -p python -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5 \
  -n b0_gfsvl_k5_regis1 -g 1 \
  -o batch_size=2 -o num_worker=8 \
  -o regis_train_list='["regis1"]' \
  -o vlm_3d_weight=./pretrain_weights/sparseunet32_636.pth \
  -o backbone_weight=./exp/scannet200/ptv3_bk/model/model_best.pth
```

RCPL 分阶段消融，ScanNet200 5-shot `regis1`：

```bash
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p1_fixed_regis1 -n p1_fixed_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p2_support_regis1 -n p2_support_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p3_neg_regis1 -n p3_neg_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 -n p4_hybrid_k5_regis1 -g 1
```

正式 ScanNet200 RCPL 运行：

```bash
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl -n rcpl_k5_full -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_bar -n rcpl_bar_k5_full -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl -n rcpl_k1_full -g 1
```

ScanNet++ 确认实验：

```bash
sh scripts/train.sh -p python -d scannetpp -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl -n rcpl_scpp_k1_full -g 1
```

## RCPL 相关实现

RCPL 全称为 Risk-Controlled Partial-Label learning。当前实现是在 GFS-VL 基础上，为 unknown/background 区域的 novel 类伪标签引入风险控制的候选标签集合，而不是强制使用单一 hard pseudo label。

优先阅读：

- `gfs-vl-official/docs/RCPL_METHOD_WRITEUP.md`
- `gfs-vl-official/RCPL_EXPERIMENTS.md`
- `gfs-vl-official/pointcept/engines/train.py`
- `gfs-vl-official/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl*.py`
- `gfs-vl-official/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k1_rcpl.py`

训练日志中已有的 RCPL 信号：

- `loss_hard`
- `loss_partial`
- `loss_bar`
- `rcpl_candidate_size`
- `rcpl_singleton_ratio`
- `rcpl_partial_ratio`
- `rcpl_ignore_ratio`

## 开发注意事项

- 优先使用 `rg` 搜索代码，不要对 `data/`、`pretrain_weights/`、`.git/` 做全量扫描。
- 修改前先看 `git status --short`，当前工作区可能已有大量数据文件和用户改动。
- 不要还原、删除或移动用户已有文件，尤其是数据集、权重、实验输出和迁移包。
- 代码改动优先限制在 `gfs-vl-official/`，除非用户明确要求修改根目录文档或迁移脚本。
- 配置文件很多，新增配置时尽量沿用同目录已有命名和参数风格。
- 训练可能很耗时、依赖 GPU 和 CUDA 扩展。普通代码检查优先用 `python -m py_compile` 或小范围 smoke test。
- 如果需要运行训练，先确认 GPU、环境和输出目录，避免覆盖已有实验。

## 快速定位建议

找训练入口：

```bash
rg "class .*Trainer|def train|TRAINERS" gfs-vl-official/pointcept gfs-vl-official/tools
```

找 RCPL 参数：

```bash
rg "rcpl_|partial|candidate|Risk|GFS_VL_RCPL" gfs-vl-official/pointcept gfs-vl-official/configs
```

找数据集注册和读取逻辑：

```bash
rg "ScanNet|ScanNetPP|DATASETS|register" gfs-vl-official/pointcept/datasets gfs-vl-official/configs
```

找脚本入口参数：

```bash
sed -n '1,220p' gfs-vl-official/scripts/train.sh
sed -n '1,220p' gfs-vl-official/tools/train.py
```

## 当前仓库状态提示

此工作区体积很大，根目录下至少包含：

- `data/`：约几十 GB 级别
- `.git/`：约几十 GB 级别
- `downloads/`、`migration_bundle_gfs_vl_rcpl/`、`gfs-vl-official/`、`pretrain_weights/` 等大型目录

因此后续 agent 做任何检索、diff 或状态检查时，都应缩小范围，避免把数据目录和二进制权重纳入常规操作。

## 最近踩过的坑

下面这些不是理论问题，而是已经在这台机器、这个项目里真实踩过的坑。后续继续做训练调度时，优先按这些经验处理。

### 2. `nohup > 某个日志文件` 前，日志目录必须先建好

已经实际踩过一次：

- 直接 `setsid nohup ... > exp/.../chain_launcher.out 2>&1 < /dev/null &`
- 但如果 `exp/.../` 目录还不存在，shell 会先因为重定向目标不存在而失败
- 表面上拿到了一个 PID，但进程其实没有真正活下来

所以后台挂任务前，先：

```bash
mkdir -p <log_dir>
```

然后再 `nohup`。

### 2.5. 后台“挂起秒退”是这台机器上反复出现过的真坑

已经不止一次出现这种情况：

- 命令表面上通过 `nohup ... &` 启动了
- shell 也回了一个 PID
- 但进程其实马上就退出了
- `launcher.out` 甚至可能是空的，看起来像“像是启动了，其实没挂住”

因此后续如果要后台起监督脚本，不要只看有没有 PID，要额外确认：

```bash
ps -eo pid,pgid,sid,stat,etime,cmd | rg '<script-name>|auto_resume_train.py|tools/train.py' | rg -v rg
```

如果发现 `nohup` 版本老是秒退，而前台直接跑能活，那么优先改用：

```bash
setsid <python> <script> >> <launcher.out> 2>&1 < /dev/null &
```

并且立即检查对应的 `state.json` / `supervisor.log` 是否真的开始更新。

### 2.6. “已经挂起”不能只看 `nohup` 返回的 PID，必须做两段式验收

这次 ScanNet200 clean RCPL `regis1` 续训里，已经把“为什么前几次看起来挂了、实际上没挂住”踩明白了：

前几次失败的真实原因不是单一问题，而是几类问题叠在一起：

1. `auto_resume_train.py` 在当前机器的 Python 版本上，曾因为 `argparse.BooleanOptionalAction` 不兼容而启动即退出。
2. 后来虽然脚本修好了，但归档逻辑会先把 `--resume-from` 指向的旧 attempt 目录挪进 `_archive/`，导致 resume checkpoint 路径立刻失效，又是“刚起就退”。
3. 再后来即使 `ps` 里能看到 `auto_resume_train.py` / `tools/train.py`，也不能说明真的进入训练，因为它可能还停留在：
   - 读取配置
   - 构建 dataloader
   - 建立 worker
   - 尚未真正建立 CUDA context
4. 只有当前台实测那次，既确认了训练主进程持续存活，又确认了 `nvidia-smi` 里出现了本实验 PID 的显存占用，这次才算真的“挂起成功”。

因此，后续所有“重新挂起训练”的验收标准都必须升级成下面这套两段式检查。

第一段：先确认进程真的活着，不是 shell 假启动

```bash
ps -eo pid,ppid,pgid,sid,stat,etime,cmd | rg 'auto_resume_train.py|tools/train.py|<exp-name>' | rg -v rg
```

至少要看到：

- `auto_resume_train.py` 还活着，或者它拉起的 `tools/train.py` 还活着
- `etime` 持续增长，而不是瞬间消失

第二段：确认它真的已经上 GPU，而不是只停在 CPU 启动阶段

```bash
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits
```

必须能看到：

- 本实验 `tools/train.py` 对应的 PID
- 该 PID 在目标 GPU 上有实际显存占用

如果只看到进程，不看到该 PID 的 GPU 显存占用，那么不能向用户说“已经挂起成功”，因为它可能还会在早期启动阶段退出。

必要时，正确做法是：

1. 先以前台方式短时间拉起监督脚本
2. 同步检查 `ps`
3. 再同步检查 `nvidia-smi`
4. 只有确认训练 PID 真正吃到 GPU 显存后，才算启动成功

这次成功挂住的判定依据就是：

- `ps` 中看到训练主进程 `tools/train.py`
- `nvidia-smi` 中看到该训练 PID 在 GPU1 上实际占用了显存

以后对用户的口径也要统一：

- “拿到 PID”不等于“已经挂起”
- “日志目录生成了”不等于“已经挂起”
- “train.log 开始写配置”也不等于“已经挂起”
- 只有“训练 PID 持续存活 + 该 PID 出现在 `nvidia-smi` 里并占用目标 GPU 显存”，才叫真正挂起成功

### 2.7. 监督脚本后台启动优先使用直接的 `setsid` 方式，并独立落盘

这是后来反复确认出的经验：如果 `nohup ... &` 或一层套一层的后台启动方式出现“看似启动、实际秒退”，不要继续在同一条路上硬撞。优先换成更直接的 `setsid` 后台启动方式，并让 supervisor 自己的输出独立落盘，再确认新 supervisor 和训练 PID 都活着。

推荐启动形态：

```bash
mkdir -p <log_dir>
setsid <python> <script> <args...> >> <launcher.out> 2>&1 < /dev/null &
```

验收必须同时看三件事：

```bash
ps -eo pid,ppid,pgid,sid,stat,etime,cmd | rg '<script-name>|auto_resume_train.py|tools/train.py|<exp-name>' | rg -v rg
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits
tail -n 80 <supervisor.log>
```

经验判断：

- `launcher.out` 用来记录 supervisor 自己有没有启动报错。
- `supervisor.log` 用来记录监督逻辑是否进入任务。
- `supervisor_train.out` / `train.log` 用来记录训练进程输出。
- 只有 supervisor 活着还不够，必须看到 `tools/train.py` PID。
- 只有 `tools/train.py` PID 也不够，必须看到它在目标 GPU 上有显存占用。
- 如果缺任意一项，都只能说“已尝试启动”，不能说“训练已经挂起成功”。

更完整的监督脚本写法经验已整理到：

- [docs/监督脚本经验总结.md](/mnt/sda1/feifei/FewShot/docs/监督脚本经验总结.md:1)

### 3. 杀掉“总监督进程”不等于杀掉训练本体

也已经实际踩过：

- 外层链式监督脚本有自己的 session / pgid
- `auto_resume_train.py` 又会再起一层
- `tools/train.py` 往往还有自己独立的进程组

因此：

- `kill -TERM -<outer_pgid>` 只能保证最外层停掉
- 不能假设里面的训练进程一定一起退出

如果要彻底停某个实验，建议同时检查：

```bash
ps -eo pid,pgid,sid,stat,etime,cmd | rg 'auto_resume_train.py|tools/train.py|<exp-name>' | rg -v rg
```

必要时按对应训练进程组再执行：

```bash
kill -TERM -<train_pgid>
```

### 5. `batch_size_val` 和 `batch_size_test` 当前必须固定为 1

这是当前代码约束，不是偏好：

- 监督脚本在每次真正 launch 训练前，都要把：
  - `batch_size_val=1`
  - `batch_size_test=1`
- 这条规则适用于：
  - 初始启动
  - OOM 后降 batch size 重试
  - checkpoint 续训
  - epoch 结束后触发的 rebatch
- 当前 `GFSSemSegTester.one_regis_test()` 明确要求 `test_loader.batch_size == 1`。如果把 `batch_size_test` 跟随 train bs 改成 8/12，会在最终 precise evaluation 阶段直接报错退出。
- 有些实验还可以额外启用 `test_pred_on_cpu=True` 来降低评估显存，但这不改变 test batch 必须为 1 的规则。

换句话说：

- 以后不能再把 `batch_size_val` / `batch_size_test` 跟随 train `batch_size` 自动改成 8/12。
- 如果用户明确要求 eval/test batch > 1，必须先改 evaluator 的 one-scene-per-batch 逻辑并验证通过，不能只改 config。

### 6. 从现在开始，所有监督脚本都遵守同一条恢复规则

这是当前项目的明确约定，后续新写的监督脚本都必须照做：

- 只有检测到是人为 `kill`、外部手动停止，才执行不自动重跑，其他情况像检测到 `OOM` ，或者其他意外情况退出的时候，都要尝试自动重启/ 自动降 batch size 继续跑
- 撞到 `OOM` 马上采用最保守的 train `bs=2` 进行重试，`batch_size_val` / `batch_size_test` 仍保持 1；接着慢慢恢复到 `bs=4`，后续检测到 GPU1 上长时间只有我一个用户的时候，恢复到激进模式即 train `bs=12`
- 激进模式统一就是 train `bs=12`。启动训练前和每个 epoch checkpoint 后，只要判定目标 GPU 空闲且无其他用户进程，就直接把 train bs 目标设为 12，不要再被旧的 `max_bs=8` 计划压住。
- 如果在激进模式的时候检测到gpu1上有其他用户的进程进来，马上降到保守的bs=4，如果撞oom则执行上一条规则
- 被人为停止时，应当保留当前已有的 `train.log`、`supervisor.log` 和最新 checkpoint
- 监督脚本此时只需要把状态写成类似 `failed_killed` / `stopped_by_user`，然后退出
- 如果需要重新挂起训练，默认优先从当前实验目录里最新可用 checkpoint 续训，而不是从头开始；只有在确认 checkpoint 缺失、损坏、或本次任务明确要求从头重跑时，才允许重头训练
- 写监督脚本或重新挂起训练前，默认先检查目标 GPU 是否空闲；如果空闲，就优先采用激进模式再发车，而不是直接按保守 batch size 启动

换句话说：

- `OOM` 是“可以自动兜底恢复”的故障
- “人主动停掉”不是故障，不应擅自续跑

### 7. `exp/` 目录使用规则

这是当前项目的新明确约定：

- 不再使用任何自动归档逻辑。
- `gfs-vl-official/exp/<dataset>/` 和 `gfs-vl-rcpl-incremental-exp/exp/<dataset>/` 下的实验目录保持原样，不要在监督脚本启动时自动移动目录。
- 之前的自动归档会干扰 `resume-from`、`supervisor_state.json` 路径和链式脚本的 checkpoint 传递，所以现在统一回退到最普通的目录结构。
- 共享依赖目录例如 `exp/scannet200/ptv3_bk/` 继续保留原位，不做特殊搬运。

### 8. ScanNet200 baseline 异常偏高时，优先排查 backbone 污染

已经实际踩过一次：本地 baseline reproduction 的中间结果 `45.11 / 68.85 / 38.79 / 49.62` 明显高于原文，后来确认不是方法变强，而是 backbone 权重污染。

污染来源：

- 旧路径：`pretrain_weights/backbone_weights/scannet200/model_best.pth`
- 该文件实际指向 `/mnt/sda1/feifei/PointTransformerV3/PretrainModel/scannet200-semseg-pt-v3m1-0-base/model/model_best.pth`
- checkpoint 内 `module.seg_head.weight` 为 `(200, 64)`，说明 backbone 来自全 200 类监督训练，已经见过 novel 类。

修复原则：

- ScanNet200 official baseline / RCPL paper-comparable rerun 必须使用 `exp/scannet200/ptv3_bk/model/model_best.pth`
- 该文件应来自作者 HuggingFace 官方 `backbone_weights/scannet200/model_best.pth`
- 跑正式结果前必须检查 `seg_head` shape 是 `(12, 64)`
- 之前使用 `(200, 64)` backbone 得到的 ScanNet200 结果只能作为污染历史记录，不能和原文 GFS-VL 直接比较。

### 9. 重新挂起训练时，优先续训而不是从头开始

这是新的明确规则：

- 只要当前实验已经产出可用 checkpoint，重新挂起时默认先检查并使用最新 checkpoint 续训
- 不要因为改 batch size、改监督脚本、改日志目录，就顺手从 epoch 0 重头跑
- 只有三种情况才允许从头开始：
  - 当前没有 checkpoint
  - checkpoint 已损坏或和目标配置明确不兼容
  - 用户明确要求“从头重跑”

推荐动作顺序：

1. 先看当前实验目录里是否已有 `model_last.pth` / `regis*_model_last.pth`
2. 确认对应 `train.log` / `supervisor_state.json` 中已经推进到哪个 regis / epoch
3. 能续训就续训，再根据需要调整新的 batch size / eval batch size
4. 只有确认续训不可行，才新开 from-scratch run

### 10. 挂起训练前，先检查 GPU 是否空闲

这是新的明确规则：

- 新写监督脚本时，挂起训练前默认先检查目标 GPU 的空闲状态
- 如果 GPU 长时间空闲，应优先使用激进 batch size / 更大 chunk 计划启动
- 如果 GPU 不空闲，再退回保守 batch size 计划
- 这个检查应发生在真正启动训练进程之前，而不是等跑起来后再被动调整
- 除非用户明确要求关闭，否则这条规则默认开启

## 当前最新状态（2026-05-09 18:15 左右）

### 当前代码格局

1. `gfs-vl-official/` 现在主要用于：
   - 原文 official baseline reproduction
   - 已有文档整理
   - clean base-only backbone 依赖
   - 通用监督脚本 `scripts/auto_resume_train.py`
2. `gfs-vl-rcpl-incremental-exp/` 是新建的隔离实验副本，当前新的 RCPL 逻辑只在这里实现和验证。
3. 新 incremental RCPL 的核心思路来自 [gfs-vl-official/docs/原因分析.md](/mnt/sda1/feifei/FewShot/gfs-vl-official/docs/原因分析.md:1)：
   - 先复用 baseline `target_calibrate` 得到 `baseline_target`
   - 对 `baseline_target != -1` 的点保留 hard pseudo-label
   - 只对 `baseline_target == -1` 且原始 label 为 unknown 的点构造 RCPL candidate set
   - `candidate_count == 1` 时补 hard label
   - `2 <= candidate_count <= rcpl_k_max` 时使用 partial-label loss
   - 其他点继续 ignore
4. 新实验里 `rcpl_beta_pl` 已降到 `0.3`。
5. 新增诊断日志已经进入新 repo 的 `train.py`，包括：
   - `baseline_pseudo_ratio`
   - `baseline_pseudo_ratio_unknown`
   - `baseline_ignore_ratio`
   - `baseline_ignore_ratio_unknown`
   - `baseline_kept_by_rcpl_ratio`
   - `rcpl_added_singleton_ratio_on_baseline_ignore`
   - `rcpl_added_partial_ratio_on_baseline_ignore`
   - `rcpl_unknown_ignore_ratio`
   - `rcpl_ignore_ratio_on_baseline_ignore`
   - `candidate_precision_proxy`
   - `candidate_size_histogram_*`
   - `candidate_size_histogram_unknown_*`
   - `candidate_size_histogram_baseline_ignore_*`

### 当前正在跑的任务

当前 GPU1 上正在跑的是新隔离 repo 的 ScanNet200 5-shot incremental RCPL `regis1`，不是 official 里的旧 clean RCPL。

- repo：`/mnt/sda1/feifei/FewShot/gfs-vl-rcpl-incremental-exp`
- 实验名：`scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509`
- attempt：`scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509_attempt01_bs8_chunk32768`
- config：`configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1.py`
- GPU：`1`
- train bs：`8`
- eval/test bs：与当前 train bs 同步
- `rcpl_similarity_chunk_size=32768`
- 当前已确认训练 PID：`12892`
- 当前 supervisor PID：`12818`
- 2026-05-09 18:15 左右日志显示已训练到约 `epoch [14/20]`
- GPU1 上该 PID 有显存占用，说明不是假挂起

日志路径：

- [train.log](/mnt/sda1/feifei/FewShot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509_attempt01_bs8_chunk32768/train.log:1)
- [supervisor.log](/mnt/sda1/feifei/FewShot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509/supervisor.log:1)
- [supervisor\_state.json](/mnt/sda1/feifei/FewShot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509/supervisor_state.json:1)

当前日志里的关键信号：

- `baseline_kept_by_rcpl_ratio: 1.0000`，说明新逻辑确实保留了 baseline hard pseudo-label
- `rcpl_added_singleton_ratio_on_baseline_ignore` 和 `rcpl_added_partial_ratio_on_baseline_ignore` 非零但偏小，说明 RCPL 现在只在 baseline ignore 区域补监督
- `candidate_size_histogram_baseline_ignore_*` 已正常输出，可用于判断候选集大小分布

### 等待中的后续任务

official repo 里有一个 baseline resume supervisor 正在等待新 RCPL 成功后自动续跑之前被停掉的 original baseline。

- repo：`/mnt/sda1/feifei/FewShot/gfs-vl-official`
- supervisor PID：`32991`
- 实验名：`scannet200_k5_baseline_original_gpu1_resume_after_newrcpl_20260509`
- 等待上游 state：
  - `/mnt/sda1/feifei/FewShot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509/supervisor_state.json`
- 只有上游状态为 `success` 时才继续 baseline
- baseline config：`configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5.py`
- resume checkpoint：
  - `/mnt/sda1/feifei/FewShot/gfs-vl-official/exp/scannet200/scannet200_k5_baseline_original_gpu1_20260509_attempt01_bs8_chunk32768/model/regis1_model_last.pth`

截至 2026-05-09 18:15，该 checkpoint 仍然存在。现在不再依赖归档路径，后续如果 baseline 没有接上，优先直接检查当前实验目录下的 checkpoint 和 `supervisor_state.json`。

baseline 等待日志：

- `/mnt/sda1/feifei/FewShot/gfs-vl-official/exp/scannet200/scannet200_k5_baseline_original_gpu1_resume_after_newrcpl_20260509/supervisor.log`

### 当前不要误操作的旧任务

旧的 official clean RCPL 链路已经不是当前主线，不要再按它判断当前训练状态：

- `gfs-vl-official/scripts/temp_clean_scannet200_rerun_chain.py`
- `gfs-vl-official/exp/scannet200/scannet200_k5_rcpl_clean_gpu1_seed10_regis1_20260509*`
- `gfs-vl-official/exp/scannet200/scannet200_k5_rcpl_clean_gpu1_remaining_regis2to5_20260509*`

这些旧 RCPL 结果已经被判断为方法设计可能不合适，不能作为当前论文主结果继续推进。当前主线是 `gfs-vl-rcpl-incremental-exp` 里的 incremental RCPL。

### 接手时先跑的状态检查

如果后续 agent 接手，先运行：

```bash
cd /mnt/sda1/feifei/FewShot
ps -u "$USER" -o pid,ppid,pgid,sid,stat,etime,cmd | rg 'rcpl_incremental|baseline_original_gpu1_resume_after_newrcpl|auto_resume_train.py|tools/train.py' | rg -v rg
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits
cat gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509/supervisor_state.json
tail -n 80 gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509/supervisor.log
tail -n 100 gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_beta03_gpu1_regis1_direct_20260509_attempt01_bs8_chunk32768/train.log
tail -n 80 gfs-vl-official/exp/scannet200/scannet200_k5_baseline_original_gpu1_resume_after_newrcpl_20260509/supervisor.log
```

### 当前流程上的人为约定

后续继续接这个项目时，默认按下面的约定执行，除非用户明确改：

1. 当前优先级是先看新 incremental RCPL `regis1` 的结果，再让 official baseline resume 接上。
2. 不要再继续旧 RCPL 5 seeds 链路，除非用户明确要求恢复。
3. official baseline reproduction 必须保持“原文原版”，不要掺入新 RCPL 代码。
4. 新 RCPL 代码只在 `gfs-vl-rcpl-incremental-exp/` 里改，确认有效后再讨论是否迁回 official。
5. 不要随便 kill GPU1 上其他人的进程，只处理本实验自己的 pgid/session。
6. 对于长时间训练任务，不要一直盯着进程刷状态；默认只需要把实验目录、`train.log`、`supervisor/chain` 日志路径告诉用户，让用户自己查看进度，等用户明确反馈“跑完了”或要求继续处理时，再回来整理结果、对比论文或更新文档。
7. 重新挂起训练时，默认先找最新 checkpoint 续训；不要在没有必要时从头开始。
8. 挂起训练前，默认先检查 GPU 是否空闲；如果空闲，就优先按激进模式启动。
9. `batch_size_val` 和 `batch_size_test` 当前必须固定为 `1`；`GFSSemSegTester.one_regis_test()` 仍要求 test loader batch size 为 1。train bs 可以按监督策略切到 12，但 eval/test 不跟随。
10. 监督脚本只能在 OOM 或非人工异常时自动恢复；人工 kill 不自动恢复。
