# Agent 远程开发指南

生成时间：2026-05-19

这份文档面向后续在本地 Codex 中接手 `a800` 远端项目的 agent。当前约定是：本地只作为工作台和文档快照区，真实项目仍在远端服务器上，通过 SSH 操作。

## 1. 快速定位

本地工作台：

```powershell
D:\Ai\a800
```

远端连接：

```powershell
ssh a800
```

远端项目根目录：

```bash
/duqifei/duqifei/fewshot
```

本地文档快照：

```powershell
D:\Ai\a800\fewshot\remote_snapshot
```

注意：远端旧文档里经常出现 `/mnt/sda1/feifei/FewShot`，那是迁移前或旧服务器路径。当前这次开发会话的真实远端根目录是 `/duqifei/duqifei/fewshot`，命令应以这个路径为准。

## 2. 推荐工作方式

常用远程命令模板：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot && <command>"
```

进入子项目时：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && <command>"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-official && <command>"
```

远端目前没有检测到 `rg`，所以远端搜索优先用：

```bash
find . -type f | grep ...
grep -R "pattern" path
```

本地快照可以直接用 `rg` 搜文档：

```powershell
rg "v3U|候选质量|行动路线" D:\Ai\a800\fewshot\remote_snapshot
```

真实代码和实验状态以远端为准。本地 `remote_snapshot` 只是阅读快照，不要把它当成可直接运行的项目副本。

## 3. 项目概览

这是一个 GFS-VL / RCPL research workspace，任务是 generalized few-shot 3D point cloud semantic segmentation。核心数据集是 ScanNet200 和 ScanNet++。

根目录下有两个主要代码副本：

- `gfs-vl-official/`：官方 GFS-VL 代码副本，用于 baseline 复现、官方口径文档、共享 backbone。不要随便把探索性 RCPL 改动合回这里。
- `gfs-vl-rcpl-incremental-exp/`：隔离的 RCPL 增量实验副本。新的 RCPL 方法、诊断统计、训练型 probe 优先在这里实现。

重要共享目录：

- `data/`：数据集目录，体积大，不要全量遍历。
- `pretrain_weights/`：预训练权重目录，不要移动或改名。
- `exp/`、`exp_chains/`、`logs/`：实验输出、链路状态和日志，不要自动清理。
- `scripts/`：根目录下的链式实验脚本和监控工具。

已观察到的软链关系：

- `gfs-vl-rcpl-incremental-exp/data -> ../data`
- `gfs-vl-rcpl-incremental-exp/pretrain_weights -> ../pretrain_weights`

## 4. 当前远端状态

远端仓库是 Git 仓库：

```text
branch: main...origin/main
remote: git@github.com:feifeidu-max/FewShot2.git
```

工作区已经有大量未提交和未跟踪内容。已看到的修改包括：

```text
CLAUDE.md
gfs-vl-official/pointcept/engines/train.py
gfs-vl-official/pointcept/models/PLA/pcseg/config.py
gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
gfs-vl-rcpl-incremental-exp/scripts/auto_resume_train.py
```

还有大量未跟踪的实验文档、配置、日志和链路脚本。后续开发必须默认这些都是用户已有工作，不要 `git reset`，不要清理 untracked，不要移动 `exp/`、`logs/`、`exp_chains/`。

## 5. 环境与低成本验证

远端已确认：

```text
python:  /usr/bin/python
python3: /usr/bin/python3
```

已通过的无 GPU 语法检查：

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-official
python3 -m py_compile pointcept/engines/train.py pointcept/engines/hooks/evaluator.py

cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
python3 -m py_compile pointcept/engines/train.py scripts/auto_resume_train.py
```

旧文档中的 conda 环境名是 `pointcept`。如需训练或跑依赖 CUDA 的逻辑，优先确认环境：

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果该路径在当前服务器不存在，需要先在远端确认实际 conda 路径，不要盲目改脚本。

## 6. 关键工程规则

优先遵守：

- 修改前先看远端 `git status --short --branch`。
- 不覆盖用户已有改动，不清理未跟踪文件。
- 不遍历大目录：`data/`、`pretrain_weights/`、`.git/`、`exp/`、`logs/`。
- 新 RCPL 实验优先落在 `gfs-vl-rcpl-incremental-exp/`。
- 官方复现、paper baseline 和公共文档可以参考 `gfs-vl-official/`，但不要把实验性改动误写回 official。
- 代码检查先跑 `python3 -m py_compile`，训练前再看 GPU 和日志。
- `batch_size_val` / `batch_size_test` 必须保持 1，不能跟着训练 batch size 变。

训练启动必须做两段式验证。不能只相信后台命令返回的 PID。

```bash
ps -eo pid,ppid,pgid,sid,stat,etime,cmd | grep -E 'auto_resume_train.py|tools/train.py' | grep -v grep
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits
```

只有训练进程活着且在 `nvidia-smi` 中有显存占用，才能说训练真的跑起来了。

后台写日志前必须确保目录存在：

```bash
mkdir -p <log_dir>
setsid python <script.py> >> <log_dir>/<launcher>.out 2>&1 < /dev/null &
```

## 7. 实验统一口径

最近原因分析和行动路线固定使用这套口径：

```text
以后本地实验默认 baseline 主依据使用 Route32 clean bs12 full5 复跑结果。
论文原文 GFS-VL paper 指标仍可作为论文背景/外部参考，但不再作为本地实验首要 baseline。

Route32 baseline source:
remote root = /duqifei/duqifei/fewshot
k1 summary = logs/route32_k1_gfsvl_baseline_full5/summary_route32_k1_gfsvl_baseline_full5_gpu45_20260602_run1.txt
k5 summary = logs/route32_k5_gfsvl_baseline_full5/summary_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1.txt
done markers = 0 / 0
config = configs/{dataset}/semseg-pt-v3m1-0-gfsregistrain_k{1,5}.py
batch_size = 12
rcpl_similarity_chunk_size = 32768

Route32 local GFS-VL baseline full5:
1-shot ScanNet200: mIoU/Base/Novel/HM = 0.3644/0.6843/0.2791/0.3965
1-shot ScanNet++ : mIoU/Base/Novel/HM = 0.3590/0.6157/0.1879/0.2878
5-shot ScanNet200: mIoU/Base/Novel/HM = 0.3864/0.6765/0.3091/0.4242
5-shot ScanNet++ : mIoU/Base/Novel/HM = 0.3657/0.6067/0.2050/0.3063

Paper GFS-VL reference:
5-shot ScanNet200 paper: mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
5-shot ScanNet++ paper:  mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182

OOM 也不降 bs，不改 chunk
先 regis1，双数据集同方法验证
评价优先 HM，其次 Novel
允许 Base 适度 trade-off，但 HM 不能低于 Route32 local baseline
```

禁用数据口径：

```text
不要再使用早期本机/服务器复跑的 baseline_original full5 记录作为 baseline。
这批数值是在错误 batch size / 非原文一致 bs 口径下得到的错误数据，必须视为 invalid。

错误数据包括：
ScanNet200 baseline_original full5 avg = 0.3931/0.6790/0.3169/0.4320/0.5485/0.8125
ScanNet++  baseline_original full5 avg = 0.3876/0.6219/0.2315/0.3372/0.4923/0.8264

以后和 GFS-VL baseline 对比时，默认使用 Route32 clean bs12 full5 复跑指标；
若要替换这套本地 baseline，必须重新按原文 batch_size=12 和当前统一流程跑完整 full5，并更新本节来源和数值。
```

ScanNet200 clean backbone 必须保持 base-only。关键检查是 `module.seg_head.weight` 形状应为 `(12, 64)`，不是 `(200, 64)`。后者是全 200 类监督 checkpoint，会污染 few-shot / RCPL 对比。

## 8. 最近文档结论

我重点读了这些文档：

```text
gfs-vl-official/docs/行动路线4（可复现性约束下的候选质量主线与v3Q计划）.md
gfs-vl-official/docs/原因分析35（CQG-v3O八方法结果复盘与v3P确认计划）.md
gfs-vl-official/docs/原因分析36（CQG-v3P-M03复跑失败分析与M04确认计划）.md
gfs-vl-official/docs/原因分析37（v3Q统计复盘与v3R候选稳定性计划）.md
gfs-vl-official/docs/原因分析38（v3R候选稳定性统计与v3S一致性门控计划）.md
gfs-vl-official/docs/原因分析39（v3S一致性门控失败复盘与v3T分桶统计计划）.md
gfs-vl-official/docs/原因分析40（v3T分桶统计复盘与v3U静态partial软保留计划）.md
gfs-vl-official/docs/原因分析41（v3U静态partial软保留结果复盘与repeat确认计划）.md
gfs-vl-official/docs/原因分析42（v3O-v3U阶段总结与十方向方法规划）.md
```

当前最重要的结论：

1. `v3J base-singleton-guard` 是目前最可靠的稳定主线。它两次 regis1 在 ScanNet200 和 ScanNet++ 上都超过官方 baseline，机制也最干净。
2. `M03/M04` 的 first 高点不能作为强结论。exact repeat 后，ScanNet++ Novel/HM 明显掉，说明 prob/margin 阈值扫参容易追到单次随机高点。
3. `v3S static-singleton hard gate` 不通用。它在 ScanNet200 很强，但 ScanNet++ 崩塌，说明把 static 不支持直接变成 hard block 太激进。
4. `v3T logging-only` 把问题拆成 static-empty 和 static-partial 两个桶。static-empty 跨数据集差异大，不适合作为通用恢复桶；static-partial 更稳定。
5. `v3U static-partial soft-retain first` 有价值，双数据集 HM/Novel 都过 paper，但 repeat 评估阶段 BrokenPipe，没有形成可引用官方指标，所以不能升级为主线。
6. 下一阶段的主问题不是继续调 `prob/margin`，而是提高 candidate 的稳定性和质量。

一句话版本：

```text
v3J 是当前稳定底座；v3U first 是 soft evidence 有效的线索；下一步要解决 candidate repeat 稳定性，而不是继续扫阈值。
```

## 9. 下一阶段优先方向

原因分析42 给出十个方向，首轮最推荐三个：

```text
D01 / v3V candidate-EMA-cache
目标：用 EMA / 历史 prototype cache 降低 online dynamic candidate 抖动。

D03 / v3X static-partial adaptive-retain
目标：保留 v3U static-partial 正向证据，但把固定 0.35 权重改成 evidence-adaptive，减少 ScanNet++ Base 大跌风险。

D06 / v3AA candidate-persistence logging-only
目标：先统计 candidate 跨 epoch 稳定性，再决定是否让持久 candidate 进入更强监督。
```

严格停止规则：

- 任一方法 ScanNet++ HM 低于 paper 0.3182，立即停止该方向。
- 只涨 Base、不涨 Novel/HM，不作为主线。
- first 高点不能进 full5，必须 exact repeat。
- repeat 只要一个数据集低于 paper，该方法降级为上限参考。
- 不再把 prob/margin 单点组合命名为新方法。
- 不做数据集专属类特化。
- 训练继续固定 bs=12、chunk=32768。

## 10. 代码入口

训练入口：

```text
gfs-vl-official/tools/train.py
gfs-vl-rcpl-incremental-exp/tools/train.py
```

训练核心逻辑：

```text
gfs-vl-official/pointcept/engines/train.py
gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
```

自动恢复脚本：

```text
gfs-vl-official/scripts/auto_resume_train.py
gfs-vl-rcpl-incremental-exp/scripts/auto_resume_train.py
```

配置目录：

```text
gfs-vl-official/configs/scannet200/
gfs-vl-official/configs/scannetpp/
gfs-vl-rcpl-incremental-exp/configs/scannet200/
gfs-vl-rcpl-incremental-exp/configs/scannetpp/
```

根目录链路脚本：

```text
scripts/run_cqg_v3*_chain.py
scripts/chain_status.py
scripts/watch_progress.py
```

最近 v3T/v3U 相关改动集中在：

```text
gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3t_singleton_bucket_logging.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3t_singleton_bucket_logging.py
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain.py
scripts/run_cqg_v3t_singleton_bucket_logging_chain.py
scripts/run_cqg_v3u_static_partial_soft_retain_chain.py
scripts/run_cqg_v3u_static_partial_soft_retain_repeat_chain.py
```

## 11. 常用检查命令

远端 Git 状态：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot && git status --short --branch | sed -n '1,120p'"
```

远端顶层结构：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot && ls -la | sed -n '1,120p'"
```

语法检查：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && python3 -m py_compile pointcept/engines/train.py scripts/auto_resume_train.py"
```

链路状态：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot && python3 scripts/chain_status.py --watch"
```

进程检查：

```powershell
ssh a800 "ps -eo pid,ppid,pgid,sid,stat,etime,cmd | grep -E 'auto_resume_train.py|tools/train.py' | grep -v grep"
```

GPU 检查：

```powershell
ssh a800 "nvidia-smi"
```

## 12. PowerShell 踩坑记录

这次在 Windows PowerShell 下已经实际踩过几类坑，后续默认避开：

### 12.1 SSH 多层引号和正则括号很容易炸

PowerShell 外层引号、SSH 远端 shell、`grep -E`/`find` 的括号会互相干扰。下面这种写法很容易报：

```text
syntax error near unexpected token `('
unexpected EOF while looking for matching `"`
```

高风险写法：

```powershell
ssh a800 'cd ... && find . | grep -E (foo|bar)'
ssh a800 "cd ... && printf 'PWD=%s\n' "$PWD""
```

更稳的做法：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot; find . -type f | grep -e 'foo' -e 'bar'"
ssh a800 "cd /duqifei/duqifei/fewshot; pwd; ls -la | sed -n '1,80p'"
```

规则：

- PowerShell 外层优先用双引号。
- 远端能不用正则分组 `(...)` 就不用，优先改成多个 `grep -e`。
- 能拆成两条简单命令就不要写成一条复杂引号体操。
- 避免在一条 SSH 命令里同时混用 `"$var"`、单引号和 shell 格式串。

### 12.2 中文路径和 Windows 通配符不要直接喂给 `rg`

在 Windows 上直接写：

```powershell
rg ... D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\docs\原因分析42* D:\Ai\a800\fewshot\...\行动路线*.md
```

容易报：

```text
文件名、目录名或卷标语法不正确。 (os error 123)
```

更稳的做法：

```powershell
cd D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\docs
rg "结论|下一步" --glob "原因分析4[0-2]*.md" --glob "行动路线*.md" .
```

规则：

- 带中文文件名时，优先先 `cd` 到目标目录，再用 `--glob`。
- 少直接把带 `*` 的完整 Windows 绝对路径传给 `rg`。

### 12.3 PowerShell 默认输出编码会把中文读成乱码

本地文件内容本身没坏，但如果不先切 UTF-8，终端里容易看到乱码。

推荐先执行：

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
Get-Content -LiteralPath D:\Ai\a800\agent.md -Encoding UTF8
```

规则：

- 读中文 `md`、日志、路径清单前，先把 `OutputEncoding` 设成 UTF-8。
- `Get-Content` 尽量显式加 `-Encoding UTF8`。

### 12.4 二进制管道跨 PowerShell 很脆，`tar | tar` 不稳

这次尝试过：

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot && tar -czf - ..." | tar -xzf - -C D:\Ai\a800\fewshot\remote_snapshot
```

本地解包报了：

```text
tar.exe: Error opening archive: Unrecognized archive format
```

推测是 PowerShell 管道里的二进制流被处理坏了。更稳的做法是直接 `scp`：

```powershell
scp -r a800:/duqifei/duqifei/fewshot/gfs-vl-official/docs D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\
```

规则：

- 在 Windows PowerShell 下，跨 SSH 传目录或文档快照，优先 `scp`。
- 不要默认相信 `ssh "tar -czf -" | tar -xzf -` 这种 Unix 惯性写法。

### 12.5 远端命令超时不一定是永久失败

这次有一次 `ssh a800` 子命令返回过：

```text
ssh: connect to host 10.32.139.155 port 8222: Connection timed out
```

但紧接着重试其他命令又成功了，说明更像瞬时网络波动，不是配置失效。

规则：

- 单次超时先重试，不要立刻改 SSH 配置。
- 如果 `ssh a800 "pwd"` 能通，就优先按网络抖动处理。

### 12.6 PowerShell 双引号会提前展开远端 `$变量`

如果外层用 PowerShell 双引号，里面的 `$f`、`$PWD`、`$!` 可能在本地先被 PowerShell 吃掉，远端收到的命令就变形。典型后果是 `sed`/`grep` 等命令莫名等待 stdin，或者 `echo $!` 打不出远端后台 PID。

高风险写法：

```powershell
ssh a800 "cd ...; for f in ...; do echo $f; done"
ssh a800 "cd ...; nohup bash run.sh > log 2>&1 & echo pid=$!"
```

更稳的做法：

```powershell
ssh a800 'cd ...; for f in ...; do echo $f; done'
ssh a800 'cd ...; nohup bash run.sh > log 2>&1 & printf "pid=%s\n" "$!"'
```

规则：

- 远端命令需要保留 `$变量` 时，PowerShell 外层优先用单引号。
- 如果必须用双引号，远端 `$` 要用反引号转义成 `` `$ ``。
- 复杂状态解析尽量不要塞进一条 `python -c "..."`，直接 `sed -n` 看 JSON 更稳。

### 12.7 `&& ... &` 后台优先级会让 `cd` 只在子 shell 里生效

这次启动队列时写过类似：

```bash
cd /repo && mkdir -p logs && nohup bash run_a.sh > logs/a.out 2>&1 & echo pid=$! && nohup bash run_b.sh > logs/b.out 2>&1 &
```

结果第二个 `nohup` 没在 `/repo` 下执行，报了 `logs/...: No such file or directory`。原因是 `&` 把前面的 AND-list 放进后台了，后面的命令回到了原 shell/原目录。

更稳的做法：

```bash
cd /repo; mkdir -p logs
nohup bash run_a.sh > logs/a.out 2>&1 &
printf "pid_a=%s\n" "$!"
nohup bash run_b.sh > logs/b.out 2>&1 &
printf "pid_b=%s\n" "$!"
```

规则：

- 启动多个后台任务时，用分号分步写，或者写成脚本后再执行。
- 不要把多个 `nohup ... & echo $! && nohup ... &` 塞进一条 SSH 命令。
- 启动后必须二次核验 `ps`、`nvidia-smi`、队列日志和 `supervisor_state.json`。

### 12.8 远端 `grep/pgrep` 正则里的 `|` 在嵌套命令里很容易被拆成管道

这次又踩了一次类似坑：

```powershell
ssh a800 'pgrep -af "run_priority...|v3ac..."'
```

远端实际执行时，`|` 被 shell 当成管道，导致：

```text
pgrep: only one pattern can be provided
bash: line 1: v3a[c]_...: command not found
```

规则：

- 状态检查优先用多条简单命令，不用 `a|b|c` 这种复合正则。
- 能用 `grep -F` 就用 `grep -F`，需要多个关键词时分两条跑。
- 停实验时优先用唯一 exp_name 的 `pgrep -f "完整实验名"`，不要在同一个 pattern 里拼多个方向。
- 复杂启动/停止逻辑写成远端脚本，再 `bash -n` 校验，不要在 PowerShell 里拼长命令。

## 13. 接手时的阅读顺序

如果后续 agent 只剩很少时间，按这个顺序读：

1. 本文档。
2. `D:\Ai\a800\fewshot\remote_snapshot\CLAUDE.md`
3. `D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\docs\原因分析42（v3O-v3U阶段总结与十方向方法规划）.md`
4. `D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\docs\行动路线4（可复现性约束下的候选质量主线与v3Q计划）.md`
5. 真实远端的 `gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py`

如果要继续实验设计，优先从 D01、D03、D06 里选，不要回到 M03/M04/M05 的阈值扫参线。

## 14. 2026-05-20 当前单点实验状态

用户明确要求不要再开一批实验，专注把一个做好。因此已废弃 E08 / `v3ac_region_weak_prior_only`，并只挂起一个方法的双数据集 exact repeat：

```text
方法：v3AB prototype_fusion_candidate
ScanNet++：GPU6
ScanNet200：GPU7
tag：v3ab_rerun1_20260520
batch_size：12
rcpl_similarity_chunk_size：32768
```

远端脚本：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/run_single_v3ab_repeat_20260520.sh
```

结果分析文档：

```text
D:\Ai\a800\原因分析43（七方向结果复盘与v3AB单点repeat计划）.md
```

结论口径：

- 前七个方法里，v3AB 是唯一在 ScanNet++ 上 mIoU/Base/Novel/HM 全过 paper 的方法。
- ScanNet200 上 v3Z HM 略高，但 v3Z 的 ScanNet++ HM 低于 paper，不能作为主线。
- 当前不做 v3AB+v3Z 组合，避免混淆机制；先确认 v3AB first 高点能否 repeat。

## 15. 2026-05-20 v3AB repeat 结果与后续写作格式

用户明确要求：当前已有文档不用改，以后的原因分析都按照 `D:\Ai\a800\fewshot\remote_snapshot\gfs-vl-official\docs\原因分析42（v3O-v3U阶段总结与十方向方法规划）.md` 的格式写。

后续原因分析固定结构：

```text
标题
生成时间
本文承接
统一口径继续固定
1. 本轮/今日方法探究历程
2. 关键结果总览
3. 为什么有的方法高/低，分小节解释机制
4. 当前主线判断
5. 下一步行动/实验计划
6. 成功失败判据
7. 已挂起实验与日志路径
一句话结论
```

v3AB exact repeat 已完成，但失败：

```text
ScanNet200 v3AB rerun: 0.3872/0.6796/0.3093/0.4251
ScanNet++  v3AB rerun: 0.3574/0.6092/0.1895/0.2891
```

结论：

- v3AB first 只能作为上限信号，不能接班 v3J。
- 当前主线退回 v3J / v3AE 方差控制。
- 已写新文档：`D:\Ai\a800\原因分析45（v3AB复跑失败复盘与v3AE方差控制计划）.md`

当前挂起的新单点实验：

```text
方法：v3AE repeat_variance_control
ScanNet++：GPU6
ScanNet200：GPU7
tag：v3ae_variance_control_20260520
脚本：/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/run_single_v3ae_variance_control_20260520.sh
```

## 16. 2026-06-02 GPU 负载确认坑位记录

本次 route41 / route42 的现象：GPU7 长时间空载、GPU6 显存较低。核查后确认这两轮是 `tools/test.py` eval-only，不是训练；eval-only 显存本来明显低于训练。route41/42 启动初期都曾看到 GPU6/7 同时有负载，后续 GPU7 空载的直接原因是 ScanNet++ eval 很快完成，ScanNet200 eval 场景更多、更慢，只剩 GPU6 跑尾部任务。

但等待逻辑存在真实缺陷：以前只要看到一次低阈值 GPU 活动就进入阻塞等待，且没有把 `tools/train.py` / `tools/test.py` 的 PID 精确映射到 GPU index，也没有区分 train 与 eval-only 的期望显存。因此以后启动实验必须执行三重确认：

- 先确认任务 PID：`ps -eo pid,ppid,stat,cmd` 中必须能看到本轮 tag 对应的 `tools/train.py` 或 `tools/test.py`。
- 再确认 GPU 映射：用 `nvidia-smi --query-gpu=index,uuid,...` 加 `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory` 或 `nvidia-smi pmon -c 1 -i 6,7`，证明本轮 PID 真在 GPU6/7 上。
- 再确认日志推进：对应 `.train.out` / `.eval.out` 文件正在增长，且出现训练 epoch 或 test scene 进度。

进入阻塞等待的新规则：

- training：必须看到对应 GPU 连续 2 次采样满足较强负载，例如显存大于 8GB 或 util 大于 20%，并确认 batch_size=12。
- eval-only：必须明说是 eval-only，接受较低显存，但仍要看到每个已启动任务至少一次 PID-GPU 映射和 test scene 进度。
- 两 GPU 并行波次中，如果某张卡变空，必须先判断该卡任务是否已经写出 `Eval result: Final` / done 状态；否则不能把它当作正常等待。
- OOM 检测必须扫描本轮 train/eval/supervisor 日志，一旦出现 `CUDA out of memory`、`torch.OutOfMemoryError`、`CUBLAS_STATUS_ALLOC_FAILED` 等，立即退出等待并重调度，不能降低 batch size。
