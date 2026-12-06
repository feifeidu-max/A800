# 后续文件保存与归档指南

日期：2026-05-07
适用目录：`/mnt/sda1/feifei/FewShot/gfs-vl-official`

## 1. 先明确保存对象

当前真正有 Git 历史、适合做代码存档的是：

```text
/mnt/sda1/feifei/FewShot/gfs-vl-official
```

外层目录：

```text
/mnt/sda1/feifei/FewShot
```

主要放数据、下载包、笔记和多个项目目录，不建议直接把整个外层目录一次性提交。

## 2. 推荐保存原则

应该提交到 Git 的内容：

1. 代码改动：`pointcept/`、`tools/`、`scripts/` 等。
2. 配置文件：`configs/scannet200/`、`configs/scannetpp/` 等。
3. 实验说明文档：`*.md`，例如阶段报告、行动指南、结果分析。
4. 小型脚本：用于统计结果、解析日志、生成表格的脚本。
5. `.gitignore` 这类仓库管理文件。

不建议提交到 Git 的内容：

1. 数据集：`data/`。
2. 预训练权重：`pretrain_weights/`、`weights/`。
3. 实验输出：`exp/`。
4. 大 checkpoint：`*.pth`、`*.pt`。
5. 下载压缩包：`downloads/`。
6. 临时日志和输出：`*.out`、`log/`、`outputs/`。

当前仓库 `.gitignore` 已经忽略：

```text
exp
weights
data
pretrain_weights
log
outputs/
**/*.out
```

## 3. 每次保存前的检查流程

进入仓库：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
```

查看改动：

```bash
git status --short
```

查看具体差异：

```bash
git diff
```

如果有新文件，先确认是不是应该提交：

```bash
git status --short
```

常见判断：

| 文件类型 | 是否提交 | 说明 |
|---|---|---|
| `*.py` | 是 | 代码改动需要保存 |
| `configs/**/*.py` | 是 | 实验配置需要保存 |
| `*.md` | 是 | 实验记录和计划需要保存 |
| `.gitignore` | 是 | 仓库规则需要保存 |
| `exp/**` | 否 | 实验输出太大，靠报告记录路径 |
| `data/**` | 否 | 数据集不进 Git |
| `pretrain_weights/**` | 否 | 权重不进 Git |
| `*.pth` | 否 | checkpoint 不进 Git |

## 4. 标准保存命令

如果只保存代码、配置和文档，可以手动指定文件：

```bash
git add pointcept configs tools scripts *.md .gitignore
git commit -m "Update RCPL experiment code and reports"
```

如果只保存某个新文档：

```bash
git add CURRENT_EXPERIMENT_STAGE_REPORT.md
git commit -m "Archive current experiment stage report"
```

如果保存某次配置改动：

```bash
git add configs/scannet200/配置文件名.py
git commit -m "Add ScanNet200 RCPL experiment config"
```

不建议直接使用：

```bash
git add .
```

除非已经确认 `git status --short` 中没有数据、权重、下载包或实验输出。

## 5. 推荐 commit message 写法

建议用英文短句，方便之后检索：

```text
Archive current experiment stage report
Add ScanNet++ RCPL smoke config
Update RCPL trainer diagnostics
Fix backbone loader shape mismatch
Document ScanNet200 bs6 experiment status
```

如果是阶段存档，可以统一使用：

```text
Archive <阶段名> experiment state
```

例如：

```bash
git commit -m "Archive ScanNet200 bs6 experiment state"
```

## 6. 打 tag 做回滚点

重要阶段建议 commit 后加 tag。

查看最近提交：

```bash
git log --oneline -5
```

给当前提交打 tag：

```bash
git tag archive-阶段名-日期
```

示例：

```bash
git tag archive-scannet200-bs6-20260507
```

查看已有 tag：

```bash
git tag --list 'archive-*'
```

后续如果想回看某个存档点：

```bash
git show archive-scannet200-bs6-20260507
```

如果只是临时查看旧版本，不要随便重置仓库，可以用：

```bash
git checkout archive-scannet200-bs6-20260507
```

看完后回到主分支：

```bash
git checkout main
```

## 7. 实验结果应该怎么保存

实验输出目录例如：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1
```

这些目录不进 Git。推荐做法是把关键信息写进 md 报告：

1. 实验目录。
2. 启动命令。
3. 使用 GPU。
4. batch size、epoch、配置文件名。
5. checkpoint 路径。
6. 最终指标表格。
7. 是否 OOM 或中断。
8. 和 baseline 的对比结论。

报告文件建议命名：

```text
SCANNET200_STAGE_REPORT.md
CURRENT_EXPERIMENT_STAGE_REPORT.md
SCANNETPP_SMOKE_REPORT.md
EXPERIMENT_RESULT_SUMMARY_20260507.md
```

写完报告后再提交报告文件。

## 8. checkpoint 和大文件怎么存

checkpoint 不建议放 Git。推荐保留在 `exp/` 下，并在 md 里记录路径。

例如：

```text
checkpoint:
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

如果某个 checkpoint 很重要，可以另外复制到一个专门的本地归档目录，例如：

```text
/mnt/sda1/feifei/FewShot/checkpoint_archive/
```

建议目录命名带上数据集、方法、shot、regis、日期：

```text
checkpoint_archive/scannet200_rcpl_k5_regis1_bs6_20260507/
```

同时保存一个说明文件：

```text
README.md
```

里面写：

1. 来源实验目录。
2. 对应 commit hash。
3. 对应 tag。
4. 最终指标。
5. 训练命令。

## 9. 一个完整保存模板

每次重要实验结束后，可以按下面顺序执行：

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official

git status --short
git diff

git add pointcept configs tools scripts *.md .gitignore
git status --short

git commit -m "Archive ScanNet200 RCPL experiment state"
git tag archive-scannet200-rcpl-20260507

git log --oneline -3
git tag --list 'archive-*'
```

如果只新增了报告：

```bash
git add 实验报告.md
git commit -m "Archive experiment report"
git tag archive-report-20260507
```

## 10. 当前已有存档点

当前仓库已有重要提交：

```text
58ee997 Archive RCPL ScanNet200 experiment state
fb6b57a Archive current experiment stage report
```

当前已有 tag：

```text
archive-rcpl-scannet200-20260507
archive-current-stage-20260507
```

## 11. 最简单的日常保存口诀

1. 先 `git status --short`。
2. 只 `git add` 代码、配置和 md。
3. 不提交 `data`、`pretrain_weights`、`exp`、`*.pth`。
4. 重要节点 commit 后打 tag。
5. 大实验结果写进 md，checkpoint 路径写清楚即可。
