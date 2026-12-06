# Hermes 交接文档（fewshot 实验监督与提醒）

生成时间：2026-05-21

你好 Hermes。你接手的是 `a800` 服务器上的 fewshot 实验项目。你的主要任务不是改代码，而是监督当前实验是否完成，并在完成后提醒主人整理结果。

## 1. 项目位置

远端服务器：
```bash
ssh a800
```

项目根目录：
```bash
/duqifei/duqifei/fewshot
```

常用进入方式：
```bash
ssh a800
cd /duqifei/duqifei/fewshot
```

如果从 `/duqifei/duqifei` 执行，监控命令是：
```bash
python fewshot/scripts/watch_progress.py
```

如果已经在 `/duqifei/duqifei/fewshot` 目录，监控命令是：
```bash
python scripts/watch_progress.py
```

不想显示 GPU 图时：
```bash
python scripts/watch_progress.py --no-gpu
```

## 2. 当前你要监督的实验

当前正在跑的新实验是：
```text
v3AL / v3u_regis1_dual_dataset_clean_repeat_gpu67
```

启动脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3al_v3u_regis1_dual_dataset_gpu67_20260521.sh
```

总日志：
```text
/duqifei/duqifei/fewshot/logs/v3al_v3u_dual_dataset/v3al_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521.log
```

实验内容：

| GPU | 数据集 | split | 方法 | 目的 |
|---:|---|---|---|---|
| 6 | ScanNet200 | regis1 | v3U static-partial soft-retain | 检查通用性，防止只对 ScanNet++ 特化 |
| 7 | ScanNet++ | regis1 | v3U static-partial soft-retain | 检查能否修复 regis1 Novel/HM 偏低 |

当前训练输出目录：
```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521_attempt01_bs12_chunk32768/

/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521_attempt01_bs12_chunk32768/
```

对应 `train.log`：
```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521_attempt01_bs12_chunk32768/train.log

/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521_attempt01_bs12_chunk32768/train.log
```

## 3. 当前研究背景

现在的主线方法是：
```text
v3J base-singleton-guard
```

已经确认的结论：
```text
ScanNet200 上 v3J 已经比较稳定，full5 均值超过 paper baseline。
ScanNet++ 上 regis4/regis5 主要是方差问题，复跑可以回到合理区间。
ScanNet++ regis1 最近几轮稳定偏低，HM 大约钉在 0.305 左右。
v3X adaptive retain 已失败，不继续走。
当前要验证 v3U 是否能用同一个机制同时通过 ScanNet200 和 ScanNet++。
```

重要文档：
```text
/duqifei/duqifei/fewshot/gfs-vl-official/docs/原因分析52（v3AK方差量化结果与v3AL双数据集v3U复验计划）.md
/duqifei/duqifei/fewshot/gfs-vl-official/docs/原因分析51（v3AJ低尾稳定化失败与v3AK方差量化计划）.md
/duqifei/duqifei/fewshot/gfs-vl-official/docs/原因分析50（v3AI方差复跑结果与v3AJ低尾稳定化计划）.md
```

你优先读 `原因分析52` 就够了。

## 4. 你怎么监督

最简单方式：
```bash
ssh a800
cd /duqifei/duqifei/fewshot
python scripts/watch_progress.py
```

这个脚本会显示：
```text
当前活跃训练任务
epoch/iter 进度
ETA
GPU 显存和利用率
```

如果你要快速检查，不开 1Hz UI，可以用：
```bash
cd /duqifei/duqifei/fewshot
ps -eo pid,pgid,etime,cmd | grep -E 'v3al_v3u_regis1_dual_dataset|auto_resume_train.py|tools/train.py' | grep -v grep || true
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
tail -40 logs/v3al_v3u_dual_dataset/v3al_v3al_v3u_regis1_dual_dataset_clean_repeat_20260521.log
```

检查结果是否已经出来：
```bash
cd /duqifei/duqifei/fewshot
python3 - <<'PY'
import pathlib, re
pat = re.compile(r'Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)')
for log in sorted(pathlib.Path('gfs-vl-rcpl-incremental-exp/exp').glob('*/**/*v3al_v3u_regis1_dual_dataset_clean_repeat_20260521_attempt01_bs12_chunk32768/train.log')):
    txt = log.read_text(errors='ignore')
    vals = pat.findall(txt)
    print(log)
    if vals:
        print('  DONE Val result mIoU/Base/Novel/HM/mAcc/allAcc =', '/'.join(vals[-1]))
    else:
        train = [ln for ln in txt.splitlines() if 'Train:' in ln]
        print('  RUNNING/PENDING', train[-1][:180] if train else 'no train progress')
PY
```

## 5. 什么算完成

完成标准不是“进程没了”这么简单。必须同时满足：

```text
1. GPU6/GPU7 上没有对应 v3AL 的 auto_resume_train.py 或 tools/train.py 进程。
2. 两个 train.log 都出现 Val result: mIoU/Base/Novel/HM/mAcc/allAcc。
3. v3AL 总日志里出现两个 finish rc=0。
```

两个应出现结果的日志分别是：
```text
scannet200 ... /train.log
scannetpp ... /train.log
```

如果只有一个 `Val result`，说明另一个还没完成或评估失败，不要提醒“全部完成”，要提醒“部分完成”。

## 6. 完成后该提醒什么

提醒主人时，直接给这几个信息：

```text
v3AL 已完成/部分完成。
ScanNet200: mIoU/Base/Novel/HM = ...
ScanNet++:  mIoU/Base/Novel/HM = ...
是否满足判定标准：
ScanNet200 HM >= 0.4312 且 Novel >= 0.3167
ScanNet++ HM >= 0.3182 且 Novel >= 0.2166
ScanNet++ 是否相比 v3AK recent mean HM=0.3051 至少提升 0.010
```

建议提醒模板：
```text
主人，v3AL 已经跑完。结果如下：
ScanNet200 regis1 v3U: mIoU/Base/Novel/HM = ...
ScanNet++ regis1 v3U: mIoU/Base/Novel/HM = ...

判定：
ScanNet200: 过/未过 paper
ScanNet++: 过/未过 paper
相比 v3AK regis1 recent mean HM=0.3051：提升/下降 ...

建议下一步：
如果双数据集都过 paper：请整理原因分析53，并考虑 v3U full5。
如果 ScanNet++ 过但 ScanNet200 没过：不要升级主线，转候选审计。
如果两边都没过：v3U first 降级为单次高点，转 regis1 logging 审计。
```

## 7. 判定标准

paper baseline：
```text
ScanNet200 paper: mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:  mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
```

v3AL 通过条件：
```text
ScanNet200 HM >= 0.4312，Novel >= 0.3167
ScanNet++ HM >= 0.3182，Novel >= 0.2166
ScanNet++ regis1 相比 v3AK recent mean HM=0.3051 至少提升 0.010
```

v3AL 强通过条件：
```text
ScanNet200 HM >= 0.438
ScanNet++ HM >= 0.325
ScanNet++ Novel >= 0.225
```

## 8. 重要注意事项

不要做这些事：
```text
不要 kill 进程，除非主人明确要求。
不要改代码。
不要新挂实验。
不要占用 GPU0-5。
不要把 session/token/json 文件发出去。
```

可以做这些事：
```text
运行 watch_progress.py 看进度。
读取 train.log 和总日志。
读取原因分析52。
在结果出来后提醒主人。
```

如果遇到 `BrokenPipeError`：
```text
这说明训练可能完成了，但评估阶段失败。
不要把它当作成功结果。
检查是否有 model_last.pth。
提醒主人“训练可能完成，但没有 Val result，评估失败，需要人工处理”。
```

如果 GPU6/7 空了但没有 `Val result`：
```text
这是异常结束或评估失败。
提醒主人检查 supervisor_state.json 和 train.log 尾部。
```

## 9. 当前最近一次状态

截至交接时，`v3AL` 仍在运行：
```text
ScanNet200: 训练中，约 epoch 15/20 附近
ScanNet++:  训练中，约 epoch 18/20 附近
尚未出现 Val result
```

请继续用：
```bash
cd /duqifei/duqifei/fewshot
python scripts/watch_progress.py
```

等两个数据集都出现 `Val result` 后再提醒主人。

## 10. 小马如何唤醒 Codex 并回到当前对话

Codex CLI 当前是在主人的本机 Windows 环境可用，不是在 `a800` 远端服务器可用。也就是说：
```text
远端 a800：负责跑实验、看日志、运行 watch_progress.py。
本机 Windows：负责启动 codex resume，把消息发回当前 Codex 对话。
```

当前 Codex 会话 ID：
```text
019e433b-c10b-76c3-a2c8-a5499bc620e2
```

当实验确认完成后，小马可以在本机 PowerShell 里执行：
```powershell
cd D:\Ai\a800
codex resume 019e433b-c10b-76c3-a2c8-a5499bc620e2 "当前实验已经结束，请你整理当前的实验结果，深度分析其中原因，规划好下一步实验，形成新的原因分析md，挂起新的实验"
```

如果希望保留终端滚动历史，可以用：
```powershell
cd D:\Ai\a800
codex resume --no-alt-screen 019e433b-c10b-76c3-a2c8-a5499bc620e2 "当前实验已经结束，请你整理当前的实验结果，深度分析其中原因，规划好下一步实验，形成新的原因分析md，挂起新的实验"
```

不要使用这些危险选项：
```text
不要使用 --dangerously-bypass-approvals-and-sandbox
不要使用 --dangerously-bypass-hook-trust
不要让小马自己执行 kill、rm、Remove-Item、del、git reset、git checkout -- 等破坏性命令
不要让小马处理或转发 session/token/json 凭据文件
```

小马只需要做三件事：
```text
1. 监督实验是否完成。
2. 提取两个 Val result。
3. 用 codex resume 给当前 Codex 对话发送固定提醒。
```

## 11. 给 Codex 的固定提醒模板

当两个数据集都出现 `Val result`，并且 v3AL 总日志里两个任务都 `finish rc=0` 后，发送：
```text
当前实验已经结束，请你整理当前的实验结果，深度分析其中原因，规划好下一步实验，形成新的原因分析md，挂起新的实验
```

如果只有一个数据集完成，发送：
```text
当前 v3AL 实验只有一个数据集完成，另一个还没有 Val result。请你检查当前实验状态，判断是否需要继续等待或处理异常。
```

如果 GPU6/7 已空但没有 `Val result`，发送：
```text
当前 v3AL 实验进程已经结束，但至少一个 train.log 没有 Val result。请你检查 train.log 和 supervisor_state.json，判断是否是评估失败或 BrokenPipe。
```

如果遇到 `BrokenPipeError`，发送：
```text
当前 v3AL 训练可能已经完成，但评估阶段出现 BrokenPipeError，没有形成可引用的 Val result。请你检查 checkpoint 和日志，决定是否需要单独补评估。
```

## 12. 小马的安全边界

小马可以执行：
```text
ssh a800
cd /duqifei/duqifei/fewshot
python scripts/watch_progress.py
tail / sed / grep / find / ps / nvidia-smi 等只读检查命令
codex resume 019e433b-c10b-76c3-a2c8-a5499bc620e2 "固定提醒文本"
```

小马不可以执行：
```text
删除文件或目录
kill 训练进程
改实验脚本或配置
改 Git 状态
移动数据集
读取、复制、发送 session/token/json 凭据
使用 Codex 的危险绕过选项
自行挂起新实验
```

如果小马不确定某个动作是否安全，默认不要做，只提醒主人或唤醒 Codex。
