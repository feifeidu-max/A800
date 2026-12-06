# 双教师（RegionPLC × Open3DIS）实验交接报告

> **交接快照：2026-08-21（北京时间）**  
> **当前总纲：** [`双教师_Open3DIS系统提升与后续实验执行方案_20260821.md`](双教师_Open3DIS系统提升与后续实验执行方案_20260821.md)  
> **项目目录：** `D:\Ai\a800\新方法\双教师`  
> **远程项目：** `/duqifei/duqifei/fewshot/HOP3D`  
> **当前结论：** 研究方案、数据泄漏审计、val-only 教师诊断和代码契约检查已完成；真正的 train1201 双教师目标尚未合法生成，因此目前**还没有端到端双教师学生结果**。

这份文件面向下一位接手者。它记录“我们现在在哪里、为什么这样做、哪些数字可以用、哪些数字不能用、下一步具体怎么跑”。任何新的实验都必须先对照总纲和本文件，不能把历史诊断结果当成已经完成的双教师训练结果。

---

## 1. 先读什么：文档权威顺序

若不同文件出现冲突，按下面顺序处理：

1. `双教师_Open3DIS系统提升与后续实验执行方案_20260821.md`：研究问题、协议、阶段门槛和停止规则的唯一总纲。
2. `双教师_三Regis执行台账_20260821.md`：当前代码入口、三卡 screen 约定和已执行/未执行清单。
3. 本 `handoff.md`：截至本快照的实际状态和接手操作说明。
4. `接手对齐与继续执行报告_20260820_v3.md`、`接手对齐与继续执行报告_20260820_v4.md`、`实验记录_完整版_v2_20260819.md`、`Open3DIS_PS修复_HOP3D学生端实验计划_20260819.md`：历史记录，仅用于追溯，不能覆盖上面三份文件中的更正。

主要辅助材料：

- `p0_audit/P0_缓存验证报告_20260818.md`
- `双教师_PS阶段_深度分析_20260820.md`
- `S0G_vs_原版GFS-VL提升分析_20260820.md`
- `static_alignment/build_dual_teacher_anchor_targets_v4.py`
- `static_alignment/verify_dual_teacher_targets_v4.py`
- `static_alignment/hop3d_extensions.py`
- `static_alignment/launch_f2_anchor_three_regis_v4.sh`
- `static_alignment/configs/f2_anchor_single_gpu_common.py`
- `static_alignment/configs/f2_anchor_single_gpu_regis1.py`
- `static_alignment/configs/f2_anchor_single_gpu_regis2.py`
- `static_alignment/configs/f2_anchor_single_gpu_regis3.py`

---

## 2. 研究目标和不可变实验口径

### 2.1 研究目标

当前研究是 ScanNet200 上的 GFS-VL/HOP3D 双教师系统：

- 教师 A：RegionPLC v8，负责 dense/PS/AI 侧的已有证据；
- 教师 B：Open3DIS（GSAM 或 ISB），先作为静态 proposal/semantic 教师，升级后称 B★；
- 学生：原始 GFS-VL 或 HOP3D；
- 目标：降低 Open3DIS 的错类、粒度混淆、跨视角不一致和置信度失真，把可靠的 Novel 证据以风险受控方式注入学生，最终改善 HM，并缓解长尾，而不是只追求稀疏的 pooled precision。

总方案采用 **P0 审计修复 → P1 val-only oracle 定位 → P2 train RGB-D/cache 解锁 → P3 固定 proposal 的分类与校准 → P4 条件式 proposal 升级 → P5 风险受控融合 → P6 同预算学生比较 → P7 汇报与停止** 的顺序。

### 2.2 固定协议

- 任务：ScanNet200，GFS-VL 12 Base / 45 Novel，5-shot。
- GFS57 是**交错类序**，不是“前 12 个 ID 是 Base”。必须使用显式集合：

  ```text
  BASE_BN  = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
  NOVEL_BN = {0..56} - BASE_BN
  ```

- `full5` 表示五个 registration，不表示 5-shot。
- 当前筛选阶段按用户要求：**每个实验只跑一个 regis；r1→GPU0、r2→GPU1、r3→GPU2，同时运行三个 regis；不跑 full5**。筛选结果只能叫“single-card three-regis screen”，不能宣称 full5 结论。
- 原生 GFS-VL adaptive infill 在所有 arm 中**始终开启**。Open3DIS 主线只允许修复 raw/PS，不直接改 native AI-infill。历史文件中的 `AI-off` 仅表示 Open3DIS 不写 AI-infill，不得关闭 GFS-VL 原生 adaptive infill。
- GFS20 与 HOP80 是不同训练预算，不能用来声称纯教师增益。
- val312 已经用于历史诊断、阈值审计和静态对齐检查。从现在开始冻结：不能再用 val GT 调 prompt、threshold、whitelist、loss 或选择最佳 arm。最终验证仍属于 development-informed protocol，必须如实报告。

### 2.3 双教师的目标融合语义

当前拟采用 DT-CRB（Dual-Teacher Calibrated Risk-Balanced Repair）：

1. A 保留 RegionPLC/GFS 的 dense/native 监督；
2. B★ 只在通过对象质量、语义置信度、跨视角一致性和风险校准的地方提供证据；
3. 每个点先进入 `KEEP / ANCHOR / REPAIR / ABSTAIN` 状态；
4. 先做质量门，再做有上限的类平衡/实例均衡；不能用类平衡把低质量尾类预测放大；
5. 默认先跑 F2（高纯度 agreement anchor），再按 oracle 结果决定是否做 F3/F4/F5。

---

## 3. 实验分层：哪些结果可用，哪些不能用

### 3.1 正式 HOP3D baseline（必须作为论文 baseline）

用户已经明确：不能把 HOP3D 已完成的 r1 当正式 baseline。正式 baseline 是本地按 HOP3D 原文协议跑出的结果：

```text
D:\Ai\a800\fewshot\gfs-vl-official\paper_ieee_label_free_router_strict5e_gpuhour_audited_20260706_latex_review_20260707\latest_results_20260704\final_report_hop3d_formal.md
```

结果：

| protocol | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| HOP3D formal full5 | 0.4046 ± 0.0053 | 0.6704 ± 0.0070 | 0.3337 ± 0.0053 | 0.4456 ± 0.0059 |
| HOP3D formal regis1 | 0.4013 | 0.6647 | 0.3311 | 0.4420 |

### 3.2 S0-G：GFS-VL 语义学生因子基线

定义：GFS-VL student + vanilla PS + native AI ON；**不使用 Open3DIS 写入 target**。它是 GFS-VL 语义侧的项目对照，不是双教师结果。

已完成 full5：

| regis | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| r1 | 0.3990 | 0.6579 | 0.3299 | 0.4395 |
| r2 | 0.3935 | 0.6450 | 0.3264 | 0.4335 |
| r3 | 0.3873 | 0.6823 | 0.3086 | 0.4250 |
| r4 | 0.3870 | 0.6760 | 0.3099 | 0.4250 |
| r5 | 0.3922 | 0.6746 | 0.3169 | 0.4312 |
| mean | 0.3918 | 0.6672 | 0.3183 | 0.4308 ± 0.0061 |

### 3.3 S0-H：HOP3D 学生因子基线

定义：HOP3D student + vanilla PS + native AI ON；**不使用 Open3DIS**。这是当前项目的 HOP80 对照，不能替代上面的正式 HOP3D full5 baseline。

已完成 r1–r3：

| regis | mIoU | Base | Novel | HM | 状态 |
|---|---:|---:|---:|---:|---|
| r1 | 0.3935 | 0.6029 | 0.3376 | 0.4328 | final |
| r2 | 0.4063 | 0.6534 | 0.3404 | 0.4476 | final |
| r3 | 0.4090 | 0.6669 | 0.3402 | 0.4506 | final |
| r1–r3 mean | 0.4029 | 0.6411 | 0.3394 | 0.4437 ± 0.0095 | interim |

S0-H r4/r5 在快照前留下了可恢复 checkpoint，但没有 final evaluation：

- r4：约 epoch 40/80，`regis4_model_last.pth`，最新时间约 2026-08-21 02:31 UTC；
- r5：约 epoch 33/80，`regis5_model_last.pth`，最新时间约 2026-08-21 02:30 UTC；
- 当前没有对应的完整结果，不能补进均值。

S0-H 相对 S0-G 的 r1/r2/r3 HM 差约为 -0.67、+1.41、+2.56 pp，均值约 +1.10 pp；但由于 HOP80 与 GFS20 预算不同，该差异只用于学生因子观察，不能作为教师方法增益。

### 3.4 历史无效/不可作主结论的结果

- `s0h_formal_*aioff*`、`s0hon*`、`s0g_formal_*aioff*`：关闭了 native GFS adaptive AI，和当前协议不一致，作废。
- 旧 `server_p1_arms2.py` 在转换到交错 GFS57 后仍以 `id < 12` 判断 Base，旧 B2N 和旧 S2 数字无效。
- 按显式 Base 集合只读重算的参考值：GSAM S2 约 `82.11%@4.05%`，ISB S2 约 `80.87%@4.92%`；旧表中约 70%@10% 的数值不能继续引用。
- 旧 S3 实际上别名 S1；旧 S4 的 RNG 不严格可复现；旧 paired collector 读旧 run ID。不要把这些旧 arm 当新实验。

---

## 4. 已完成工作

### 4.1 文献和问题定位

已经完成 Open3DIS 及 2024 年之后相关方法的检索与机制匹配。当前判断是：问题不是“静态标签映射错误”一个原因，而是多个层次叠加：

1. Open3DIS proposal 覆盖不足或 proposal 边界不稳定；
2. mask 投影、遮挡、可见性和点序/相机帧聚合误差；
3. 对象级语义分类存在 sibling 类混淆、粒度不一致和开放词汇偏差；
4. 原始 confidence 未校准，单阈值会优先选择简单高频类；
5. agreement anchor 的稀疏选择导致 pooled precision 很高但 tail coverage 极低；
6. 学生端接收的 pseudo-label 质量和类别/实例频率不均，长尾被进一步放大。

已匹配的升级方向：Details Matter/Alpha-CLIP 风格 object-centric crop 与可见性加权、SMS/温度校准、鲁棒多视角聚合、跨视角一致性、必要时再引入 Any3DIS/MV3DIS 类 proposal 升级。原则是先用 oracle 判断瓶颈，再决定是否投入完整 proposal 重构。

### 4.2 P0：缓存和静态对齐审计

官方 Open3DIS val cache 已确认只覆盖 312 个 val scene：

- `/chencen005/users/duqifei/open3dis_cache/point_evidence_v3/gsam`：312 个 scene 文件；
- `/chencen005/users/duqifei/open3dis_cache/point_evidence_v3/isb`：312 个 scene 文件；
- 合计 `624` 个 evidence 文件，不是 train1201；
- RegionPLC v8 val evidence：`/chencen005/users/duqifei/regionplc_val_evidence/v8/`，312 个 npz，`gt_align=1.000`。

静态映射已经冻结：

- `open3dis_fc2scannet200_v3.yaml`；
- `gfs57_to_scannet200_v1.yaml`；
- Open3DIS 198 类中 55/198 类映射到当前 GFS57；
- mapping/config/prompt 的 hash 必须写入后续 manifest。

官方压缩包复现信息（只用于追溯，不代表有 train cache）：

| cache | Google Drive ID | size | SHA256 |
|---|---|---:|---|
| ISB | `1DpuNSdLjNHIjjNr6fAu6oVwVRabatnpy` | 295,576,018 bytes | `da959479dc5c9c96399e64063468ddb45460fc3c04147df048cd96ecbf6f916c` |
| GSAM | `1EV2BuRn8Qu889EnmI8vUc2y9tmRTnVPW` | 174,180,081 bytes | `ebd753a0c5178078e2301537ae73ca738553bcedb68ce210ba82029f4b3d416b` |

解压后大约 ISB 1.8 GB、GSAM 0.87 GB，均为 312 scenes。

### 4.3 P1：val-only 教师诊断

完成了 D0 当前 baseline、D1 proposal oracle、D2 classifier oracle-mask、D3 top-k semantic oracle、D4 arbitration oracle 以及 corrected S2/matched controls。所有这些是**val-only 描述性诊断**，没有产生训练 target，也不能用于调最终阈值。

核心观察：

- S1 pooled precision `90.16%@3.13%` 是稀疏、偏简单类别的 anchor，不是长尾方案；
- abstain 计零的 57 类 object macro precision 约 `50.84%`；
- 每类 coverage 中位数约 `1.04%`；
- couch 单类约占 anchor `33.25%`，top-5 类约占 `60.02%`；
- 因此必须使用“质量门先于类平衡”，不能直接放宽阈值或把 tail 类全部强行补齐。

### 4.4 代码和执行契约

本地 `static_alignment` 已完成：

- F2 target builder 的输入/输出 schema；
- train-only/no-val-GT 的 manifest 约束；
- target verifier；
- HOP3D Dataset/Trainer 扩展；
- r1/r2/r3 三卡 launcher；
- 合成输入契约测试、配置解析和 launcher shell syntax 检查通过。

但这不等于真实 target 已经可以生成：第 6 节所述 GFS57 class-space preflight 仍是硬阻塞，必须先核实/修补。

---

## 5. 当前最重要的未解决风险：GFS57 类别空间

### 5.1 风险描述

当前以下代码仍写成简单的 `NUM_BASE = 12`、Novel 为 `12..56`：

- `static_alignment/build_dual_teacher_anchor_targets_v4.py`；
- `static_alignment/verify_dual_teacher_targets_v4.py`；
- `static_alignment/hop3d_extensions.py`。

代码会检查 `allowed_novel_ids ⊂ {12,...,56}`，并只接受 anchor `-1` 或 `12..56`。但是总纲和 P1 审计已经确认 GFS57 是交错类序，真实 Base 集合为：

```text
{0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
```

如果 F2 的 `orig_ai`、`top1`、calibration JSON 使用的是最终 GFS57 interleaved 空间，那么现有范围检查会把 Base/Novel 判错，可能把 Base 伪标签写入 Novel anchor。这会直接污染实验，必须在生成任何 train target 前解决。

### 5.2 接手者必须完成的 preflight

1. 逐行确认 RegionPLC evidence 中 `orig_ai` 的实际 label space：是 BASEFIRST，还是最终 BN/GFS57 interleaved。
2. 确认 Open3DIS `top1` 在映射后是否已经是 GFS57 BN。
3. 在 calibration manifest 中写入：`class_space = "gfs57_interleaved"` 或 `"basefirst"`，以及 `BASE_BN`/`NOVEL_BN` 的 hash。
4. 若输入是 BASEFIRST，先做唯一、可审计的 BASEFIRST→BN 映射，再进入 F2 builder。
5. 若输入已经是 BN，改为显式判断：

   ```python
   BASE_BN = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
   NOVEL_BN = set(range(57)) - BASE_BN
   ```

   所有 builder、verifier、dataset extension、calibration 和报告器必须共用同一常量。
6. 增加负向测试：12、19、24、28、40 是 Base，不能被接受为 Novel；5、7、8、10、11、13 等是 Novel，必须允许进入 Novel 集合。
7. 重新运行 synthetic contract test 和 verifier；在真实 target 目录为空、preflight 未通过前，禁止启动训练。

> **当前状态：** 这是“代码审计发现的待修复风险”，不是已经解决的 bug。不要因为 launcher 存在就直接启动 F2。

---

## 6. 数据状态与 train1201 解锁

### 6.1 当前远程数据

远程 `/datasets/public/ScanNet200` 只有 processed 3D/点云类数据；只读检查未发现完整的 `.sens`、`.jpg`、`.png` 原始 RGB-D 帧。因此它不能直接满足 Open3DIS train-side 2D projection 需求。

split 文件数量已核对：

```text
/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_train.txt  -> 1201
/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt    -> 312
/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_test.txt   -> 100
```

### 6.2 Hugging Face 候选源核查

用户最初给出的 `Believe0029/scannetv2` 实际显示为 `Believe0029/ScanNet`，主要是一个约 40.7 GB 的 `enet_feats_maxpool.hdf5`，不是 Open3DIS 所需原始 RGB-D，当前不采用。

后续找到的候选源是：<https://huggingface.co/datasets/WHB139426/Scannet>，页面描述两个压缩包：

- `scannet-dataset.zip`：约 10.4 GB，3D mesh、labels、segments、aggregation 和 scene metadata；
- `scannet-frames.zip`：约 99.1 GB，RGB `.jpg`、depth `.png` 和 pose `.txt`。

已做未下载全包的 HTTP/ZIP 尾部检查：

- 3D ZIP `Content-Length = 10,432,038,995` bytes；尾部目录包含 1513 个唯一 scene ID；
- 与本地 train1201 + val312 比较，`missing_train_val=0`、`extra_zip_vs_train_val=0`；
- frame ZIP `Content-Length = 99,134,473,611` bytes；抽查到 `scene0504_00/00149.png`、`00011.txt`、`00280.png` 等 RGB-D/pose 文件。

结论：它**很可能包含所需 train/val 原始输入，且 3D scene ID 覆盖正好匹配 train+val**，但它是第三方 HF 镜像，不是 Open3DIS 官方 train cache，也尚未完成 ScanNet license/provenance 核验。目录是按 `scannet-frames/<scene>/<frame>.jpg|png|txt` 平铺，不是 Open3DIS 直接期望的 `color/`, `depth/`, `pose/`, `intrinsic*.txt` 结构，需要 adapter；scene `.txt` 中有 color/depth intrinsic，可据此生成 Open3DIS 格式。

### 6.3 建议的数据获取顺序

1. 先确认 HF 页面、原始 ScanNet 许可和课题组使用权限；不要未经确认直接拉取约 110 GB。
2. 先下载/解压 10.4 GB 3D ZIP 到隔离目录，抽取一个 train scene 和一个 val scene：检查 PLY 顶点顺序、labels/aggregation、segmentation，确认能与当前 processed ScanNet200 对齐。
3. 再下载 frame ZIP；先抽取 5 个 train scene 做 RGB/depth/pose/intrinsic adapter smoke test。
4. 生成原始数据 manifest，至少包含 scene ID、split、文件大小、SHA256、frame count、缺失帧、intrinsic、license/source URL。
5. 5 scenes smoke → 20 scenes throughput pilot → 1201 scenes full cache；每一步都保留日志和 manifest，不覆盖旧缓存。

推荐未来目录（总纲中的建议路径）：

```text
/chencen005/users/duqifei/scannet_raw/
/chencen005/users/duqifei/open3dis_cache/point_evidence_train_v4/
```

train Open3DIS evidence 生成前必须确保：输入是 train split、scene ID 精确匹配 1201、没有读取 val GT，且每个 evidence 文件写入 model/checkpoint/prompt/mapping/stride/resolution/proposal/NMS/split/time 等 provenance。

---

## 7. F2 当前设计和真实训练前置条件

F2 是第一条建议的合法 screen arm，当前暂定以 ISB 作为 Open3DIS B，因为 val-only proposal recall@0.5 约 ISB `0.8314`、GSAM `0.6219`；这只是选择优先级，不是 train 增益结论。

F2 的目标语义：

- 保留 native Base label；
- 对 unresolved/raw background 只写入高纯度的 RegionPLC × Open3DIS Novel agreement anchor；
- 其余点走原来的 RegionPLC PS/AI completion；
- 使用每场景/每类/每实例 cap，避免 couch 等高频类吞噬 anchor；
- calibration 必须来自 registration-only cross-fit，明确 `validation_gt_used=false` 和 `novel_full_train_gt_used=false`。

builder 当前预期输入字段：

```text
RegionPLC evidence: point_index, orig_ai, vlm_top1_prob, vlm_margin
Open3DIS evidence: top1, conf, valid, instance_fc
Calibration JSON: classwise Open3DIS threshold, RegionPLC prob/margin threshold,
                  split/class-space/mapping/provenance hashes
```

输出是每个 train scene 的 `anchor` 数组和 manifest；anchor 允许值应是 `-1` 或显式 Novel BN ID。verifier 必须检查 scene set、point count、schema、split、无 val GT 证明、class-space 和 hash。

当前没有确认存在以下目录/产物：

```text
/chencen005/users/duqifei/open3dis_cache/point_evidence_train_v4/
/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1/
/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis2/
/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis3/
```

因此当前 F2 仍处于“代码/契约准备 + 数据阻塞”，不是可直接复现的已完成实验。

当前台账的 train-side 重叠审计也是硬证据：现有 GSAM/ISB cache 与 1201 个 train scene 的重叠均为 `0`，与 312 个 val scene 的重叠均为 `312`。所以不能把 val cache 改名后塞进 student train。

---

## 8. 远程服务器连接方式

SSH 配置位于本机 `C:\Users\feifei\.ssh\config`：

```sshconfig
Host a800-jump
    HostName 120.77.69.59
    User pazhoulab
    Port 4131
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    TCPKeepAlive yes
    ServerAliveInterval 15
    ServerAliveCountMax 6
    ConnectTimeout 180
    ConnectionAttempts 3

Host a800
    HostName 172.16.34.42
    User duqifei
    Port 30418
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    ProxyJump a800-jump
    TCPKeepAlive yes
    ServerAliveInterval 15
    ServerAliveCountMax 6
    ConnectTimeout 180
    ConnectionAttempts 3
    Compression yes
```

连接命令：

```powershell
ssh a800
```

不要绕过 `ProxyJump` 直接连接内网地址。远程使用的 Python：

```text
/duqifei/duqifei/.conda/envs/pointcept/bin/python
```

远程主要路径：

```text
项目根目录       /duqifei/duqifei/fewshot/HOP3D
双教师代码镜像   /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/
Open3DIS val     /chencen005/users/duqifei/open3dis_cache/
RegionPLC val    /chencen005/users/duqifei/regionplc_val_evidence/v8/
processed data   /datasets/public/ScanNet200
```

---

## 9. 远程服务器当前状态（本次快照）

状态读取时间：**2026-08-21 06:46:51 UTC（14:46:51 CST）**；主机名：`f2lohu4kc94pq-0`。

### 9.1 进程和调度

- `ps -u duqifei`：没有发现 train/pointcept/HOP3D 训练进程；
- `squeue -u duqifei`：为空；
- 所以当前没有正在运行的用户训练任务。S0-H r4/r5 只有未完成 checkpoint，不能写成“仍在跑”。

### 9.2 GPU

```text
GPU0  A800-SXM4-80GB  1 MiB      0%  空闲，可用于 regis1
GPU1  A800-SXM4-80GB  1 MiB      0%  空闲，可用于 regis2
GPU2  A800-SXM4-80GB  1 MiB      0%  空闲，可用于 regis3
GPU3  5557 MiB        0%        其他占用/保留，不使用
GPU4  1 MiB           0%        空闲，但当前协议不分配
GPU5  5555 MiB        0%        其他占用/保留，不使用
GPU6  20989 MiB       100%      他人作业，不触碰
GPU7  20991 MiB       100%      他人作业，不触碰
```

### 9.3 磁盘

`/chencen005`：约 558T total、114T used、445T available、21% used。空间目前不是主要阻塞；真正阻塞是 train RGB-D/Open3DIS evidence 和 class-space preflight。

### 9.4 安全停止/监控原则

当前没有任务可停。若后续需要停止自己启动的 screen，只使用 launcher 生成的精确 PID 文件，例如：

```bash
RUN_TAG=dualteach_f2_anchor_isb_single_gpu_20260821
LOG_ROOT=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/launch_logs/${RUN_TAG}
for f in "${LOG_ROOT}"/*.pid; do
  [ -f "$f" ] || continue
  kill -TERM "$(cat "$f")" 2>/dev/null || true
done
```

等待并确认进程退出后再考虑对自己 PID 使用 `kill -KILL`。不要使用宽泛的 `pkill -u`，不要杀其他用户进程，不要动 GPU6/7 上的作业。

常用只读检查：

```bash
nvidia-smi
ps -u duqifei -o pid,ppid,stat,etime,%cpu,%mem,cmd --sort=pid
squeue -u duqifei
df -h /chencen005
```

---

## 10. 后续执行方案（接手后的实际顺序）

### Step 0：先做版本和 class-space preflight

- `git diff`/文件 hash 记录本地与远程 `dual_teacher_v4` 是否一致；
- 修复或明确 `BASE_BN`/`NOVEL_BN`，给所有 target/calibration 写 class-space manifest；
- 跑负向 class-space tests；
- 这一步未通过，后面全部停止。

### Step 1：P2 train 数据 smoke

- 确认 HF 镜像许可和来源；
- 3D archive：1 train + 1 val scene 点序/mesh 对齐；
- frames：5 train scene 生成 color/depth/pose/intrinsic adapter；
- 建立 manifest 和 SHA256；
- 确认 Open3DIS 原始输入不会读入 val GT。

### Step 2：P2 train evidence 规模化

- 5-scene smoke；
- 20-scene throughput pilot；
- 1201 train full cache；
- GSAM/ISB 至少先完成 ISB 主线，GSAM 作为 matched control；
- 每个 regis 记录 checkpoint、prompt、mapping、proposal/NMS、stride/resolution、耗时、失败 scene。

### Step 3：registration-only cross-fit calibration

- 只用 registration annotations 做 cross-fit；
- 不看 val GT，不用完整 train Novel GT；
- 产出 classwise threshold、RegionPLC probability/margin threshold、coverage/precision 统计；
- 将 class-space/mapping/scene-set hashes 固化到 JSON。

### Step 4：生成并验证 F2 target

每个 regis 一个 target 包，不能相互混用：

```text
f2_anchor_isb_regis1
f2_anchor_isb_regis2
f2_anchor_isb_regis3
```

必须先逐包执行 verifier。验证内容至少包括：1201 scene 精确匹配、point count、schema、仅 train、无 val GT 声明、anchor 值合法、class-space 正确、manifest hash 完整。

总纲/执行台账中保留的 r1 构建模板如下；r2/r3 只替换 `regis`、RegionPLC 目录、calibration 和输出目录。**class-space preflight 未修复前不要执行此命令。**

```bash
PY=/duqifei/duqifei/.conda/envs/pointcept/bin/python
ROOT=/duqifei/duqifei/fewshot/HOP3D
$PY $ROOT/dual_teacher_v4/build_dual_teacher_anchor_targets_v4.py \
  --split train \
  --scene-root $ROOT/data/ScanNet200/train \
  --forbidden-scene-root $ROOT/data/ScanNet200/val \
  --region-dir /chencen005/users/duqifei/regionplc_train_evidence/v1/regis1 \
  --open3dis-dir /chencen005/users/duqifei/open3dis_cache/point_evidence_v4/isb/train \
  --calibration-json /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/calibration/regis1.json \
  --out-dir /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1 \
  --manifest /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1/manifest.json
```

### Step 5：三卡快速 screen

筛选协议：一个 regis/一张卡，r1→GPU0、r2→GPU1、r3→GPU2；不跑 full5。

远程 launcher：

```bash
cd /duqifei/duqifei/fewshot/HOP3D
DRY_RUN=1 bash dual_teacher_v4/launch_f2_anchor_three_regis_v4.sh
bash dual_teacher_v4/launch_f2_anchor_three_regis_v4.sh
```

本地对应文件：

```text
D:\Ai\a800\新方法\双教师\static_alignment\launch_f2_anchor_three_regis_v4.sh
```

launcher 的保护逻辑：检查 GPU0/1/2 是否低于 `MAX_IDLE_MIB`（默认 64 MiB）、三个 target 包是否 READY、config 是否存在、exp 目录是否已经存在；任何一项失败就拒绝启动，不能覆盖旧实验。

训练预算约定：micro-batch 2、gradient accumulation 4、effective batch 8；1201 scenes + drop_last 约 600 micro-batch/epoch、150 optimizer updates/epoch，80 epoch 约 12000 updates。screen 结果要标注单卡和 regis，不和 formal full5 混表。

### Step 6：筛选后的扩展

只有 F2 在三 regis screen 满足方向性门槛，才继续：

- F3：F2 + calibrated safe repair；
- F4：F3 + sibling ambiguity 的 soft top-k/KL；
- F5：F4 + bounded class/instance balance；
- 可选 F6：一次安全 EMA；
- matched controls：R-global、R-class、R-scene-instance；
- 最后在同一学生、同一预算、同一协议下跑 full5 配对。

建议停止/成功门槛（总纲预注册）：Fbest-H80 相对 F0-H80 的 HM 至少 +1.0 pp；5 个 registration 中至少 4 个为正；Novel 不下降；Base 降幅不超过 1.0 pp；最差 10 类 median 至少 +0.5 pp；corrected B2N 不增加。未达到则停止阈值盲调，回到 oracle 指出的层级。

---

## 11. 运行记录必须留下什么

每个 regis/arm 都要保存：

- `run_id`、regis、物理 GPU、开始/结束时间、PID；
- git/code/config/target/calibration/mapping/prompt hash；
- split、scene count、shot、epoch、batch/accumulation、随机种子；
- 数据源、Open3DIS checkpoint、GSAM/ISB、stride/resolution/proposal/NMS；
- target manifest、anchor count、per-class/per-instance caps、abstain/repair/keep 比例；
- train/eval log、checkpoint、显存/吞吐、失败 scene；
- mIoU/Base/Novel/HM，以及 tail worst-10、per-class coverage、B2N、teacher precision/coverage；
- 明确结果是 `screen`、`full5`、`val-only diagnostic` 还是 `formal baseline`。

严禁：

- 把 val312 evidence 当 train1201 evidence；
- 把 val GT 参与 calibration/threshold/prompt/whitelist/loss；
- 把 S0-G/S0-H 写成双教师结果；
- 把 HOP80 与 GFS20 的差异归因于教师；
- 把 S0-H r4/r5 checkpoint 写成 final；
- 把旧 `id<12` 逻辑生成的 B2N/S2 数字继续用于结论；
- 直接删除旧 exp 目录以绕过 launcher 的 overwrite 保护。

---

## 12. 交接时的一句话状态

**现在不是“已经跑完双教师，只差汇总”，而是：正式 HOP3D/GFS-VL 对照已整理，Open3DIS/RegionPLC 的 312-val 离线诊断已完成，train1201 原始 RGB-D 与 Open3DIS evidence 尚未补齐，F2 代码和三卡入口已准备但被 GFS57 class-space preflight 阻塞；下一位必须先修/验证类别空间，再按 P2→P6 顺序生成无泄漏 train target，最后才启动 GPU0/1/2 的三个单 regis screen。**

---

## 13. 变更日志

- **2026-08-19：** 原始 HOP3D 学生端实验计划和历史 S0/S1/S2/S3 记录形成。
- **2026-08-20：** 完成接手对齐、Open3DIS/PS 深度分析、P0/P1 审计、S0-G 与正式 baseline 区分；发现旧 Base-ID、S3、S4 和 collector 问题。
- **2026-08-21：** 形成总纲 `双教师_Open3DIS系统提升与后续实验执行方案_20260821.md`；确认每个实验只跑一个 regis、三卡并行；核查 HF ScanNet 候选；准备 F2 target/verify/launcher；本交接报告记录当前最终状态。
