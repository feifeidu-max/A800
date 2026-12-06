# PDCAT 标注预算与离线成本 只读证据审计

- 审计对象：`C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex` v51（与 `recheck_20261109/cloud_input_01/main_v51.tex` 逐字节一致，已 diff，rc=0）
- 重点行：162–184、229、307、313（主文行号）；另核 L32、L53、L57、L58、L230 的 annotation 表述
- 审计方式：只读；不跑训练、不改源码、不访问 Overleaf、不打印凭据
- 服务器：`ssh a800`。第一轮读取约 10 分钟后目标端曾持续 `Connection refused`；随后连接恢复，完成第二轮有限补证（bank 体积、manifest、support unique、checkpoint 路径）并拷出 partial artifact 包。教师推理计时与 86.7M 口径未再追查。
- 证据分级：
  - **[本轮直读]**：本轮通过 ssh 直接读到的文件内容
  - **[本轮行号推导]**：在 [本轮直读] 的连续 `sed` 输出上按锚点行计数
  - **[上轮记录/主文自述]**：来自此前轮次或论文自身，本轮未复算
  - **[未复核]**：因断连未能确认

---

## 0. 结论速览

1. **225 个 class-scene registration 的 annotations 不是 K-shot patch/point 掩码预算。**（225 是每折 5×45 的列表行数，不是 unique scene 数；五折并集 691 个 part-level 场景。）训练侧真正的 few-shot 监督只有“注册类实例点、其余 -1”的方形 patch；而校准脚本读取每个 support 场景的**整幅 `segment200.npy`**，并用整幅 GT（含该场景未注册的其他类）判定教师预测的对错。**[本轮直读]**
2. **部署的 22 类 H 不是由 support-only 定出的。** 部署值来自 `audit_train_rerun_20260911.json`（`scenes=1200`）的整训练集 GT 审计；support-only 是 2026-11-09 16:50 才跑的事后复核，且该复核本身也读整幅 support-scene GT、并在 precision 分母里丢掉背景/未选类行。**[本轮直读 + 文件 mtime]**
3. **主文“subset ⇒ H determined by support”的推理不成立。** 22 类 ⊂ 逐折 24–26 类只能说明部署集合被 support 估计包含，不能推出定义来源；且主文称“Two classes (couch, towel)”只在 fold10 成立，其余折还多出 tv、plant。**[本轮直读]**
4. **“no additional annotations / no extra annotations / no new labels”只能在“没有新采集人工标注”的弱意义上保留。** 不能再说离线阶段不消耗标签、或符合 K-shot 预算。**[本轮直读]**
5. **成本数字中 174.35M 点、4.07M 锚点、2.09M 高噪类锚点、0.09M 长尾锚点、4.0k 最小折、五折 bank 873,725,126 bytes（合计 4.37 GB）、manifest `n_scenes=1201` 均已核实；30s 构建时间、86.7M 定义、教师推理 wall time 与硬件仍未复核。** 见第 6 节。
6. **archive 不完整。** 五折 manifest 存在、phase-1 ckpt 路径与 RegionPLC 3D VLM 权重路径已定位，但无 bundle README/sha256；Open3DIS checkpoint、projection 参数、教师计时日志仍缺，不能写 “released”。见第 7 节。

---

## 1. 训练侧真正的 K-shot 预算是 patch/point 掩码（证据 A）

文件：`/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/scannet.py`

`ScanNet200Dataset_REGISTrain._get_instances_from_class`（约 L244–275，本轮直读片段起于 L190）：

```python
# L265-271
# Convert segment200 to a binary mask for the novel class
sample_data["segment"] = sample_data.pop("segment200")
sample_data["segment"] = (
    (sample_data["segment"] == class_int)
    .reshape([-1])
    .astype(np.int32)
)
```

`_augment_with_novel_samples` 内（约 L338–340）：

```python
patch_labels = sample["segment"][square_mask]
# Assign the novel class label to patch points (1 -> class_id; else background)
patch_labels = np.where(patch_labels == 1, sample["class_id"], -1)
```

含义：注册场景被裁成以该实例为中心的方形 patch；patch 内只有“该类实例点”保留类标签，其余全部 `-1`。**K-shot 预算 = 每个 (class, scene) 的该类实例点，不含同场景其他类。**

行号说明：[本轮行号推导]；`sed -n "190,350p"` 连续读取，L190 为锚点，L340 由锚点向下计数得到。

---

## 2. 校准实际读取整幅 scene GT（证据 B/C）

### 2.1 ScanNet200 主线

文件：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/calibrate_f2_crossfit_v2_isotonic.py`

grep 已直接命中并核实：
- L125：`for sc in sorted(support_scenes):`（第一遍）
- L128：`seg_p = gt_root / sc / "segment200.npy"`
- L133：`seg200 = np.load(seg_p).reshape(-1).astype(np.int64)`
- L156：`seg_at = seg200[:n_vertices]`
- L160：`agree_c = (seg_at == p) & valid & (ai_bn == g) & (top1 == g)`
- L178：`for sc in sorted(support_scenes):`（第二遍）
- L181：`seg_p = gt_root / sc / "segment200.npy"`
- L186：`seg200 = np.load(seg_p).reshape(-1).astype(np.int64)`
- L201：`seg_at = seg200[:n_vertices]`
- L206：`wrong_g = cand_g & ~(np.isin(seg_at, [p for p, gg in pos2gfs_anchor.items() if gg == g]))`

其中 L128/133/181/186 由 `grep -n` 直接命中；L156/160/201/206 为 [本轮行号推导]（同一连续读取，锚点吻合）。关键语义：

- 第一遍正样本：`seg_at == p` 覆盖整场景所有该类点，不限于 patch。
- 第二遍负样本：`wrong_g` 用 `np.isin(seg_at, [该类的全部 GT id])` 判定，**调用了整幅场景所有 200 类的 GT**；同场景中未注册类的标签、背景/未选类都参与“教师预测错误”的判定。
- 因此“support annotations”实际是“support 场景的完整 GT”，不是 K-shot patch。

### 2.2 ScanNet++ 线

文件：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/calibrate_f2_crossfit_pp_v2.py`（grep 直接命中）：
- L101–102：第一遍 `for sc in support_scenes:`，`ev_p, rg_p, seg_p = ev_dir/..., rg_dir/..., gt_root / sc / "segment.npy"`
- L135–136：第二遍同路径
- L162：`wrong = cand & ~np.isin(seg, gtset)`

同一模式：整幅 `segment.npy` 参与负样本判定。

### 2.3 校准输出的自证字段存在“口径 loophole”

`calibrate_f2_crossfit_v2_isotonic.py` 写出的 provenance 只声明：
- `"validation_gt_used": False`
- `"novel_full_train_gt_used": False`

这两项都不覆盖“support 场景整幅 GT 被使用”这一事实。`build_dual_teacher_anchor_targets_v4.py` L117–121 只校验这两个字段为 False 就放行，因此“provenance 断言通过”不能作为 support 预算合规的证据。

---

## 3. support_only_H.py 的两个口径缺陷（证据 D）

文件：`/duqifei/duqifei/chk_pdcat/support_only_H.py`（副本在 `output/PDCAT_camera_ready/support_only_H.py`，内容一致）

### 3.1 读整幅 support-scene GT

- L61：`evp = os.path.join(EV, sid + ".npz")`
- L62：`gtp = os.path.join(GT_ROOT, sid, "segment200.npy")`
- L68：`seg = np.load(gtp).reshape(-1).astype(np.int64)`
- L72–75：`gt` 由整幅 `seg` 映射到 57 类空间
- L76–79：`v = valid & (top1 >= 0) & (top1 < K)`，`idx = gt[v] * K + top1[v]`

这与第 2 节同一问题：读的是训练集 `train/sceneXXXX_YY/segment200.npy` 的全场景 GT。

### 3.2 precision 的 FP 分母丢掉背景/未选类行

- L79：`bc = np.bincount(idx, minlength=(K + 1) * K).reshape(K + 1, K)[:K]`
- L95：`pred_tot = cm.sum(0)`
- L97：`prec = np.where(pred_tot > 0, diag / np.maximum(pred_tot, 1), np.nan)`

`gt` 为 `K` 的行（背景/未选类）在 `reshape(K+1, K)[:K]` 时被整行丢弃；`pred_tot` 只统计“预测落在 57 个类上”的点。预测到背景/未选类的点不再计入 FP，precision 被系统性抬高。上轮 `supH.log` 第一次运行正是在这里报错（`np.bincount(idx, minlength=K*K).reshape(K,K)`，size 3304 无法 reshape 成 57×57），改成 `(K+1)*K` 后直接切掉最后一行，属于为跑通而改变分母口径。

### 3.3 五折实际结果（本轮直读 `supH.log` / `support_only_H.json`）

- 每折 support 行数 225；五折并集 `union_support_scenes 691`。
- **225 是 225 条 unique 的 class-scene registration（part-level 路径），不是 225 个 base scene。** 本轮在服务器上统计：五份 5-shot 列表均为 `lines=225 unique=225 dup=0`（`cut -f2 | sort -u`），说明同一 fold 内没有重复的 scene path；1-shot 列表为 `lines=45 unique=45`。不同 fold 之间、以及同一 base scene 的不同 part（`_00/_01`）仍可能被重复登记，五折并集 691 即由此而来。
- 因为每折 225 条路径无重复，`support_only_H.py` L52-55 的“同折重复累加”风险在本轮数据上不成立；但跨 fold 的 691 与单折 225 不是同一口径，正文不能互换。
- 去重实现差异：ScanNet++ 的 `calibrate_f2_crossfit_pp_v2.py` L28-38 `load_support_scenes` 用 `scenes = set()` 收集，并 `rel.split("/")[-1].split("_")[0]` 截掉 `_00/_01` 后缀后去重；ScanNet200 的 `calibrate_f2_crossfit_v2_isotonic.py` 的 `load_support_scenes` 定义在 L31，本轮未读函数体，但其调用点（L109 之后）直接把 `sc` 用于 `f"{sc}.npz"` 与 `gt_root/sc/segment200.npy`，说明 `sc` 必须是 part-level 名称（否则证据文件不存在），因此大概率**未**像 pp 版那样截断后缀去重。两数据集的去重口径可能不一致，主文不应把“225”抽象成统一场景数。
- 逐折选出的类数：24 / 26 / 25 / 25 / 26（主文 L184 的 “24–26” 与此一致）。
- 与部署 22 类的差集：
  - fold10：`sup_only [16, 29]`
  - fold20：`sup_only [16, 29, 30, 43]`
  - fold30：`sup_only [16, 29, 30]`
  - fold40：`sup_only [16, 29, 43]`
  - fold50：`sup_only [16, 29, 30, 43]`
  - 所有折 `cfg_only []`（部署 22 类全部被包含）
- 名称映射（`support_only_H.py` L28–34 的 `NAMES57`）：16=couch，29=towel，30=tv，43=plant。
- 因此主文 L184 “Two classes that the support-only estimate additionally flags (couch and towel)” **只在 fold10 成立**；fold20/30/40/50 还多出 tv、plant。

---

## 4. H 的真实来源与时间线

### 4.1 部署 H 来自整训练集 GT 审计

- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.json`：顶层键 `scenes=1200`、`classes`（[本轮直读]，JSON 直接解析）。
- `chk_h.py`（副本于 `output/PDCAT_camera_ready/chk_h.py`）把审计选出的集合与配置 `target=[12,14,15,16,17,21,23,25,26,27,29,33,34,36,37,39,46,50,53,54,55,56]` 比较，并打印 `matches_config_ids`；脚本目的是确认“配置=审计选择”。
- `chk_h2.py` 进一步打印 `cfg==audit` 与 `support==audit`，说明上轮的验证目标是“审计选择 = 部署配置”，support-only 只是补充对照。
- 主文 L310 自述：“The instance-teacher audit finds that 28 of 45 novel classes have precision below 0.5. Among them, the 22 classes meeting the mass threshold in Eq. (5)...” —— 这也与“H 由训练集审计定出”一致。
- 文件 mtime：`audit_train_rerun_20260911.json` 为 2026-09-14 17:24；`support_only_H.py` 为 2026-11-09 16:50（本轮当天）。部署配置（`configs/` 下 k1/k5 系列）为 2026-08-28 至 09-23。**support-only 复核晚于部署约 8 周，属事后重构，不可能是定义来源。**

### 4.2 主文 L184 的推理问题（原文与事实对照）

原文：“Evaluated fold by fold against support annotations, Eq. (5) selects 24–26 classes, and all 22 classes used in every reported run are selected in all five folds. Two classes that the support-only estimate additionally flags (couch and towel) are retained rather than suppressed, which makes the operating set a conservative subset of the support-only selection. Hence H is determined by support annotations together with label-free prediction counts...”

问题：
1. “against support annotations” 与第 2/3 节事实不符：用的是整幅 support-scene GT，且 precision 分母丢背景行。
2. “Two classes” 与五折输出不符：只有 fold10 是 2 个；其余折 3–4 个，且包含 tv/plant。
3. “subset ⇒ determined by” 是逻辑跳跃：部署集合先由整训练集审计定出；support-only 只能说明“部署集合被逐折估计包含”，不能反推定义来源。
4. 即便 support-only 完全合规，也改变不了“部署 H 由 full-GT audit 定出”这一历史事实。

### 4.3 建议的如实表述（供主 agent 采用）

- 部署 H：由 `audit_train_rerun_20260911.json` 的 1,200 场景训练集 GT 审计（instance-teacher precision < 0.5 且预测点数 ≥ 2×10^5）确定；该审计使用完整训练集标注，不是 support-only。
- support-only 复核：作为事后补充，逐折在 225 个 support 场景上重算，得到 24–26 类；部署 22 类全部包含在内，但复核本身使用整幅 support-scene GT（含未注册类），且 precision 分母未计背景预测，因此**不能作为 K-shot 预算合规证明**，只能作为“部署集合偏保守”的诊断。
- 删除 “Hence H is determined by support annotations” 的因果结论，改为事实陈述加限制。

---

## 5. 需要收窄的 annotation 表述（逐行）

| 行 | 现文（关键短语） | 事实 | 建议 |
|---|---|---|---|
| L32 | “uses existing teacher predictions without additional annotations” | 未新采集人工标注，但离线校准/H 使用了基准已有训练集 GT | 改为 “without new human annotation; the offline stage uses the benchmark's existing training labels” |
| L53 | “requires no additional annotations” | 同上 | 同上，或改为 “introduces no new annotation effort” |
| L57 | “with no new labels” | 指未新采集标签时可保留，但需避免暗示 label-free | 改为 “without collecting new labels”，并注明纯度在训练集 GT 审计上测量 |
| L58 | “with no extra annotations” | 同上 | 同上 |
| L175 | “consume only support annotations ... no training-scene label enters anchor construction” | 校准读取 support 场景整幅 train GT（含未注册类） | 改为 “use the full ground truth of the support scenes (including non-support classes), not K-shot patch masks” |
| L182 | “against their support annotations, and no other labels are involved”；“225 support scenes of the current fold” | 同上；且 H 部署值非此路径定出；“225”是 registration 行数，unique scene 数未测 | 删除 “no other labels”；明确整幅 GT；改为 “225 class-scene registrations per split”（或补测 unique scenes 后写实测值） |
| L184 | “Hence H is determined by support annotations...” | 部署 H 来自 1,200 场景 full-GT audit；support-only 为事后复核且口径不合规 | 改为第 4.3 节事实陈述；删除 subset 因果 |
| L230 | “the 225 support scenes of a fold”；“replayed without access to any further external annotation” | 225 非 unique scenes；可重放依赖缓存的教师证据与整幅 GT 派生的校准表 | 改为 “225 class-scene registrations per split”；“replayed from cached teacher evidence and the released configuration; it requires no new annotation collection, but the offline stage is not label-free” |

另：L230 “The released configuration records ...” 目前没有对应可交付 archive（见第 7 节），应改为 “We will release ...” 或删去 “released”。

---

### 5.1 1-shot 与 5-shot 不能共用一个“225”

- 5-shot：`sc200_regis_5_{10,20,30,40,50}.txt`，每份 225 行（5×45 class-scene registrations）。
- 1-shot：`configs/` 下有独立的 `f2_anchor_v2a12_k1_regis{1..5}_k1calib_20260920.py`，校准目录为 `calibration_v2_k1fix/regis{1..5}.json`（5 份，约 35–37 KB），说明 1-shot 走单独的校准表。
- 1-shot 的 support 列表为 `sc200_regis_1_<seed>.txt`；本轮确认五份均为 `lines=45 unique=45`（每折 45 条 registration）。
- 主文 L224/L230 的 “225 support scenes” 只适用于 ScanNet200 5-shot 的 registration 计数；不能推广到 1-shot，也不能推广到 ScanNet++（GFS30/18 novel 类，独立 `calibration_v2/regis*.json` 与 `calibrate_f2_crossfit_pp_v2.py`）。

---

## 6. 成本数字核验表

### 6.1 本轮已核实（[本轮直读]）

来源：`/duqifei/duqifei/chk_pdcat/anchor.log`、`anchor_stats.py`、`anchor_stats_v2c.json` 生成逻辑、`audit_train_rerun_20260911.json`

| 主文数字 | 证据 | 判定 |
|---|---|---|
| 174.35M supervised training points | 五折均 `points=174,350,109` | 一致 |
| 4.07M anchors on average | 4,117,620 / 3,853,998 / 4,184,994 / 4,246,295 / 3,938,116，均值 4,068,205 | 一致 |
| 3.85M–4.25M across folds | 最小值 3,853,998，最大值 4,246,295 | 一致 |
| 2.2–2.4% coverage | 2.36/2.21/2.40/2.44/2.26% | 一致 |
| 2.09M anchors in 22 high-noise classes | 2,231,172 / 2,057,604 / 2,020,815 / 2,241,744 / 1,878,274，均值 2,085,922 | 一致 |
| 0.09M long-tail anchors | 325,342 / 3,996 / 23,986 / 18,181 / 78,952，均值 90,091 | 一致 |
| as few as 4.0k in one fold | 3,996（regis2） | 一致 |
| 22 classes in H | `chk_h.py` target 22 个；`support_only_H.py` CFG 22 个；五折 `cfg_only []` | 一致 |
| 1,200 audit scenes | JSON `scenes=1200` | 一致（但与 L230 的 1,201 冲突，见 6.2/6.3） |
| 872 MB per bank | `du -sb` 五份：873,725,126 / 873,725,125 / 873,725,176 / 873,725,146 / 873,725,126 bytes（≈873.7 MB decimal、833.3 MiB） | 与 “872 MB” 相差 0.2%，可视为同一量级；建议正文写 “~874 MB (873,725,126 bytes)” |
| 4.4 GB for five banks | 五份合计 4,368,625,699 bytes ≈ 4.37 GB decimal | 一致（四舍五入 4.4 GB） |
| bank 场景数 1,201 | 每个 bank 目录 1202 条目 = 1201 个 scene npz + `manifest.json`；manifest `n_scenes=1201` | 一致 |
| manifest 存在 | 五折 `f2_anchor_isb_regis{1..5}_v2c/manifest.json` 均存在（184,409 bytes/份） | 一致；字段见 7.4 |
| calibration CPU-only | 脚本仅 import argparse/json/sys/collections/pathlib/numpy，无 torch/cuda | 代码路径层面支持；**无运行日志直接记录 device** |

### 6.2 本轮未能复核（[未复核]，明确未知）

| 主文数字 | 现状 | 恢复连接后的最小核验命令 |
|---|---|---|
| 1,201 training scenes | bank/manifest 为 1,201；审计 JSON 为 1,200；少 1 个场景，具体场景未知 | `wc -l` 训练 split；审计 log 中查 skip/missing；核对 bank 目录文件数 |
| 86.7M valid points | 未找到计数日志；唯一可定位的 Open3DIS 计数是 `launch_logs/audit_train_open3dis.log` 的 `valid_points=146,710,897`（1201 场景、overall precision 0.261），与 86.7M 不等；52.6%×174.35M≈91.7M 也不等，定义未知 | 汇总 `point_evidence_v4/isb/train/*.npz` 的 `valid.sum()` 与 `n_vertices`，区分全点/已标注点分母 |
| ~30 s to build one bank | 无计时日志；本轮未读到任何记录 bank 构建时长的日志，属上轮记录/主文自述 | 查构建 log；或看单 bank 目录 1,201 个 npz 的 mtime 跨度（若为单进程顺序写，跨度≈构建时长） |
| teacher inference wall time | 未找到计时日志；`audit_train_open3dis.log` 只有场景进度与统计，无起止时间/耗时 | 查 `dual_teacher_v4/launch_logs*`、`audit_verification_20260911`、evidence 目录首末 mtime；查 nohup/slurm 日志起止 |
| teacher inference hardware | 论文只说 Phase 2 单 A800；离线教师用几张卡、是否同机未知 | 查 dump 脚本/启动脚本的 `CUDA_VISIBLE_DEVICES`、日志中的 `nvidia-smi`/device 行 |
| ECE 0.204 | 未复算 | 见 `b_confidence_v4_isb.json` 或审计脚本输出 |

### 6.3 1200 / 1201 / 1200 audit 的差别（目前能确定的）

- 论文 L230：1,201 training scenes。本地台账也记录 `D_train=1201`：`C:/Ai/a800/新方法/双教师/实验记录_完整版_20260819.md` L101、`实验记录_完整版_v2_20260819.md` L119（[本轮直读本地文件]）。
- `audit_train_rerun_20260911.json`：`scenes=1200`。
- ScanNet200 官方 train split 为 1,201 个 scan；因此审计少覆盖 1 个场景，但**缺失场景及原因本轮未知**（log 未读）。这不影响“审计使用完整训练集标注”的定性，但若正文写 1,201 而审计只用 1,200，应注明“1,200/1,201 可审计场景”，或补齐后再写。
- 上轮 `support_only_H.py` 的 225 是**每折 support 条目数**，五折并集 691 个场景；不要把 225 当成“只碰了 225 个场景的标签”。

---

## 7. 归档可交付性（teacher identities / checkpoints / projection / anchor config）

### 7.1 现状（[本轮直读] 顶层列表 + manifest + cfg）

`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/` 顶层未见 `release/`、`archive/`、`supplementary/` 目录；可见的是 `configs/`、`calibration_v2/`、`calibration_v2_k1fix/`、`f2_anchor_isb_regis{1..5}_v2c/`、`f2_anchor_isb_regis{1..5}_v2c_k1calib/`、`audit_train_rerun_20260911.json/.log`、`open3dis_fc2scannet200_v3.yaml` 及 dump/build/verify 脚本。

本轮已定位：
- **Phase-1 student checkpoint**：`work2/cfg_regis1.py` L64 `backbone_weight = './exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth'`（相对 HOP3D 根；绝对路径经 exp 符号链接到 `/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/...`）。路径可定位，文件存在性与 sha256 未核。
- **RegionPLC 3D VLM 权重**：`cfg_regis1.py` L63 `vlm_3d_weight = './pretrain_weights/sparseunet32_636.pth'`；实体 `/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth`，120,892,450 bytes，mtime 2025-05-14 18:38。路径+大小已确认，sha256 未算。
- **Bank manifest**：五折 `f2_anchor_isb_regis{1..5}_v2c/manifest.json` 均存在（184,409 bytes/份）；`n_scenes=1201`、`anchor_points` 与 `anchor.log` 一致、`total_points=174,350,109`、`scene_set_sha256=995d9cda…`、`calibration_sha256=b9265f17…`；`label_provenance` 字段为 regionplc/open3dis “prediction fields only”、base “left to native HOP3D dataset”、`validation_gt_used=false`、`novel_full_train_gt_used=false`。**该 provenance 不声明 calibration 使用 support 场景整幅 GT**，只通过 `calibration_sha256` 绑定校准表。

仍缺失：
- **Open3DIS（instance teacher）checkpoint 与模型配置**：`open3dis_fc2scannet200_v3.yaml` 只是 198 fc→GFS57 的类映射/解码表（55/198 fc 落入 GFS57），不是 proposal/rescoring 模型配置；未找到权重路径。
- **Projection 独立配置**：RegionPLC 投影走 HOP3D trainer `extract_3d_vlm_proto`（`dump_regionplc_train_keyed_v1.py` L164；L153 per-regis prototype extraction），由 `vlm_3d_weight` 驱动；cfg 中没有 CLIP 文本塔名称/版本或 projection 参数文件。
- **教师推理 wall time / 硬件日志**：只找到 `launch_logs/audit_train_open3dis.log`（1201 场景、valid_points=146,710,897、overall precision 0.261），无起止时间/耗时/GPU 字段。
- **Bundle 级 README + sha256 清单**：不存在。
- **“released” 的发布落点**：未核（PDCAT 是否收 supplementary 未知）。

### 7.2 本轮已拷出的 partial artifact 包

本地目录：`C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/repro_artifacts_partial/`

| 子目录 | 内容 |
|---|---|
| `support_lists/` | `sc200_regis_5_{10,20,30,40,50}.txt`（各 225 行/225 unique）、`sc200_regis_1_{10..50}.txt`（各 45 行/45 unique） |
| `calibration_v2/` | 5-shot 校准表 `regis1..5.json`（5 份） |
| `calibration_v2_k1fix/` | 1-shot 校准表 `regis1..5.json`（5 份） |
| `banks_manifest/regis{1..5}/manifest.json` | 五折 bank manifest（各 184,409 bytes） |
| `configs/` | `work2/cfg_regis1..5.py`、`f2_anchor_v2a12_k1_regis{1..5}_k1calib_20260920.py`、`f2_anchor_v2a12_k5_regis2_20260828.py`、`open3dis_fc2scannet200_v3.yaml` |
| `audit/` | `audit_train_rerun_20260911.json/.log`、`support_only_H.py/.json`、`chk_h.py`、`chk_h2.py`、`anchor_stats.py`、`anchor_stats_v2c.json`、`supH.log`、`anchor.log` |
| `scripts/` | `calibrate_f2_crossfit_v2_isotonic.py`、`calibrate_f2_crossfit_pp_v2.py`、`build_dual_teacher_anchor_targets_v4.py`、`build_dual_teacher_anchor_targets_pp_v1.py`、`dump_regionplc_train_keyed_v1.py`、`dump_regionplc_train_keyed_pp_v1.py` |

**未拷到（scp 通道在最后 3 个文件处关闭，按“失败一次即停”未重试）**：`hop3d_extensions.py`、`gfs_class_space_v4.py`、`gfs_class_space_pp.py`（仍在服务器 `dual_teacher_v4/` 下）。教师大权重（`sparseunet32_636.pth` 120 MB、phase-1 `model_best.pth`）与数据未拷。

### 7.3 建议立即归档的小文件（精确路径，供主 agent 拷贝）

支持集与类别空间：
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_10.txt`
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_20.txt`
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_30.txt`
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_40.txt`
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_50.txt`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/gfs_class_space_v4.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/gfs_class_space_pp.py`

校准表与阈值：
- `/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/calibration_v2/regis1.json` … `regis5.json`（5 个，约 42–49 KB）
- `/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/calibration_v2_k1fix/regis1.json` … `regis5.json`（1-shot 用，约 35–37 KB）

审计与统计：
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.json`（约 26 KB）
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.log`（约 9.5 KB）
- `/duqifei/duqifei/chk_pdcat/support_only_H.py`
- `/duqifei/duqifei/chk_pdcat/support_only_H.json`
- `/duqifei/duqifei/chk_pdcat/chk_h.py`、`chk_h2.py`
- `/duqifei/duqifei/chk_pdcat/anchor_stats.py`、`anchor_stats_v2c.json`
- `/duqifei/duqifei/chk_pdcat/supH.log`、`anchor.log`

构建与训练配置：
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/configs/` 下所有 `f2_anchor_*_k1_*` 与 `f2_anchor_*_k5_*`（尤其 `f2_anchor_v2a12_k1_regis{1..5}_k1calib_20260920.py`；`work2/cfg_regis1.py` 为 anchor_stats 的实际输入）
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/open3dis_fc2scannet200_v3.yaml`（疑似 Open3DIS 配置，未核内容）
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/calibrate_f2_crossfit_v2_isotonic.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/calibrate_f2_crossfit_pp_v2.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/build_dual_teacher_anchor_targets_v4.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/build_dual_teacher_anchor_targets_pp_v1.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/dump_regionplc_train_keyed_v1.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/dump_regionplc_train_keyed_pp_v1.py`
- `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/hop3d_extensions.py`

### 7.4 缺失项（必须补，否则不能写 “released configuration records ...”）

1. **Open3DIS 权重路径/版本/下载来源**（RegionPLC 权重与 phase-1 ckpt 已定位，但 Open3DIS 仍无）。
2. **Projection 参数**：CLIP 文本塔模型名/版本、point-splat 投影参数；目前只能从 `extract_3d_vlm_proto` 代码路径复现，配置不可复现。
3. **教师推理 wall time / GPU 日志**：离线成本表缺这一项就无法回答 reviewer 的 “actual recoverable wall time and hardware”。
4. **sha256 清单**：VLM 权重、phase-1 ckpt、bank 目录的校验和均未生成；manifest 只绑定 calibration 与 scene set。
5. **Bundle README / 目录结构说明**：不存在，需新建。
6. **missing scene 的核对**：审计 1,200 缺哪一景仍未定位。

---

## 8. 本轮未复核项（明确未知）

- ~30 s bank 构建时间：无计时日志。
- 86.7M valid points 的定义：唯一可定位的 Open3DIS 计数是 146,710,897（audit 日志），与 86.7M 不等。
- 教师推理的实际 wall time、GPU 数、机型（仅知 Phase 2 为单 A800）。
- `open3dis_fc2scannet200_v3.yaml` 是否为实际使用的 proposal/rescoring 配置（从内容看是类映射/解码表，不是模型配置）。
- PDCAT 投稿系统是否接收 supplementary / artifact，从而 “released” 是否有落点。
- `audit_train_rerun_20260911.log` 中缺失的 1 个场景是哪一个（bank/manifest 为 1,201，审计为 1,200）。

---

## 9. 复现/补证命令（均只读）

说明：下列命令中 bank du、support unique、manifest 检查已在第二轮执行，结果见第 6/7 节；保留命令供复核。

```bash
# 0) 225 是 registration 还是 unique scene
for f in /duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_*.txt; do
  echo "$f lines=$(wc -l < "$f") unique=$(cut -f2 "$f" | sort -u | wc -l) dup=$(cut -f2 "$f" | sort | uniq -d | wc -l)"
done
ls /duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_1_*.txt 2>/dev/null | while read f; do
  echo "$f lines=$(wc -l < "$f") unique=$(cut -f2 "$f" | sort -u | wc -l)"
done

# 1) 训练集场景数与缺失场景
ls /datasets/public/ScanNet200/train | wc -l
grep -nE "MISSING|skip|missing" /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.log

# 2) 86.7M 口径
python3 - <<'PY'
import glob, numpy as np
tot_v = tot_n = 0
for f in glob.glob('/chencen005/users/duqifei/open3dis_cache/point_evidence_v4/isb/train/*.npz'):
    d = np.load(f)
    tot_v += int(d['valid'].sum())
    tot_n += int(d['n_vertices']) if 'n_vertices' in d else len(d['top1'])
print('files', len(glob.glob('/chencen005/users/duqifei/open3dis_cache/point_evidence_v4/isb/train/*.npz')),
      'valid', tot_v, 'n_vertices', tot_n)
PY

# 3) bank 体积与构建时间
du -sb /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis{1,2,3,4,5}_v2c
for d in /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis{1,2,3,4,5}_v2c; do
  echo "$d"; ls "$d" | wc -l
  ls -l --time-style=+%s "$d" | awk 'NR>1{print $6}' | sort -n | awk 'NR==1{print "first",$1} END{print "last",$1}'
done

# 4) manifest / 归档
find /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4 -maxdepth 2 -iname "*manifest*" -o -maxdepth 2 -iname "*.json" | head -50
find /duqifei/duqifei/fewshot/HOP3D -maxdepth 2 -iname "*release*" -o -maxdepth 2 -iname "*archive*"

# 5) 教师推理日志与硬件
ls -la /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/launch_logs*
grep -rnE "CUDA_VISIBLE_DEVICES|device|cuda" /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/launch_logs* 2>/dev/null | head -30
```

---

## 10. 附：本轮直接读到的关键原文（最小集）

1. `calibrate_f2_crossfit_v2_isotonic.py` L125–133、L156–160、L178–186、L201–206（见第 2.1 节）
2. `calibrate_f2_crossfit_pp_v2.py` L101–102、L135–136、L162（见第 2.2 节）
3. `scannet.py` L265–271、L338–340（见第 1 节）
4. `support_only_H.py` L61–68、L79、L95–97（见第 3 节）
5. `supH.log` 五折 `selected` 与 `sup_only` 行（见第 3.3 节）
6. `anchor.log` 五折 `points=174,350,109`、`anchors=...`、`highnoise=...`、`longtail=...`（见第 6.1 节）
7. `audit_train_rerun_20260911.json` 顶层 `scenes=1200`（见第 6.2/6.3 节）
8. `build_dual_teacher_anchor_targets_v4.py` L117–121 的 provenance 校验（见第 2.3 节）
