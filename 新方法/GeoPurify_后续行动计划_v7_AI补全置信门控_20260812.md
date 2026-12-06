# GeoPurify 适配方案：后续行动计划（v7 = AI 补全 VLM 置信门控 + v6 稳定性确认）

> 日期：2026-08-12
> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md`（P0–P6 流程）及两轮实验结果
> 前置文档：
> - `GeoPurify_P0预注册诊断结果_20260812.md`（P0 通过）
> - `GeoPurify_P1P3_PAP-C仲裁器结果_20260812.md`（路线 C 未过门槛）
> - `GeoPurify_路线B_VLM特征净化结果_20260812.md`（路线 B 负结果）
> - `GeoPurify_P0-P1-路线B_汇总与最终建议_20260812.md`（四重确认、最终建议）
> - `D:\AI\A800\newmethod\GFS_VL_UCGRA_V6_HARD_PARTICIPATION_RESULT_20260810.md`（v6 配套）
> 硬件：a800 服务器，可用 GPU 3/5/7；SSH 网络慢（命令等待 >120s）；长任务用 `wait_remote_experiment.py` 阻塞等待

---

## 0. 决策摘要

1. **净化路线（PAP-C 仲裁器 / 路线 B / 有界路线 C）已被四重独立证据确认到机制上限**，不再继续调参或重跑；
2. **下一个（也是当前证据体系内唯一低风险的）杠杆 = AI 补全置信门控（源头治理）**：
   class_wrong 污染主体是低 VLM 置信的 AI 补全（vlm_novel_prob 中位数 0.10），
   在 AI 补全赋值处加"VLM Novel 支持下限"（frozen logits，默认 OFF，floor=0 时与基线逐位一致）；
3. **已有离线证据支持**（794 万 AI-Novel 逐点记录实测）：floor=0.08 → precision 51.05%→54.16%、
   misfilter 6.3%、类错清除 40.7%、净收益 +54.5 万；floor=0.10 → precision 54.67%、misfilter 10.1%、
   类错清除 49.8%、净收益 +60.9 万；
4. **执行路径**：S1 离线门控分析（CPU，现有 npz）→ S2 实现 + smoke（不变量）→
   S3 冻结 full audit（312 scenes，GPU3）→ 决策门 G1 → S4 matched full20（GPU 3/5/7，~3.5h/个）
   → 决策门 G2（P6 验收线 ΔB≥-0.002 且 (ΔN≥+0.003 或 ΔHM≥+0.003)）；
5. **并行独立项**：v6 Hard Participation 多 seed 稳定性确认（首个方向为正的机制，+0.0007 需确认非噪声）；
6. **长期路线**（单独立项，不在本轮）：Sonata 式自监督几何 teacher 提供干净标签源。

---

## 1. 当前情况分析

### 1.1 两轮实验完成状态（证据链总表，全部实测）

| 阶段 | 内容 | 结果 | 判定 |
|---|---|---|---|
| P0 预注册诊断 | 312 scenes / 34.22M 点冻结审计 + 794 万 AI-Novel 逐点证据 | 证据分辨力 / 操作点净收益 / 通道关联 | **通过（GO）** |
| P1（路线 C 规则式仲裁器） | 邻居投票纠正 + energy 回退（625 配置扫描） | precision 51.05→52.36%、类错纠正率 2.2%、B2N 回退 7.5% | **未过 P3 门槛** |
| 路线 B（VLM 特征净化） | GeoPurify 式特征平滑（raw-PTv3 亲和，T=1/3） | precision 51.05→50.98%（反降） | **负结果** |
| 有界路线 C | CORRECT-only + 强 B2N 回退 | precision 最高 63% 但 misfilter 50.7%、recall 73%→37% | **负结果** |
| 置信门控（离线变体） | vlm_novel_prob < thr 移除（P1 消融） | thr=0.08/0.10：precision 54.2%/54.7%、misfilter 6.3%/10.1% | **唯一方向为正的离线杠杆** |
| v6 Hard Participation full20 | 适配器修正写 hard（配套通道） | ΔB/ΔN/ΔHM 全 +0.0007（方向为正，幅度在噪声带内） | 未达 ΔHM≥+0.003 验收线 |

### 1.2 四重独立证据确认的统一根因

```text
污染主体 = class_wrong（148 万，占 AI-Novel 的 18.7%），VLM 置信中位数 0.10，
          整块区域被标同一错误类（连贯误标，97.7%），100% 直接写 hard
          （硬监督 553.8 万点中 26.8% 是类错污染）。

"正确类"信息不存在于任何可用证据（全部与产生错误的 VLM/AI 同源）：
  ① 邻居投票纠正（路线 C）：纠正率 2.2% → precision 提不动；
  ② VLM 特征净化（路线 B）：平滑对 prototype 匹配近似等变 → 决策不变，precision 反降；
  ③ VLM 置信门控 / 有界 C：提 precision 必伤 recall/misfilter → 非免费；
  ④ 门槛矛盾：纠正型（保 recall）只修 2% 类错；移除型（提 precision）必伤正确点。
```

### 1.3 服务器与资产状态（2026-08-12 核实）

```text
GPU 3/5/7 空闲（0% util），无训练/审计进程，日志目录无新任务。
全部输出已持久化：
  exp/scannet200/geopurify_p0_heldout_full_k5_regis1_20260812_run1/
      geopurify_p0_records.npz（826MB）+ diagnosis/analysis JSON + 冻结审计
  exp/scannet200/geopurify_p1_capture_heldout_full_k5_regis1_20260812_run1/
      geopurify_p0_records.npz（984MB，含邻居投票字段）
      + arbitrator_gates / confidence_gate_variant / correct_only_variant / composition
      + geopurify_routeC_bounded_v1.json
  exp/scannet200/geopurify_routeB_strong_full_k5_regis1_20260812_run1/
      geopurify_p0_records.npz（986MB）
代码（均已就位，默认 OFF，不影响既有实验）：
  pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py（P0/P1 诊断）
  novel_adapter_v3u_fusion_trainer.py（邻居存储 + 路线 B 净化，config-gated）
  scripts/analyze_p1_arbitrator.py / _composition / _confidence_gate / _correct_only
```

### 1.4 项目主线（UCGRA v1–v6）状态（补充背景）

```text
strict V3U baseline            : 0.6768 / 0.3309 / 0.4037 / HM 0.4445
v3 fusion full20（no-op 对照） : 0.6767 / 0.3310 / 0.4038 / HM 0.4445（持平）
v6 hard participation full20   : 0.6775 / 0.3316 / 0.4044 / HM 0.4452（+0.0007 四项全正，
                                 第一个方向为正的机制，但低于 ΔHM≥+0.003 验收线）
v4/v5 失败根因：adapter 净信号太小（隔离后 +1.6k novel benefit）；训练通道太窄；
v5 Part A（AI 后置校验）失败：AI harm 是"弄丢正确 Novel 标签"（方向 2），事后过滤无法分离。
```

**综合判断**：项目已系统性地排除"适配器修正"与"净化 AI 输出/输入"两个大类；
v3 文档 §8 结论 4（"瓶颈在 VLM 语义质量"）被全部实验证实。
下一步的唯一短期现实杠杆是**减少 AI 补全阶段本身的噪声生成**（置信门控），
它不依赖"正确类"信息（只做 membership 闸门）、不破坏任何既有代码路径（默认 OFF）。

---

## 2. v7 方案：AI 补全 VLM 置信门控（源头治理）

### 2.1 机制定义

AI 补全（`target_calibrate_from_vlm_ret` 的 Adaptive Infilling）当前仅以
`max_similarity >= ai_thresh(0.9)`（与**场景内 prototype** 的余弦相似度）决定是否把
-1 点赋为 Novel 类。场景 prototype 本身可被污染锚点拉偏（v5 Part A 已证实），
且**完全不参考该点自身的 VLM 置信**——这正是 class_wrong 点（VLM 置信中位数 0.10）
能通过赋值的原因。

v7 在赋值条件上加第二道闸门：

```text
新条件：AI 补全赋值  ⇔  (max_similarity >= ai_thresh)            # 原条件，不变
                     AND (vlm_novel_support >= floor)             # 新增
vlm_novel_support = softmax(原始 frozen VLM logits)[Novel 类].max()   # 逐点、冻结、support 无关
不满足 → 保持 -1（即"回退 ignore"，不进 hard / candidate / partial）
```

- floor=0 时新增条件恒真 → **与基线逐位一致**（配置默认 OFF / floor=0）；
- 只影响 AI 阶段的赋值；PS、候选构造、RCPL 逻辑、学生训练均不改；
- 证据来源：原始 VLM logits（`ret_dict["seg_scores"]`，已存在，零新增前向）；
- 这是**生成侧**闸门（在错误标签产生之前拦截），不是事后过滤。

### 2.2 为什么它与所有失败路线本质不同

| 已失败机制 | 依赖的信息 | 为什么失败 | v7 的不同 |
|---|---|---|---|
| 路线 C 邻居投票纠正 | 邻居 AI 标签（同源、自洽） | 连贯误标区邻居投回错类 | 不读邻居标签，只读点自身 frozen VLM 置信 |
| 路线 B 特征净化 | 几何亲和 + VLM 特征 | 平滑对 prototype 匹配近似等变 | 不改特征，只做赋值闸门 |
| v5 Part A 后置校验 | 干净锚点相似度 | harm 在方向 2（丢正确标签），事后无法分离 | 事前拦截低置信 Novel 赋值 |
| 有界 C / 置信门控（移除型） | 同上（事后） | misfilter 爆炸 / recall 暴跌 | 同样精度-召回权衡，但**先离线选操作点再进管道**（P0 §7 协议） |

**本质**：class_wrong 的充要信号链是"VLM 不确信 Novel（置信 0.10）+ 场景 prototype
污染（相似度 0.9+）"。v7 在链的**第一环**（VLM 置信）拦截，不触碰第二环（prototype），
因此不依赖"正确类"信息——它只回答"该点是否值得被 AI 赋为 Novel"。

### 2.3 已有离线证据（精确门控口径，794 万点实测）

P1 置信门控变体的 misfilter 率定义为"正确集被移除比例"（非移除集内占比），
净收益 = 类错清除 − 正确误滤（两者均为绝对点数）：

| floor | precision | in-set exact 占比 | 正确误滤率 | 类错清除 | 净收益（清除-误滤） |
|---|---:|---:|---:|---:|---:|
| 基线 | 51.05% | 73.22% | 0 | 0 | — |
| 0.05 | 52.72% | 70.90% | 3.2% | 24.1%（35.7 万） | **+22.8 万** |
| 0.08 | 54.16% | 68.58% | 6.3% | 40.7%（60.4 万） | **+34.7 万** |
| 0.10 | 54.67% | 65.80% | 10.1% | 49.8%（73.8 万） | **+32.7 万** |
| 0.15 | 56.07% | 59.68% | 18.5% | 65.6%（97.2 万） | +22.2 万（误滤已超限） |

**注意**：上表是"全集合事后移除"等价评估；真实上游门控只作用在 **AI 补全点**
（PS 输出 == -1，共 155.0 万点）上，精确门控扫描见 `GeoPurify_v7_AI补全置信门控实验结果_20260813.md` §2.2
（0.08 档：类错清除 51.5 万、正确误滤 21.1 万、净收益 **+30.4 万**、类错清除率 34.7%）。
门控不触碰 B2N FP（其全部来自 raw/PS 路径，infill 集合内 b2n=0）。

### 2.4 协议注意（首次触碰基线 AI 阶段）

- 既往 v1–v6 及 GeoPurify 两轮都保持"不修改 PS/AI 内部"不变量；
- v7 是**基线 AI 赋值条件的修改**，属于新实验线（不是 adapter 融合线），
  比较基准明确为：**gate OFF（floor=0）= 严格 V3U baseline，逐位一致**；
- 阈值选择只允许用 support/held-out 协议（v3 §8）：support 场景校准、
  held-out 场景评估，不读 GT 选阈值（诊断性 frozen audit 允许用 GT 评估，性质同 frozen audit）；
- 所有新配置默认 False/0，先 py_compile + 2-batch smoke 验证 floor=0 逐位一致再开全量。

---

## 3. 实验计划（预注册，分阶段 + 决策门）

### S1 离线门控分析（CPU 即可，无需 GPU）

用现有 `geopurify_p1_capture_.../geopurify_p0_records.npz`（984MB，含
GT/AI 标签/vlm_novel_prob/energy/邻居投票/channel 字段），在服务器上跑分析脚本：

```text
① 子集拆解：AI-Novel 点按来源拆分为「raw-VLM 保留」与「AI 补全(-1→Novel)」，
   分别统计 vlm_novel_prob 分布 → 验证门控作用面（预期：类错 84.9% 是低置信补全）；
② 逐类分析：45 个 Novel 类的门控操作点（类错清除率 / 正确误滤率 / exact recall 变化），
   识别薄/贴面类（backpack/dresser/mirror/picture/whiteboard）是否需要类条件阈值或豁免
   （GeoPurify picture −1.7 教训，v3 §6 风险 1）；
③ 操作点选择：按 P0 §7 协议在「误滤正确 ≤ 10%」约束下选 floor∈{0.05,0.08,0.10}，
   输出每档的 净收益 = 清除类错 − 误滤正确（必须为正才 go）；
④ 通道影响预估：门控后 hard 监督中类错占比（26.8% → ?）与 Novel hard 点数变化
   （recall 损失量级），给出对 mIoU-N 的定性预期。
交付：geopurify_v7_offline_gate_analysis.json + 分析脚本 scripts/analyze_v7_gate.py
```

### S2 实现 + smoke（不变量优先）

```text
实现（config-gated，默认 OFF）：
  novel_adapter_v3u_fusion_trainer.py 的 target_calibrate_from_vlm_ret 路径
  （original 与 adapted 两个 view 同时生效）：
    adapter_fusion_ai_vlm_floor = 0.0（默认）
    adapter_fusion_ai_vlm_floor_enable = False（默认）
  audit trainer 同步复刻，fusion_step_stats 新增：
    ai_vlm_floor_points / ai_vlm_floor_blocked（被拦截的补全点数）

smoke（2-batch，GPU3）不变量：
  floor=0 时 hard/checksum/candidate/partial 与基线完全一致（逐位对账）；
  floor>0 时：hard_target_changes（非 adapter 路径）= 0、candidate_count1_partial_violations = 0、
  origin alignment = 100%、被拦截点全部保持 -1（不进任何监督通道）；
  blocked 点数 > 0（机制真的生效，不是空跑）。
```

### S3 冻结 full audit（312 scenes，GPU3，单进程 ~10-30 min）

```text
配置：novel_adapter_ucgra_v3_heldout_val_audit_20260809.py 基座 + v7 开关
输出（gate ON vs OFF 对照）：
  ① AI-Novel 的 exact precision 51.05% → ?、in-set exact 占比、membership recall；
  ② hard 监督构成：类错 148 万 → ?（目标 ≥ 30% 清除）、正确误滤量（≤10% 约束）；
  ③ 通道关联：被拦截点进入 hard/candidate/partial 的占比（应为 0）；
  ④ 逐类报告：45 类各自的清除/误滤/recall 变化（薄类豁免验证）；
  ⑤ 与 v6 兼容性：若同时开 hard participation，被拦截点不会经 adapter 修正重新进入 hard。
```

### 决策门 G1（S3 后，预注册）

```text
通过 ⇔ 全部满足：
  G1a  净收益 > 0（P0 §7 口径，≤10% 误滤约束下）；
  G1b  类错清除率 ≥ 30%（floor=0.08/0.10 档离线已见 40-50%）；
  G1c  membership recall 降幅 ≤ 0.05（0.9026 → ≥ 0.85；薄类豁免生效则按类复核）；
  G1d  薄/贴面类误滤率 ≤ 15%（防 picture 式 −1.7 重演）；
  G1e  不变量全过（S2 清单）。
不通过 → 停止 v7，记录负结果；按 §6 风险表评估回退或转长期路线。
```

### S4 matched full20（GPU 3/5/7，单卡 ~3.5h/个，可并行）

```text
v7a：gate-only        （floor 取 G1 最优档，仅门控）
v7b：gate + v6 HP     （门控 + hard participation 配套，若 G1 通过且 v6 稳定性确认）
对照：strict V3U baseline（既有，不重跑）
协议：CUDA_VISIBLE_DEVICES=3|5|7、NUM_GPUS=1、seed 沿用 matched 协议、epochs=20、
      val/test batch=1；新 tag；wait_remote_experiment.py 阻塞等待；
      启动前确认 GPU 有负载（nvidia-smi util>0）再进入阻塞。
```

### 决策门 G2（P6 验收线，v3 §5.3 不变）

```text
接受 ⇔ ΔB ≥ -0.002 且 (ΔN ≥ +0.003 或 ΔHM ≥ +0.003)   （vs strict V3U baseline）
若 v7a/v7b 达标 → 进入论文表格候选 + 多 seed 确认（再跑 1-2 seed）；
若 v7b 达标而 v7a 不达标 → 证明"门控 + 通道"配套必要，v6 方向可继续放大；
若均不达标 → 诚实记录：AI 置信门控的 teacher 净化不足以改变学生最终指标，
  冻结该方向，转入 §7 长期路线（Sonata 式自监督 teacher 提供独立标签源）。
```

### S5 v6 稳定性确认（并行、独立）

```text
动机：v6 是第一个方向为正的机制（+0.0007 四项全正），但单次 run 在 ±0.005 噪声带内。
动作：同一 v6 配置再跑 2 个 full20（GPU 5/7），确认 HM 是否稳定 ≥ 0.4450；
      稳定 → 论文消融可用；不稳定 → 报告中注明"方向为正但幅度 < 单次噪声"。
```

---

## 4. 风险与回退

| # | 风险 | 等级 | 缓解 / 回退 |
|---|---|---|---|
| 1 | 门控降 membership recall（0.9026→~0.85），学生 Novel 监督减少，mIoU-N 反降 | 高 | G1c 设 recall 下限；S1 逐类分析先验；若 full20 反降，回退到更小 floor 或放弃 |
| 2 | 薄/贴面类正确点被误滤（backpack exact recall 已仅 3.1%） | 高 | S1 逐类操作点 + 类条件阈值/豁免设计；G1d 门槛；v3 §6 风险 1 的豁免机制 |
| 3 | floor 选在 0.08-0.10 档但"被移除点不全是补全点"（PS 保留路径也有低置信类错） | 中 | S1 ① 子集拆解先验证；若需要，v7 范围扩展为"PS 保留 + AI 补全"双路径门控（同配置开关） |
| 4 | 与 v6 hard participation 叠加后适配器修正把拦截点重新写回 hard | 中 | S3 ⑤ 专项核对；gate 在 adapter 修正之前生效，且 gate 对 original/adapted 两 view 同时拦截 |
| 5 | 单次 full20 噪声掩盖真实增益（±0.005） | 中 | G2 达标后多 seed 确认；不达标不宣称结论 |
| 6 | 门控只是把 hard 污染换成"无监督"（-1），学生吸收率仍是上界（HOP3D 教训） | 高 | 诚实定位：v7 目标是"减少 26.8% 错误硬监督"，若 mIoU 不动则证明学生端吸收才是主瓶颈，转学生端课题 |

---

## 5. 资源与时间预算

```text
S1 离线分析   ：服务器 CPU，~30 min（984MB npz 加载 + 分组统计）
S2 实现+smoke ：~1-2 h（含 py_compile、2-batch GPU3、逐位对账）
S3 full audit ：GPU3 单进程，~10-30 min
S4 full20 ×2  ：GPU 3/5（或 3/5/7），~3.5 h/个，可并行 → 半天内完成
S5 v6 确认 ×2 ：GPU 5/7，~3.5 h/个，可并行
总计：1 个工作日内可完成全部；全程 wait_remote_experiment.py 阻塞，不空跑。
```

## 6. 明确不做的事（防回归）

1. 不再调规则式仲裁器阈值 / 特征净化参数（两处均已到机制上限）；
2. 不跑"无门槛的 full20"（每次 full20 必须有预注册 G1/G2 依据）；
3. 不重新设计实验或换 seed/split/batch/评估脚本（matched 协议不变）；
4. 不在未通过 G1 时直接启动 S4；
5. 不把 v5 Part A（后置校验）与 v7 混淆重启——v5 已证事后过滤无法分离方向 2 harm，v7 是事前拦截。

## 7. 长期路线（本轮不执行，仅登记）

```text
Sonata 式自监督几何 teacher：在无标注部分（NB-Mix）微调 affinity（仿 GeoPurify 20 场景），
为邻居投票提供"干净标签源"（oracle 0.9997 证明几何信号足够，缺的只是干净来源）。
工程量：新 teacher 训练 + 特征缓存 + 仲裁器重设计，单独立项评估。
```

## 8. 附录：关键数字速查

```text
AI-Novel（known）        : 7,942,480    类错 1,482,786（18.7%）  B2N FP 2,404,948（30.3%）
exact precision          : 51.05%（v3 文档口径 51.5%，配置级差异）
硬监督（hard, Novel）    : 5,537,532   其中类错 26.8%（1,482,786，100% 直写 hard）
class_wrong 的 VLM 置信  : 中位数 0.10；84.9% < 0.3；正确点均值 0.52
证据 AUROC               : VLM 置信(类错) 0.817；energy(B2N) 0.763；组合 0.730/0.762；
                           oracle 邻居 GT 投票 0.9997
v6 full20                : 0.6775/0.3316/0.4044/HM 0.4452（Δ 全 +0.0007）
验收线                   : ΔB≥-0.002 且 (ΔN≥+0.003 或 ΔHM≥+0.003)
服务器                   : GPU 3/5/7 空闲；逐点记录 826/984/986MB 已持久化
```
