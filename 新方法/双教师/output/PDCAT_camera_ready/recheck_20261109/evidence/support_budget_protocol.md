# K-shot support 预算的正式协议核查（GFS-VL / HOP3D）

核查日期：2026-11-09。只读核查，未改代码、未跑训练、未访问 Overleaf、未读凭据。
核查对象：GFS-VL 正式论文、HOP3D 正式论文、HOP3D 官方仓库 README、服务器上的 ScanNet200 注册划分清单。
目的：判断官方协议是否**明文允许**校准阶段读取 support 场景的整幅（含未注册类）GT。

---

## 0. 一句话结论

- 正式协议把 K-shot support 标注定义为：**每个新类 K 个 support 样本，标签是该类专属（exclusive）掩码**（GFS-VL 第 3.1 节明文）。
- **没有任何一处明文允许**使用 support 场景中其他类（未注册类）的 GT；协议文字反而把 support 标签限定为该类二值掩码，并说明其余点被排除。
- 但论文也**没有一句"禁止"**使用其他标签。因此正确表述是「协议未授权/未涵盖整幅 scene GT」，而不是「协议明文禁止」。
- HOP3D 只说沿用 GFS-VL（"Following GFS-VL"），无独立定义、无额外授权。
- 服务器注册清单显示登记单元是 (类, 场景) 对、每场景只注册一个类，这是**数据清单推断**，不是协议文字。

---

## 1. 证据 A（明确规定）：GFS-VL 第 3.1 节 Problem Definition

**来源**
- 论文：Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model（GFS-VL），CVPR 2025；PDF 首页标注 `arXiv:2503.16282v2 [cs.CV] 20 May 2025`。
- 本地 PDF：`C:/Ai/a800/fewshot/GFS-VL.pdf`
- arXiv 摘要页（由 PDF 内标注的 arXiv ID 推得，未重新联网抓取）：https://arxiv.org/abs/2503.16282
- arXiv PDF（同上）：https://arxiv.org/pdf/2503.16282v2
- 官方代码仓库（PDF 署名与本地快照 README 佐证）：https://github.com/ZhaochongAn/GFS-VL
- 页码/section：PDF 第 3 页，§3.1 "Problem Definition"。

**中文解释**
新类数据集 D_novel 定义为 K-shot support 样本的集合：对每个新类 c，取 K 个 support 样本 X_c^k，并配以**专属标签** Y_c^k（exclusive labels）。也就是说，support 样本提供的标注是"该类自己的标签"，而不是该场景所有类的整幅标注。这是论文对"K-shot support example"的正式定义，不是从 loader 反推的。

**英文短摘录（仅关键半句）**
> "Each novel class c has K support samples {X_c^k} with exclusive labels {Y_c^k}."

**证据强度**：明确规定（论文正文的问题定义）。

---

## 2. 证据 B（方法实现，直接说明 support 数据形态）：GFS-VL §4.4 Novel-Base Mix

**来源**：同上 PDF；PDF 第 5 页，§4.4 "Novel-Base Mix"（式 10 所在段）。

**中文解释**
方法从 D_novel 随机采样一个 novel 样本后，**依据该新类的掩码裁出局部包围区域**再做 mix。这说明 support 数据在训练流程中被当作"该新类的局部点云 + 该类掩码"使用。该句是方法实现说明，但直接给出了 support 样本的形态，与第 3.1 节的"专属标签"定义一致。

**英文短摘录（仅关键半句）**
> "we crop the local bounding region based on the novel class mask"

**证据强度**：方法实现说明（与正式定义一致，可作为形态佐证，不等同于预算条款）。

---

## 3. 证据 C（补充材料，明确排除非该类点）：GFS-VL Supplementary Algorithm 1 与 §7

**来源**：同上 PDF；PDF 第 12 页（补充材料第 1 页），Algorithm 1 的输入注释与 §7 "Additional Details on Novel-Base Mix" 的 Step 1。

**中文解释**
算法把输入定义为"新类的点云"（novel_cloud）与"属于该新类的二值掩码"（novel_mask）；Step 1 说明裁剪时**只考虑新类物体区域，其余多余点被排除**。这与"support 标签仅覆盖注册类"一致，并进一步表明非该类点不进入 support 训练输入。

**英文短摘录（仅关键短语）**
> "# novel_mask: binary mask for points belonging to the novel class"
> "extraneous unnecessary points are excluded"

**证据强度**：方法实现说明（补充材料，措辞明确，但仍非"预算允许/禁止"条款）。

---

## 4. 证据 D（二手转述）：HOP3D 论文

**来源**
- 论文：Learning Hierarchical Orthogonal Prototypes for Generalized Few-Shot 3D Point Cloud Segmentation（HOP3D），ICME 2026；PDF 首页标注 `arXiv:2603.19788v1 [cs.CV] 20 Mar 2026`。
- 本地 PDF：`C:/Ai/a800/fewshot/outputs/hop同时长对比/hop3d.pdf`（另有官方项目页 PDF：https://fdueblab-hop3d.github.io/static/pdfs/ICME_2026_Paper_HOP3D.pdf）
- arXiv 摘要页（由 PDF 内标注推得，未重新联网抓取）：https://arxiv.org/abs/2603.19788
- arXiv PDF：https://arxiv.org/pdf/2603.19788v1
- 官方项目页：https://fdueblab-hop3d.github.io/
- 官方代码：https://github.com/fdueblab-HOP3D/HOP3D
- 本地 README：`C:/Ai/a800/fewshot/HOP3D_official_20260626/README.md`
- 页码/section：PDF 第 4 页，B. Main Results 的 "Datasets" 段与 "Implementation Details" 段。

**中文解释**
HOP3D 明确写"沿用 GFS-VL"构建模型与两阶段流程，Phase 2 在 1-shot/5-shot support sets 上微调；结果取五组随机 support set 的平均。全文**没有独立定义 support 标注范围**，也**没有任何"可使用整幅 scene GT 或其他类 GT"的表述**。官方仓库 README 同样只有训练/评测命令，无协议条款。

**英文短摘录（仅关键短语）**
> "Following GFS-VL"
> "fine-tune in Phase 2 on 1-shot/5-shot support sets"

**证据强度**：二手转述（把预算定义指向 GFS-VL，本身不构成额外授权）。

---

## 5. 证据 E（数据清单推断，非协议文字）：服务器注册划分文件

**来源**（只读）
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_1_10.txt`
- `/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/sc200_regis_5_10.txt`
- 同目录说明：`/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200/README.md`（仅描述目录结构与"few-shot 注册划分文件"，未定义标注预算）

**观测事实**
- `sc200_regis_1_10.txt`：45 行 = 45 个新类 × 1 个场景；45 个场景全部唯一。
- `sc200_regis_5_10.txt`：225 行 = 45 个新类 × 5 个场景；225 个场景全部唯一，同折内没有任何场景被两个类共用。
- 行格式：`<class_id> train/sceneXXXX_YY`。

**中文解释**
注册单元是 (类, 场景) 对，每类 K 个训练场景；同一折内每个 support 场景只对应一个注册类。因此"该场景还附带其他类的 GT"并不在注册信息里，使用它属于注册预算之外的标签使用。**注意：这是对数据清单结构的推断，不是论文或 README 的协议条款。**

**证据强度**：数据清单推断。

---

## 6. 证据强度汇总

| 结论 | 证据 | 强度 |
|---|---|---|
| 每个新类 K 个 support 样本，标签为该类专属标签 | GFS-VL §3.1（p.3） | 明确规定 |
| support 训练时按该类掩码裁局部区域 | GFS-VL §4.4（p.5） | 方法实现 |
| 只用属于该新类的二值掩码，多余点排除 | GFS-VL Suppl. Alg.1/§7（p.12） | 方法实现 |
| HOP3D 沿用 GFS-VL，无独立定义 | HOP3D p.4 | 二手转述 |
| 登记单元为 (类, 场景)、每场景仅注册一类 | 服务器 `sc200_regis_*.txt` | 数据清单推断 |
| **明文允许整幅 support-scene GT** | 未找到任何出处 | **无证据** |
| **明文禁止整幅 support-scene GT** | 未找到任何出处 | **无证据** |

---

## 7. 对论文措辞的约束（供修订使用）

1. 不得写"官方协议允许使用 support 场景整幅 GT"——无出处。
2. 不得写"官方协议明文禁止"——同样无出处；论文只是把预算定义为类专属掩码。
3. 推荐表述（中文口径）："GFS-VL 将 K-shot support 标注定义为其注册类的专属掩码；本文校准阶段额外读取了 support 场景的整幅 GT（含未注册类），这属于该定义之外的标签使用。"
4. 英文短句可用："the protocol defines support labels as class-exclusive masks; using the full support-scene GT is beyond that definition."（仅作措辞参考，最终以主稿风格为准。）
5. 主稿已如实写明 complete scene GT / full-training H，无需软化或改写事实；只需避免把"整幅 GT"说成协议内的 K-shot 预算。

---

## 8. 复现路径

- GFS-VL 文本：`pdftotext -layout C:/Ai/a800/fewshot/GFS-VL.pdf`，检索 `exclusive labels`、`local bounding region`、`novel_mask`。
- HOP3D 文本：`pdftotext -layout "C:/Ai/a800/fewshot/outputs/hop同时长对比/hop3d.pdf"`，检索 `Following GFS-VL`、`five randomly sampled support sets`。
- 注册清单：`ssh a800` 后 `wc -l` / `cut -d" " -f2 | sort -u | wc -l`（本次只读，未改动）。

**URL 说明**：arXiv 链接由 PDF 首页打印的 arXiv ID 推得，本次核查未联网重新抓取；本地 PDF 与服务器清单为实际读取对象。
