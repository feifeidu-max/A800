# CSCWD 2027 英文稿：20 篇参考文献人工核对报告

核对日期：2026-11-28（北京时间）。对象为《面向广义少样本三维场景理解的支持集引导读出》（检索题名：`Support-Guided Readout for Generalized Few-Shot 3D Scene Understanding`）。本报告为旁审文件，未修改稿件、云端项目或投稿系统。

## 核对的是哪一版

- **[Overleaf 英文项目](https://www.overleaf.com/project/6b08f7b548be0fb580a48892)，历史版本 v113。** 审核依据是从该项目直接读取的 `main.tex`，不是上次审核的 v99。当前云端源文 SHA-256（UTF-8、LF）：`08b75aecdd7db3b65c88dbd7131d739b574d8024ed9d5490d244ba1aaaf4ff55`。
- **[本次英文排印稿](../投稿准备_20261128/CSCWD2027_Overleaf_v113.pdf)**：主结果见 **PDF 第 4 页表 I**；全部题录在 **第 6 页**，左栏下方 [1]–[6]，右栏 [7]–[20]。下文的 `L` 指云端 `main.tex` 的行号；也可在[本地对照源码](../致谢仅保留资助_v20/main.tex)中按同一行号查看。实比两份源码，唯一差异是图 1 文件名的 `.png` / `.pdf` 后缀；全部引用句、表 I 和文献表一致。
- **编号检查**：20 条不同的文献、43 处 `\cite{…}`，合并引用拆开后为 **46 次引用**（含表注和表格）。20 条全部被引用；无重复文献键、悬空键或未引用条目。各文献首次出现的顺序与文末 [1]–[20] 完全相同。

## 先看这里：哪些不需要重新查出版社

**20 篇 = 13 篇沿用 PDCAT 已核验文献 + 6 篇新增外部文献 + 1 篇对 PDCAT 本文的自引。** 按你的口径，下面 13 篇的题录直接以你亲自核过的 `du_pdcat.pdf` 为首要依据，不要求再到出版社核一遍。**没有发现把另一篇论文误当成旧文献、把已列出的旧页码抄错，或新增外部题录指错论文的情况。** **稿件处理：保持 v113 不变。** 报告仅用于查阅题录、来源链接和原文位置。

**旧稿选对了哪一份？** [你提供的 PDCAT 附件（工作区同一份 PDF）](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf)共 12 页，附件与此链接的 SHA-256 同为 `87d237e9624d2d798a1c2a543bc6c92dc972bf37b8127b88b0c069a39ffddb23`。不是以另一个后来生成的终稿代替。附件 `References` 起于第 10 页末：旧 **[1] 在第 10 页，[2]–[22] 在第 11 页，[23]–[34] 在第 12 页**。下表左侧是 CSCWD 的新编号，链接文字是附件的旧编号。看题名、作者、会议、年、页或文章号即可；旧稿的 Springer 姓名排法与新稿的 IEEE 缩写不需要逐字符一样。

| CSCWD 现号 | 文献 | 首选核对链接：PDCAT 旧号 / 所在页 | 附件上应看到什么；两稿差异 |
|---|---|---|---|
| [2] | GFS-VL | [旧 1 · 第 10 页最下方](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=10) | An 等，CVPR 2025，16997–17007。不要选旧 [2] 那篇多模态论文。 |
| [3] | HOP3D | [旧 34 · 第 12 页末条](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | 同题、同六位作者及顺序；旧稿引 ICME 2026，不列页码。新稿补列 arXiv 号和预印本 DOI，说明获 ICME 接收，不是另一篇论文。 |
| [4] | AttMPTI | [旧 33 · 第 12 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | N. Zhao、T.-S. Chua、G. H. Lee；CVPR 2021，8869–8878。 |
| [5] | COSeg | [旧 3 · 第 11 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=11) | An 等，题名以 `Rethinking` 开头，CVPR 2024，3996–4006。 |
| [6] | ScanNet200 | [旧 23 · 第 12 页首条](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | Rozenberszki、Litany、Dai，ECCV 2022，125–141。不是旧 [7] 的初代 ScanNet。 |
| [7] | ScanNet++ | [旧 32 · 第 12 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | Yeshwanth 等四人，ICCV 2023，12–22；注意题名里的两个加号。 |
| [8] | PIFS | [旧 5 · 第 11 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=11) | Cermelli 等五人，BMVC 2021，`Art. no. 139`；新稿的 `Art. 139` 含义相同。不是同姓第一作者的旧 [4]。 |
| [9] | GW | [旧 30 · 第 12 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | Xu、Hu、Zhao、Lee，ICCV 2023，21449–21458。 |
| [10] | OpenScene | [旧 18 · 第 11 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=11) | Peng 等，CVPR 2023，815–824。 |
| [11] | PLA | [旧 8 · 第 11 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=11) | Ding 等，CVPR 2023，7010–7019。 |
| [12] | RegionPLC | [旧 31 · 第 12 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | CVPR 2024，19823–19832；旧稿末位 `Qi, X.` 正好对应新稿 `X. Qi`。 |
| [13] | Open3DIS | [旧 17 · 第 11 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=11) | Nguyen 等，CVPR 2024，4018–4028；不同于旧 [26] 的 OpenMask3D。 |
| [20] | PTv3 | [旧 29 · 第 12 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=12) | Wu 等，CVPR 2024，4840–4851；不同于旧 [20] 的 PointNet++。 |

以上 13 条在旧文献表**未列 DOI**；新稿增加 DOI 是补充标识，不是与旧稿不一致。旧 PDF 不能单独证明新 DOI，因此已取得的原始出版链接保留在后面的逐条清单，需要确认新增字段时再点即可。

**真正需要独立查的 6 篇：**[1] Dey、[14] Closer Look、[15] R2D2、[16] MetaOptNet、[17] Tip-Adapter、[18] Guo 温度校准。它们不在附件的 34 条书目中。其中 [18] 是 **Chuan Guo 的校准论文**，不是附件旧 [10] 的 **Y. Guo 点云综述**。下文这六条给出各自出版方页面、查找位置与预期字段。

**[19] 单独核对：**它引用的是 PDCAT 论文自身，没有旧文献编号。[附件第 1 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=1)可核题名和 Qifei Du、Yaofo Chen、Cen Chen 的署名顺序；录用和出版状态的查阅位置见下文 [19]。

## 怎样使用这份报告

1. **查题录**：沿用的 13 篇点上表中的 PDCAT 旧编号；新增的 6 篇点下文的出版方链接。IEEE 论文页上点 **Cite This → Plain Text 或 BibTeX**，即可查看作者、题名、会议、年份、页码和 DOI。
2. **查原文**：按各条的“稿内”行号找到英文稿中的引用，再按给出的 PDF 页、章节或检索词定位原文。
3. **区分版本**：CVF 开放版适合读全文，IEEE 论文集页码以 Xplore 为准。Springer 页面搜 `Cite this` 查看章节题录；arXiv DOI 标识预印本。

## 逐篇人工核对（按 v113 文末编号）

以下列出的 11 篇 IEEE 正式论文（[2]、[4]、[5]、[7]、[9]–[13]、[16]、[20]），**本轮逐篇实际取得了 IEEE Xplore 的 Cite This 引用串**。链接不是检索结果页。题名大小写按正式题名展示；稿中采用句首大写不构成词义或拼写错误。

### [1] Dey：理解与使用上下文

检索题名：`Understanding and Using Context`。**稿内：**L35；题录 L253–254。

- **来源与字段：**[Springer 文章页](https://link.springer.com/article/10.1007/s007790170019) 顶部题名下看作者 **Anind K. Dey**，向下找 `Cite this article`；[Crossref 登记](https://api.crossref.org/works/10.1007/s007790170019)查 `volume`、`issue`、`page`：*Personal and Ubiquitous Computing*，**2001，5 卷 1 期，4–7 页**，`10.1007/s007790170019`。
- **人工定位与结论：**[卡内基梅隆大学归档](https://kilthub.cmu.edu/articles/journal_contribution/Understanding_and_Using_Context/6470603?file=11899160) → 下载/预览；[归档 PDF 第 3 页](https://ndownloader.figshare.com/files/11899160#page=3) §2.2 搜 `Our Definition of Context`，第 4 页 §3.1 搜 `A system is context-aware`。这里给的是上下文和上下文感知的定义，不是三维标签改善人机协调的实验。题录正确；L35 若是应用动机没有问题，不宜作为已有实证结果来读。

### [2] GFS-VL：借助视觉语言模型的广义少样本三维点云分割

检索题名：`Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model`。**稿内：**L35、39、56、61、146、160；题录 L255–256。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/11093210/) → **Cite This → Plain Text**：Z. An 等 7 人；CVPR 2025，**16997–17007**，`10.1109/CVPR52734.2025.01584`。[CVF 页面](https://openaccess.thecvf.com/content/CVPR2025/html/An_Generalized_Few-shot_3D_Point_Cloud_Segmentation_with_Vision-Language_Model_CVPR_2025_paper.html)的题名下和 `bibtex → author` 可看全部署名：Zhaochong An、Guolei Sun、Yun Liu、Runjia Li、Junlin Han、Ender Konukoglu、Serge Belongie。
- **人工定位：**CVF → `pdf` 搜 `prototype-guided pseudo-label selection` 可查伪标签方法。基准说明见[主文第 3 页 §3.2](https://openaccess.thecvf.com/content/CVPR2025/papers/An_Generalized_Few-shot_3D_Point_Cloud_Segmentation_with_Vision-Language_Model_CVPR_2025_paper.pdf#page=3)，完整类别名单见[补充材料第 2 页 §2 Benchmark Classes](https://openaccess.thecvf.com/content/CVPR2025/supplemental/An_Generalized_Few-shot_3D_CVPR_2025_supplemental.pdf#page=2)。

### [3] HOP3D：面向广义少样本三维点云分割的分层正交原型学习

检索题名：`Learning Hierarchical Orthogonal Prototypes for Generalized Few-Shot 3D Point Cloud Segmentation`。**稿内：**L35、39、49、54、61、127、147、160；题录 L257–258。

- **预印本题录与字段：**[arXiv 固定版 v1](https://arxiv.org/abs/2603.19788v1) → 顶部 `Authors`、`Comments`，以及底部 `Submission history`；[PDF 第 1 页](https://arxiv.org/pdf/2603.19788v1#page=1)看正式署名顺序：**Yifei Zhao、Fanyu Zhao、Zhongyuan Zhang、Shengtang Wu、Yixuan Lin、Yinsheng Li**。v1 首发 **2026-03-20**；[10.48550/arXiv.2603.19788](https://doi.org/10.48550/arXiv.2603.19788) 是**预印本 DOI**。
- **会议身份：**打开 [ICME 2026 正式日程](https://api.conflux.events/public/83/program?tab=agenda)，在 `Agenda` 搜 `Hierarchical Orthogonal Prototypes`，进入 **7 月 7 日、Poster Session 5: 3D Vision, Geometry and Reconstruction**（11:45–12:45，GMT+7）。该日程能证实论文获排期。点开场次卡片并在 `Poster` 条目核对：**程序把 Yixuan Lin 列第 4、Shengtang Wu 列第 5；预印本顺序相反。稿件明引 arXiv v1，按该版首页是正确的。** 本次未核实到 IEEE 正式论文集 DOI 或连续页码；Xplore 访问受限、Crossref 没有全题精确匹配，都不能解释为已证明未收录。
- **原文定位：**[arXiv HTML](https://arxiv.org/html/2603.19788v1#S2.T1)与[固定版 PDF 第 4 页](https://arxiv.org/pdf/2603.19788v1#page=4)可按 `HOP3D (ours)` 定位原论文的结果。

### [4] AttMPTI：少样本三维点云语义分割

检索题名：`Few-Shot 3D Point Cloud Semantic Segmentation`。**稿内：**L39、54、143、160；题录 L259–260。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/9577428/) → **Cite This**：N. Zhao、T.-S. Chua、G. H. Lee；CVPR 2021，**8869–8878**，`10.1109/CVPR46437.2021.00876`。
- **人工定位与结论：**[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2021/html/Zhao_Few-Shot_3D_Point_Cloud_Semantic_Segmentation_CVPR_2021_paper.html) → `pdf` 搜 `transductive label propagation`，核对多原型和传导式标签传播。**CVF 页码 8873–8882 不等于 IEEE 页码**；稿中页码正确。
### [5] COSeg：重新审视少样本三维点云语义分割

检索题名：`Rethinking Few-shot 3D Point Cloud Semantic Segmentation`。**稿内：**L39、54、144、160；题录 L261–262。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10657196/) → **Cite This**：Z. An 等 8 人；CVPR 2024，**3996–4006**，`10.1109/CVPR52733.2024.00383`。[CVF 题名下方](https://openaccess.thecvf.com/content/CVPR2024/html/An_Rethinking_Few-shot_3D_Point_Cloud_Semantic_Segmentation_CVPR_2024_paper.html)可对八人名单；不同于同为 Z. An 第一作者的 [2]。
- **人工定位与结论：**同页 `pdf` 搜 `Class-specific Multi-prototypical Correlation` 或 `Hyper Correlation Augmentation`。支持集与查询点间的相关性确是原文方法；稿内用法正确。
### [6] ScanNet200：在真实场景中进行语言引导的室内三维语义分割

检索题名：`Language-Grounded Indoor 3D Semantic Segmentation in the Wild`。**稿内：**L49、158；题录 L263–264。

- **来源与字段：**[Springer 章节](https://link.springer.com/chapter/10.1007/978-3-031-19827-4_8)顶部和 `Cite this`（页面标作 `Cite this conference paper` 或章节引文区）：**David Rozenberszki、Or Litany、Angela Dai**；ECCV 2022，LNCS **13693**，**125–141**，`10.1007/978-3-031-19827-4_8`。题名本身不含 `ScanNet200`；[作者项目页](https://rozdavid.github.io/scannet200)搜 `ScanNet200 Benchmark` 可交叉确认对应关系。
- **人工定位与结论：**[原文 PDF 第 9 页](https://arxiv.org/pdf/2204.07761#page=9) → **§4 ScanNet200 Benchmark** 搜 `train/val/test split`，可查数据集沿用的训练、验证和测试划分。[ScanNet 官方验证清单](https://raw.githubusercontent.com/ScanNet/ScanNet/master/Tasks/Benchmark/scannetv2_val.txt)按一行一个扫描 ID 列出 312 个验证扫描。

### [7] ScanNet++：高保真三维室内场景数据集

检索题名：`ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes`。**稿内：**L49、158；题录 L265–266。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10376568/) → **Cite This**：C. Yeshwanth、Y.-C. Liu、M. Nießner、A. Dai；ICCV 2023，**12–22**，`10.1109/ICCV51070.2023.00008`。`Nießner` 的德文 `ß` 在本稿 PDF 中正常。
- **人工定位与结论：**[CVF 题录](https://openaccess.thecvf.com/content/ICCV2023/html/Yeshwanth_ScanNet_A_High-Fidelity_Dataset_of_3D_Indoor_Scenes_ICCV_2023_paper.html)可看作者和摘要；[原论文第 5 页（印刷页 16）](https://openaccess.thecvf.com/content/ICCV2023/papers/Yeshwanth_ScanNet_A_High-Fidelity_Dataset_of_3D_Indoor_Scenes_ICCV_2023_paper.pdf#page=5) → **§3.6 Benchmark**，搜 `360, 50 and 50`，依次是训练、验证、测试场景数。
### [8] PIFS：基于原型的增量少样本分割

登记题名：`Prototype-based Incremental Few-Shot Segmentation`。**稿内：**L54、142、160；题录 L267–268。

- **来源与字段：**[BMVA 正式题录页](https://www.bmva-archive.org.uk/bmvc/2021/conference/papers/paper_0484.html)看顶部题名、作者和 `DOI`：F. Cermelli、M. Mancini、Y. Xian、Z. Akata、B. Caputo，BMVC 2021，`10.5244/C.35.139`。[Crossref 登记](https://api.crossref.org/works/10.5244/C.35.139)中找 **`article-number: 139`**；139 是文章号而不是页码，网址里的 0484 也不是文章号。
- **人工定位与结论：**[BMVA PDF](https://www.bmva-archive.org.uk/bmvc/2021/assets/papers/0484.pdf#page=4)第 4–5 页 §4.1 搜 `Prototype Learning`，再找 `Prototype-based Distillation`；第 6 页实验看 Pascal-VOC、COCO。论文研究的是**图像**；新版 L54 已正确说明。PDF 首页题名比 BMVA 网页和 DOI 登记多 `Semantic`，现稿采用登记题名，不列为错。
### [9] GW：通过几何词进行广义少样本点云分割

检索题名：`Generalized Few-Shot Point Cloud Segmentation Via Geometric Words`。**稿内：**L54、145、160；题录 L269–270。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10378400/) → **Cite This**：Y. Xu、C. Hu、N. Zhao、G. H. Lee；ICCV 2023，**21449–21458**，`10.1109/ICCV51070.2023.01966`。
- **人工定位与结论：**[CVF 题录/全文](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_Generalized_Few-Shot_Point_Cloud_Segmentation_via_Geometric_Words_ICCV_2023_paper.html) → `pdf` 搜 `geometric words`、`geometric prototypes`，可核局部几何线索的跨类迁移。CVF 页码为 **21506–21515**，稿中使用 IEEE 页码。

### [10] OpenScene：开放词汇三维场景理解

检索题名：`OpenScene: 3D Scene Understanding with Open Vocabularies`。**稿内：**L56；题录 L271–272。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10203983/) → **Cite This → Plain Text**：S. Peng、K. Genova、C. Jiang、A. Tagliasacchi、M. Pollefeys、T. Funkhouser；CVPR 2023，**815–824**，`10.1109/CVPR52729.2023.00085`。
- **人工定位：**[CVF 页面](https://openaccess.thecvf.com/content/CVPR2023/html/Peng_OpenScene_3D_Scene_Understanding_With_Open_Vocabularies_CVPR_2023_paper.html)题名下是作者行，全文搜 `Image Feature Fusion`、`3D Distillation` 可定位方法。

### [11] PLA：语言驱动的开放词汇三维场景理解

检索题名：`PLA: Language-Driven Open-Vocabulary 3D Scene Understanding`。**稿内：**L56；题录 L273–274。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10203570/) → **Cite This → Plain Text**：R. Ding、J. Yang、C. Xue、W. Zhang、S. Bai、X. Qi；CVPR 2023，**7010–7019**，`10.1109/CVPR52729.2023.00677`。
- **人工定位：**[CVF 页面](https://openaccess.thecvf.com/content/CVPR2023/html/Ding_PLA_Language-Driven_Open-Vocabulary_3D_Scene_Understanding_CVPR_2023_paper.html) → `pdf` 搜 `Point-Language Association`，可查点云和语言的关联方法。

### [12] RegionPLC：面向开放世界三维场景理解的区域点云与语言对比学习

检索题名：`RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding`。**稿内：**L56；题录 L275–276。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10656537/) → **Cite This** 查会议、页码、DOI：CVPR 2024，**19823–19832**，`10.1109/CVPR52733.2024.01874`。
- **人工定位与结论：**[CVF 正式题录](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_RegionPLC_Regional_Point-Language_Contrastive_Learning_for_Open-World_3D_Scene_Understanding_CVPR_2024_paper.html) → 题名下与 `pdf` 首页：**Jihan Yang、Runyu Ding、Weipeng Deng、Zhe Wang、Xiaojuan Qi**。IEEE 引用串第 5 人写成 `Q. Xiaojuan`，但署名论文姓 **Qi**；**稿中 `X. Qi` 正确，不要按倒置记录改名**。方法在原文可搜 `point-discriminative`。

### [13] Open3DIS：二维掩码引导的开放词汇三维实例分割

检索题名：`Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance`。**稿内：**L56；题录 L277–278。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10656912/) → **Cite This**：P. Nguyen 等 7 人；CVPR 2024，**4018–4028**，`10.1109/CVPR52733.2024.00385`。可在 [CVF 作者行](https://openaccess.thecvf.com/content/CVPR2024/html/Nguyen_Open3DIS_Open-Vocabulary_3D_Instance_Segmentation_with_2D_Mask_Guidance_CVPR_2024_paper.html)看到首位 **Phuc Nguyen**、末位 **Khoi Nguyen**，是两位不同作者。
- **人工定位与结论：**CVF → `pdf` 搜 `2D instance masks`。本稿明确说二维掩码用于**实例分割**，不是将该文误写成语义分割基准，引用正确。

### [14] Closer Look：重新审视少样本分类

检索题名：`A Closer Look at Few-shot Classification`。**稿内：**L58；题录 L279–280。

- **来源与字段：**[ICLR 官方场次](https://iclr.cc/Conferences/2019/Schedule?showParentSession=1186)搜题名，海报 **#86**；点该项 `[PDF]` 所指向的 [OpenReview 论文页](https://openreview.net/forum?id=HkxLXnAcFQ)，ID `HkxLXnAcFQ` 大小写与稿中逐字一致。顶端题名下为 Wei-Yu Chen、Yen-Cheng Liu、Zsolt Kira、Yu-Chiang **Frank** Wang、Jia-Bin Huang，标记 **ICLR 2019 Conference**。论坛页面显示 2018 年的记录日期不改变会议年份；未见需补的正式连续页码或论文集 DOI。
- **人工定位与结论：**[公开全文第 4 页](https://arxiv.org/pdf/1904.04232#page=4)搜 `Fine-tuning stage`，对照 §3 的 `Baseline`、`Baseline++` 和图 1，可见用已学到的特征在少量新类样本上拟合分类器。L58 引用范围合适，没有把该文说成三维分割或岭回归工作。

### [15] R2D2：使用可微闭式求解器进行元学习

检索题名：`Meta-learning with differentiable closed-form solvers`。**稿内：**L58；题录 L281–282。

- **来源与字段：**[OpenReview 会议论文页](https://openreview.net/forum?id=HyxnZh0ct7)题名下：Luca Bertinetto、João F. Henriques、Philip H. S. Torr、Andrea Vedaldi；[ICLR 2019 官方日程](https://iclr.cc/Conferences/2019/Schedule?showEvent=669)。[arXiv 记录](https://arxiv.org/abs/1805.08136)底部 `Submission history`：`1805.08136` 的 v1 是 **2018-05-21**，会议是 **2019**，不是年份抄错。未核实到正式会议连续页码或论文集 DOI。
- **人工定位与结论：**[PDF 第 5 页](https://arxiv.org/pdf/1805.08136#page=5) → **§3.2 Efficient Ridge Regression Base Learners**，看式 (5)；下一页搜 `R2-D2`。原文支持“用可微岭回归作元学习的内层求解器”，不声称提出本稿的类/场景加权推理后处理。题录和 L58 对应正确。

### [16] MetaOptNet：基于可微凸优化的元学习

检索题名：`Meta-Learning With Differentiable Convex Optimization`。**稿内：**L58；题录 L283–284。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/8954109/) → **Cite This**：K. Lee、S. Maji、A. Ravichandran、S. Soatto；CVPR 2019，**10649–10657**，`10.1109/CVPR.2019.01091`。
- **人工定位与结论：**[CVF 题录](https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Meta-Learning_With_Differentiable_Convex_Optimization_CVPR_2019_paper.html) → `pdf` 搜 `implicit differentiation` 或 `support vector machine`。支持“嵌入可微凸求解器”。开放 PDF 页脚是 **10657–10665**，不是本稿的 IEEE 编页体系。

### [17] Tip-Adapter：面向少样本分类的免训练 CLIP 适配方法

检索题名：`Tip-Adapter: Training-Free Adaption of CLIP for Few-Shot Classification`。**稿内：**L58；题录 L285–286。

- **来源与字段：**[Springer 章节](https://link.springer.com/chapter/10.1007/978-3-031-19833-5_29)看题名、作者行和 `Cite this`（页面标作 `Cite this conference paper` 或章节引文区）：**Renrui Zhang 等 8 人**，ECCV 2022，LNCS **13695**，**493–510**，`10.1007/978-3-031-19833-5_29`。正式题名是 **`Adaption`**，稿中拼写正确，不能按通常拼法改成 `Adaptation`。与[不同副标题的早期版本](https://arxiv.org/abs/2111.03930v1)分开。
- **人工定位与结论：**Springer **§3.1** 搜 `residual connection`；[同题预印本 PDF](https://arxiv.org/pdf/2207.09519#page=5)第 5 页图 1、第 6 页式 (4)：用缓存检索结果结合冻结 CLIP 的分数。与 L58 的概述相符；不意味着论文采用本稿的概率凸组合。

### [18] Guo 等：现代神经网络的校准

检索题名：`On Calibration of Modern Neural Networks`。**稿内：**L58、91；题录 L287–288。

- **来源与字段：**[PMLR 正式论文页](https://proceedings.mlr.press/v70/guo17a.html)题名下为 **Chuan Guo、Geoff Pleiss、Yu Sun、Kilian Q. Weinberger**；在 `Cite this Paper` → `BibTeX` 读 `year=2017`、`volume=70` 和 `pages=1321--1330`。会议是第 34 届 ICML，**70 指 PMLR 论文集卷号**。出版方 BibTeX 不列论文 DOI，现稿不缺一个能确认的 DOI。
- **人工定位与结论：**[PMLR 原文第 6 页](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf#page=6) → **§4.2 / Temperature scaling**，式 (9)，搜 `NLL on the validation set`。用同一个温度缩放 logits、用验证集负对数似然选温度，引用准确；分折、类/场景加权和混合权重是本稿方法，而非 [18] 的结论。

### [19] 本组 PDCAT 2026 论文：可靠性重加权的双教师共识蒸馏

检索题名：`Efficient Dual-Teacher Consensus Distillation with Reliability-Aware Re-Weighting for Generalized Few-Shot 3D Semantic Segmentation`。**稿内：**L160、176；题录 L289–290。

- **按你的附件核自引本身：**[du_pdcat.pdf 第 1 页](../../../output/PDCAT_submit_20261029/du_pdcat_v5.pdf#page=1)题名下是 **Qifei Du、Yaofo Chen、Cen Chen**，标题保留 `Efficient` 和 `Re-Weighting`；[后来留存的终稿首页](../../../output/PDCAT_camera_ready/recheck_20261109/du_pdcat_final_v60.pdf#page=1)也相符。论文身份与录用决定是两项不同证据。录用状态有[本地录用邮件复核记录](../../../output/PDCAT_camera_ready/recheck_20261109/PDCAT邮件要求复核报告.md)佐证：看开头说明及 L120 起的复核段，尤其 L126、129、133。**这是二手记录，不是录用信原件。** 要人工取得一手确认，可在自己的收件箱查 **PDCAT + 1125**，核稿号、题名和明确写出录用决定的段落。海报或注册回执不等同于论文录用信。
- **出版状态：**[大会投稿页](https://www.pd-cat.org/2026/submission.html)的 `Proceedings` 段说明本届出版渠道为 Springer LNCS；[正式程序的海报区](https://www.pd-cat.org/2026/program.html#poster)未逐篇列出 1125。核对时能确认的状态为已录用、待出版，尚未核实到该文的章节 DOI、卷号或页码。
- **方法定位：**终稿第 6 页 §3.2 搜 `scene-level annotations` 或 `1,200-scene audit`，可查双教师训练和校准设置。

### [20] PTv3：点云 Transformer 第三版，更简单、更快、更强

检索题名：`Point Transformer V3: Simpler, Faster, Stronger`。**稿内：**L162；题录 L291–292。

- **来源与字段：**[IEEE Xplore](https://ieeexplore.ieee.org/document/10658198/) → **Cite This**：X. Wu 等 9 人；CVPR 2024，**4840–4851**，`10.1109/CVPR52733.2024.00463`。[CVF 题录及 PDF](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Point_Transformer_V3_Simpler_Faster_Stronger_CVPR_2024_paper.html)首页可看全署名。CVF 网页题名可能省略逗号；IEEE 引用串和论文首页保留逗号，现稿无误。
- **人工定位与结论：**全文搜 `Point Cloud Serialization` 或 `Serialized Attention` 核对骨干身份。引用用来识别骨干；本稿的颜色/法线输入、256 维特征及推理设置是自身实现，不必要求原文逐项给出。

**核对范围：**以上结论对应英文稿 v113；报告保留了 20 篇文献的原文入口及查找位置，其中 13 篇可直接按表中旧编号查 PDCAT 附件。

