# 参考文献手动核查 README（ICASSP 2027 投稿）

本文件面向**人工复核**：你可以不看脚本，按下面的步骤在浏览器里自己把 25 条参考文献重新核一遍，
并对照本文件的"原始数据 → 写进文章的内容 → 差异"逐条检查。自动化脚本（`ieee-cite-verifier` 技能）
做的事与下面步骤完全一致，只是把它批量化了。

当前版本：EN `ICASSP2027_DualTeacher/main.tex` 与 ZH `中文完稿/main.tex`，文献表 25 条，两版逐字一致。

---

## 一、手动核查总流程（7 步）

**Step 0 准备**
1. 浏览器打开 <https://ieeexplore.ieee.org>。
2. 首次进入会弹 Cookie 同意条（Osano）。先点 **Accept all**；如果它挡住页面，按 F12 在 Console 里执行
   `document.querySelectorAll('.osano-cm-window').forEach(e=>e.remove())` 把它删掉。
   （这一步很关键：不删同意条，"Cite This" 会被遮挡点不到。）

**Step 1 逐篇搜索**：在搜索框粘贴**完整标题并加英文双引号**做精确短语搜索，例如
`"Deep learning for 3D point clouds: A survey"`。

**Step 2 严格核对命中**：只在**标题完整相等**时才算命中。**不要取第一条结果**——否则
"Segment Anything" 会命中 *Segment Anything Mamba*，"Prototypical Networks for Few-shot Learning"
会命中别的同名词论文。命中标题与目标标题不完全一致时，按"未找到"处理，改用 DOI 搜索。

**Step 3 打开文档页**：核对页面上的 Published in / Page(s) / DOI / Volume / Issue 与记录一致。

**Step 4 抄官方引用串**：点页面上的 **Cite This** 按钮（不是标准按钮，若普通点击无效，
可在 Console 里找最内层文本为 "Cite This" 的元素并 `.click()`），在弹窗里选 **Plain Text**，
把给出的引用串**逐字复制**。这就是该论文的唯一答案。

**Step 5 非 IEEE 的 9 篇**：Xplore 搜索零结果的，去对应出版方渠道查（链接见第二节表格），
取该出版方的官方记录（不是 Google Scholar / 百度学术等二手页码）。

**Step 6 与正文文献表逐字段对照**：按第四节，把"原始数据"与"写进文章"的作者、题名、卷、期、
页码、年份逐一核对。

**Step 7 套用呈现层规则**：按第三节把原始串精简成 ICASSP 文献表格式，差异必须能归入第五节列出的类型。

> 加速：`ieee-cite-verifier` 技能的 `scripts/ieee_cite_harvest.py`（抓 IEEE）与
> `scripts/ref_compare.py`（对 .tex 逐字段比对）自动完成 Step 1–6，
> `scripts/publisher_lookup.py` 查 arXiv / Crossref / DBLP / OpenReview。
> 手动核查时用本文件当对照表即可。

---

## 二、25 篇的来源清单

### IEEE Xplore 收录的 16 篇（唯一答案 = 该文档页 "Cite This" 弹窗逐字串）

| # | key | 定位方式 | 官方文档页 |
|---|-----|----------|-----------|
| 1 | guo2021survey | 标题搜索 | <https://ieeexplore.ieee.org/document/9127813> |
| 4 | kpconv | 标题搜索 | <https://ieeexplore.ieee.org/document/9010002> |
| 5 | ptv3 | 标题搜索 | <https://ieeexplore.ieee.org/document/10658198> |
| 6 | mask3d | 标题搜索 | <https://ieeexplore.ieee.org/document/10160590> |
| 7 | oneformer3d | 标题搜索 | <https://ieeexplore.ieee.org/document/10655551> |
| 8 | scannet | 标题搜索 | <https://ieeexplore.ieee.org/document/8099744> |
| 9 | scannetpp | 标题搜索 | <https://ieeexplore.ieee.org/document/10376568> |
| 10 | gfsvl | 标题搜索 | <https://ieeexplore.ieee.org/document/11093210> |
| 13 | attmpti | 标题搜索 | <https://ieeexplore.ieee.org/document/9577428> |
| 15 | coseg | 标题搜索 | <https://ieeexplore.ieee.org/document/10657196> |
| 16 | gw | 标题搜索 | <https://ieeexplore.ieee.org/document/10378400> |
| 18 | he2023tip | 标题搜索 | <https://ieeexplore.ieee.org/document/10138737> |
| 20 | regionplc | 标题搜索 | <https://ieeexplore.ieee.org/document/10656537> |
| 21 | open3dis | 标题搜索 | <https://ieeexplore.ieee.org/document/10656912> |
| 24 | sam | **标题搜索无精确命中，改用 DOI 反查** `10.1109/ICCV51070.2023.00371` | <https://ieeexplore.ieee.org/document/10378323> |
| 25 | isbnet | 标题搜索 | <https://ieeexplore.ieee.org/document/10203562> |

### Xplore 零结果的 9 篇（唯一答案 = 出版方官方记录）

| # | key | 渠道 | 官方链接 |
|---|-----|------|----------|
| 2 | lu2020survey | arXiv API | <https://export.arxiv.org/api/query?id_list=2009.08920> |
| 3 | pointnetpp | NeurIPS 官方页 + DBLP（正式卷页码） | <https://papers.nips.cc/paper_files/paper/2017/hash/d8bf84be3800d12f74d8b05e9b89836f-Abstract.html> ／ DBLP 搜 "PointNet++ Deep Hierarchical Feature Learning" |
| 11 | hop3d | arXiv（会议备注）+ DBLP | <https://export.arxiv.org/api/query?id_list=2603.19788> |
| 12 | kirkpatrick2017 | Crossref（PNAS 存缴） | <https://api.crossref.org/works/10.1073/pnas.1611835114> |
| 14 | snell2017 | NeurIPS 官方页 + DBLP | <https://papers.nips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html> |
| 17 | pifs | BMVA 官方 DOI | <https://doi.org/10.5244/C.35.139> |
| 19 | clip | PMLR 官方页 | <https://proceedings.mlr.press/v139/radford21a.html> |
| 22 | an2025multimodal | OpenReview（ICLR 2025） | <https://openreview.net/search?term=Multimodality%20helps%20few-shot%203D%20point%20cloud> |
| 23 | groundedsam | arXiv API | <https://export.arxiv.org/api/query?id_list=2401.14159> |

> DBLP 与 OpenReview 有反爬，直接请求会被 403 / 人机挑战挡住；手动核查时正常打开网页即可。

---

## 三、要遵守的规则（ICASSP 官网要求 → 文献表落地）

**官方原文（投稿规则里的 REFERENCES 段）：**

> REFERENCES: List and number all bibliographical references at the end of the paper.
> The references can be numbered in alphabetic order or in order of appearance in the document.
> When referring to them in the text, type the corresponding reference number in square brackets
> as shown at the end of this sentence [2]. An additional final page (the fifth page, in most cases)
> is allowed, but must contain only references to the prior literature.
>
> The end of the document should include a list of references containing information similar to the
> following example:
>
> [1] D. E. Ingalls, "Image Processing for Experts," IEEE Trans. ASSP, vol. ASSP-36, pp. 1932-1948, 1988.
>
> Please follow IEEE Citation Guidelines for formatting references.

**IEEE Reference Guide 作者规则原文：**

> IEEE publications must list names of all authors, up to six names. If there are more than six
> names listed, use the primary author's name followed by "et al."

**落地成文献表规则：**

| 规则 | 我们怎么做 |
|------|-----------|
| 文末统一编号，正文方括号引用 | `\begin{thebibliography}{99}` 置于 `\end{document}` 前；正文一律 `\cite{...}` |
| 编号可按出现顺序 | 25 条**按正文首次出现顺序**排列，首现即升序 |
| 允许额外最后一页且只含文献 | 目标：正文 4 页 + 第 5 页纯文献（**当前英文 6 页，仍待压页**） |
| 格式对齐官方示例（缩写出版处、无 DOI/月份） | 会议写 `in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024, pp. x--y.`；期刊写 `IEEE Trans. …, vol., no., pp., year.` |
| 作者 ≤6 全列，>6 只写第一作者 + et al. | 见下，逐条已执行 |
| 字号不低于 9 pt | 文献表保持 `\ninept`，未用 `\footnotesize` |

---

## 四、逐条对照：原始数据 → 写进文章 → 差异

> 通用差异（16 篇 IEEE 条目**都**适用，下文只在特殊处另注）：
> **(a)** 出版处由全称改为 ICASSP 缩写（含会议城市删除）；
> **(b)** 题名由出版物原大小写改为句首大写（专有名词保留）；
> **(c)** 删除 DOI 与出版月份（官方示例无此项）；
> **(d)** 作者 >6 位时写成"第一作者 et al."，并在 `et al.` 前规范 Oxford 逗号。

### [1] guo2021survey — IEEE Xplore
- **原始**：`Y. Guo, H. Wang, Q. Hu, H. Liu, L. Liu and M. Bennamoun, "Deep Learning for 3D Point Clouds: A Survey," in IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 43, no. 12, pp. 4338-4364, 1 Dec. 2021, doi: 10.1109/TPAMI.2020.3005434.`
- **写进文章**：`Y. Guo, H. Wang, Q. Hu, H. Liu, L. Liu, and M. Bennamoun, ``Deep learning for 3D point clouds: A survey,'' \emph{IEEE Trans. Pattern Anal. Mach. Intell.}, vol. 43, no. 12, pp. 4338--4364, 2021.`
- **差异**：(a)(b)(c)；6 位作者（≤6）全列，(d) 不适用。

### [2] lu2020survey — arXiv
- **原始**：arXiv:2009.08920，标题 "Deep Learning for 3D Point Cloud Understanding: A Survey"，作者 Haoming Lu、Humphrey Shi，2020-09-18，无期刊/DOI。
- **写进文章**：`H. Lu and H. Shi, ``Deep learning for 3D point cloud understanding: A survey,'' 2020, arXiv:2009.08920.`
- **差异**：按 IEEE 预印本格式 `year, arXiv:number`（无 "in …"）；题名句首大写。

### [3] pointnetpp — NeurIPS + DBLP
- **原始**：NeurIPS 官方页 + DBLP 记录：作者 Charles Ruizhongtai Qi、**Li Yi**、Hao Su、Leonidas J. Guibas；NIPS 2017，正式卷 pp. 5099–5108；arXiv:1706.02413。
- **写进文章**：`C. R. Qi, L. Yi, H. Su, and L. J. Guibas, ``PointNet++: Deep hierarchical feature learning on point sets in a metric space,'' in \emph{Adv. Neural Inf. Process. Syst. (NeurIPS)}, vol. 30, 2017, pp. 5099--5108.`
- **差异**：出版处写成 `Adv. Neural Inf. Process. Syst. (NeurIPS)` 并补正式卷号 `vol. 30`（NeurIPS 官网不列页码/卷号，页码卷号取自 DBLP 正式卷记录）；第 2 作者姓 Yi 名 Li，缩写为 `L. Yi`（**曾误写 `Y. Li`，已修正**）。

### [4] kpconv — IEEE Xplore
- **原始**：`H. Thomas, C. R. Qi, J. -E. Deschaud, B. Marcotegui, F. Goulette and L. Guibas, "KPConv: Flexible and Deformable Convolution for Point Clouds," 2019 IEEE/CVF International Conference on Computer Vision (ICCV), Seoul, Korea (South), 2019, pp. 6410-6419, doi: 10.1109/ICCV.2019.00651.`
- **写进文章**：`H. Thomas, C. R. Qi, J.-E. Deschaud, B. Marcotegui, F. Goulette, and L. J. Guibas, ``KPConv: Flexible and deformable convolution for point clouds,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2019, pp. 6410--6419.`
- **差异**：(a)(b)(c)；另两处排版：`J. -E.` → `J.-E.`（IEEE 串连字符前多空格是 Xplore 排版瑕疵）；`L. Guibas` → `L. J. Guibas`（补中间名首字母，其完整署名 Leonidas J. Guibas）。

### [5] ptv3 — IEEE Xplore
- **原始**：`X. Wu et al., "Point Transformer V3: Simpler, Faster, Stronger," 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 2024, pp. 4840-4851, doi: 10.1109/CVPR52733.2024.00463.`
- **写进文章**：`X. Wu \emph{et al.}, ``Point Transformer V3: Simpler, faster, stronger,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024, pp. 4840--4851.`
- **差异**：(a)(b)(c)；9 位作者，(d) 第一作者 + et al.（IEEE 官方串本身就是这个形式）。

### [6] mask3d — IEEE Xplore
- **原始**：`J. Schult, F. Engelmann, A. Hermans, O. Litany, S. Tang and B. Leibe, "Mask3D: Mask Transformer for 3D Semantic Instance Segmentation," 2023 IEEE International Conference on Robotics and Automation (ICRA), London, United Kingdom, 2023, pp. 8216-8223, doi: 10.1109/ICRA48891.2023.10160590.`
- **写进文章**：`J. Schult, F. Engelmann, A. Hermans, O. Litany, S. Tang, and B. Leibe, ``Mask3D: Mask transformer for 3D semantic instance segmentation,'' in \emph{Proc. IEEE Int. Conf. Robot. Autom. (ICRA)}, 2023, pp. 8216--8223.`
- **差异**：(a)(b)(c)；6 位作者（≤6）全列。

### [7] oneformer3d — IEEE Xplore
- **原始**：`M. Kolodiazhnyi, A. Vorontsova, A. Konushin and D. Rukhovich, "OneFormer3D: One Transformer for Unified Point Cloud Segmentation," 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 2024, pp. 20943-20953, doi: 10.1109/CVPR52733.2024.01979.`
- **写进文章**：`M. Kolodiazhnyi, A. Vorontsova, A. Konushin, and D. Rukhovich, ``OneFormer3D: One transformer for unified point cloud segmentation,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024, pp. 20943--20953.`
- **差异**：(a)(b)(c)；4 位作者全列。

### [8] scannet — IEEE Xplore
- **原始**：`A. Dai, A. X. Chang, M. Savva, M. Halber, T. Funkhouser and M. Nießner, "ScanNet: Richly-Annotated 3D Reconstructions of Indoor Scenes," 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Honolulu, HI, USA, 2017, pp. 2432-2443, doi: 10.1109/CVPR.2017.261.`
- **写进文章**：`A. Dai, A. X. Chang, M. Savva, M. Halber, T. Funkhouser, and M. Nie{\ss}ner, ``ScanNet: Richly-annotated 3D reconstructions of indoor scenes,'' in \emph{Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2017, pp. 2432--2443.`
- **差异**：(a)(b)(c)；6 位作者全列；`Nießner` 在 LaTeX 里写 `Nie{\ss}ner`（同一姓名）；2017 年该会议是 IEEE CVPR（不是 IEEE/CVF），故写 `Proc. IEEE Conf.`。

### [9] scannetpp — IEEE Xplore
- **原始**：`C. Yeshwanth, Y. -C. Liu, M. Nießner and A. Dai, "ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes," 2023 IEEE/CVF International Conference on Computer Vision (ICCV), Paris, France, 2023, pp. 12-22, doi: 10.1109/ICCV51070.2023.00008.`
- **写进文章**：`C. Yeshwanth, Y.-C. Liu, M. Nie{\ss}ner, and A. Dai, ``ScanNet++: A high-fidelity dataset of 3D indoor scenes,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2023, pp. 12--22.`
- **差异**：(a)(b)(c)；4 位作者全列（第 4 作者 A. Dai 曾漏，已补）；`Y. -C.` → `Y.-C.`。

### [10] gfsvl — IEEE Xplore
- **原始**：`Z. An et al., "Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model," 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Nashville, TN, USA, 2025, pp. 16997-17007, doi: 10.1109/CVPR52734.2025.01584.`
- **写进文章**：`Z. An \emph{et al.}, ``Generalized few-shot 3D point cloud segmentation with vision-language model,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2025, pp. 16997--17007.`
- **差异**：(a)(b)(c)；7 位作者，(d) 第一作者 + et al.。

### [11] hop3d — arXiv（ICME 2026 已录用，论文集尚未上 Xplore）
- **原始**：arXiv:2603.19788，作者 Yifei Zhao、Fanyu Zhao、Zhongyuan Zhang、Shengtang Wu、Yixuan Lin、Yinsheng Li；备注字段原文 "6 pages, 6 figures, 2 tables, **Accepted by ICME 2026**"；DBLP 目前只有 CoRR 条目，正式论文集页码未出。
- **写进文章**：`Y. Zhao, F. Zhao, Z. Zhang, S. Wu, Y. Lin, and Y. Li, ``Learning hierarchical orthogonal prototypes for generalized few-shot 3D point cloud segmentation,'' in \emph{Proc. IEEE Int. Conf. Multimedia and Expo (ICME)}, 2026.`
- **差异**：出版处写成 ICME；**暂无页码**（论文集未出版）；6 位作者全列；会议名曾误写 ICASSP，已订正为 ICME。

### [12] kirkpatrick2017 — Crossref（PNAS 官方存缴）
- **原始**：DOI 10.1073/pnas.1611835114；标题 "Overcoming catastrophic forgetting in neural networks"；14 位作者（James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, Raia Hadsell）；PNAS vol. 114, no. 13, pp. 3521-3526, 2017。
- **写进文章**：`J. Kirkpatrick \emph{et al.}, ``Overcoming catastrophic forgetting in neural networks,'' \emph{Proc. Natl. Acad. Sci. U.S.A.}, vol. 114, no. 13, pp. 3521--3526, 2017.`
- **差异**：14 位作者，(d) 第一作者 + et al.；期刊缩写 `Proc. Natl. Acad. Sci. U.S.A.`。

### [13] attmpti — IEEE Xplore
- **原始**：`N. Zhao, T. -S. Chua and G. H. Lee, "Few-shot 3D Point Cloud Semantic Segmentation," 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Nashville, TN, USA, 2021, pp. 8869-8878, doi: 10.1109/CVPR46437.2021.00876.`
- **写进文章**：`N. Zhao, T.-S. Chua, and G. H. Lee, ``Few-shot 3D point cloud semantic segmentation,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2021, pp. 8869--8878.`
- **差异**：(a)(b)(c)；3 位作者全列；`T. -S.` → `T.-S.`。**别名考证**：该文即是基线表所称 "AttMPTI"（方法名 attention-aware multi-prototype transductive），CVF 官方摘要页与作者代码库 github.com/Na-Z/attMPTI 均可证。

### [14] snell2017 — NeurIPS + DBLP
- **原始**：NeurIPS 官方页 + DBLP：作者 Jake Snell、Kevin Swersky、**Richard S. Zemel**；NIPS 2017，正式卷 pp. 4077–4087；arXiv:1703.05175。
- **写进文章**：`J. Snell, K. Swersky, and R. S. Zemel, ``Prototypical networks for few-shot learning,'' in \emph{Adv. Neural Inf. Process. Syst. (NeurIPS)}, vol. 30, 2017, pp. 4077--4087.`
- **差异**：补正式卷号 `vol. 30` 与页码（取自 DBLP 正式卷）；作者写 `R. S. Zemel`。

### [15] coseg — IEEE Xplore
- **原始**：`Z. An et al., "Rethinking Few-shot 3D Point Cloud Semantic Segmentation," 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 2024, pp. 3996-4006, doi: 10.1109/CVPR52733.2024.00383.`
- **写进文章**：`Z. An \emph{et al.}, ``Rethinking few-shot 3D point cloud semantic segmentation,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024, pp. 3996--4006.`
- **差异**：(a)(b)(c)；8 位作者，(d) 第一作者 + et al.。

### [16] gw — IEEE Xplore
- **原始**：`Y. Xu, C. Hu, N. Zhao and G. H. Lee, "Generalized Few-Shot Point Cloud Segmentation Via Geometric Words," 2023 IEEE/CVF International Conference on Computer Vision (ICCV), Paris, France, 2023, pp. 21449-21458, doi: 10.1109/ICCV51070.2023.01966.`
- **写进文章**：`Y. Xu, C. Hu, N. Zhao, and G. H. Lee, ``Generalized few-shot point cloud segmentation via geometric words,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2023, pp. 21449--21458.`
- **差异**：(a)(b)(c)；4 位作者全列（题名中的 `Via` 按句首大写规则写 `via`）。

### [17] pifs — BMVA 官方 DOI
- **原始**：DOI `10.5244/C.35.139` 解析结果：标题 "Prototype-based Incremental Few-Shot Segmentation"，作者 Fabio Cermelli、Massimiliano Mancini、Yongqin Xian、Zeynep Akata、Barbara Caputo；Proc. BMVC 2021；BMVC 不编连续页码，文章号由 DOI 末段给出（139）。
- **写进文章**：`F. Cermelli, M. Mancini, Y. Xian, Z. Akata, and B. Caputo, ``Prototype-based incremental few-shot segmentation,'' in \emph{Proc. Brit. Mach. Vis. Conf. (BMVC)}, 2021, Art. no. 139.`
- **差异**：5 位作者全列；用 `Art. no. 139` 替代页码。**注意**：文章号是 139，不是 155（`10.5244/C.35.155` 是另一篇 OMAD）。

### [18] he2023tip — IEEE Xplore
- **原始**：`S. He, X. Jiang, W. Jiang and H. Ding, "Prototype Adaption and Projection for Few- and Zero-Shot 3D Point Cloud Semantic Segmentation," in IEEE Transactions on Image Processing, vol. 32, pp. 3199-3211, 2023, doi: 10.1109/TIP.2023.3279660.`
- **写进文章**：`S. He, X. Jiang, W. Jiang, and H. Ding, ``Prototype adaption and projection for few- and zero-shot 3D point cloud semantic segmentation,'' \emph{IEEE Trans. Image Process.}, vol. 32, pp. 3199--3211, 2023.`
- **差异**：(a)(b)(c)；4 位作者全列；期刊无期号，故不写 `no.`。

### [19] clip — PMLR 官方页
- **原始**：PMLR v139 官方页：标题 "Learning Transferable Visual Models From Natural Language Supervision"，12 位作者（Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever）；Proceedings of the 38th ICML, PMLR 139:8748-8763, 2021。
- **写进文章**：`A. Radford \emph{et al.}, ``Learning transferable visual models from natural language supervision,'' in \emph{Proc. Int. Conf. Mach. Learn. (ICML)}, vol. 139, 2021, pp. 8748--8763.`
- **差异**：12 位作者，(d) 第一作者 + et al.；补 `vol. 139` 与页码。

### [20] regionplc — IEEE Xplore
- **原始**：`J. Yang, R. Ding, W. Deng, Z. Wang and Q. Xiaojuan, "RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding," 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 2024, pp. 19823-19832, doi: 10.1109/CVPR52733.2024.01874.`
- **写进文章**：`J. Yang, R. Ding, W. Deng, Z. Wang, and X. Qi, ``RegionPLC: Regional point-language contrastive learning for open-world 3D scene understanding,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024, pp. 19823--19832.`
- **差异**：(a)(b)(c)；5 位作者全列。**特殊**：IEEE 元数据第 5 作者写成 "Q. Xiaojuan"（名姓颠倒），论文实际署名 **Xiaojuan Qi**，按出版物署名缩写为 `X. Qi`（这是 IEEE 记录的瑕疵，不是我们写错）。

### [21] open3dis — IEEE Xplore
- **原始**：`P. Nguyen et al., "Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance," 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 2024, pp. 4018-4028, doi: 10.1109/CVPR52733.2024.00385.`
- **写进文章**：`P. Nguyen \emph{et al.}, ``Open3DIS: Open-vocabulary 3D instance segmentation with 2D mask guidance,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024, pp. 4018--4028.`
- **差异**：(a)(b)(c)；7 位作者，(d) 第一作者 + et al.。

### [22] an2025multimodal — OpenReview（ICLR 2025）
- **原始**：ICLR 2025 Spotlight，标题 "Multimodality Helps Few-shot 3D Point Cloud Semantic Segmentation"，作者 Zhaochong An、Guolei Sun、Yun Liu、Runjia Li、Min Wu、Ming-Ming Cheng、Ender Konukoglu、Serge Belongie（8 人）。
- **写进文章**：`Z. An \emph{et al.}, ``Multimodality helps few-shot 3D point cloud semantic segmentation,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2025.`
- **差异**：8 位作者，(d) 第一作者 + et al.；ICLR 无页码/卷号，故不写 `pp.`。

### [23] groundedsam — arXiv
- **原始**：arXiv:2401.14159，标题 "Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks"，17 位作者（Tianhe Ren, Shilong Liu, Ailing Zeng, Jing Lin, Kunchang Li, He Cao, Jiayu Chen, Xinyu Huang, Yukang Chen, Feng Yan, Zhaoyang Zeng, Hao Zhang, Feng Li, Jie Yang, Hongyang Li, Qing Jiang, Lei Zhang），2024-01-25。
- **写进文章**：`T. Ren \emph{et al.}, ``Grounded SAM: Assembling open-world models for diverse visual tasks,'' 2024, arXiv:2401.14159.`
- **差异**：17 位作者，(d) 第一作者 + et al.；按 IEEE 预印本格式。

### [24] sam — IEEE Xplore（DOI 反查）
- **原始**：`A. Kirillov et al., "Segment Anything," 2023 IEEE/CVF International Conference on Computer Vision (ICCV), Paris, France, 2023, pp. 3992-4003, doi: 10.1109/ICCV51070.2023.00371.`
- **写进文章**：`A. Kirillov \emph{et al.}, ``Segment Anything,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2023, pp. 3992--4003.`
- **差异**：(a)(b)(c)（题名 "Segment Anything" 本为句首大写，无需改）；>6 位作者，(d) 第一作者 + et al.；标题搜索无精确命中，须用 DOI 定位。

### [25] isbnet — IEEE Xplore
- **原始**：`T. D. Ngo, B. -S. Hua and K. Nguyen, "ISBNet: a 3D Point Cloud Instance Segmentation Network with Instance-aware Sampling and Box-aware Dynamic Convolution," 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Vancouver, BC, Canada, 2023, pp. 13550-13559, doi: 10.1109/CVPR52729.2023.01302.`
- **写进文章**：`T. D. Ngo, B.-S. Hua, and K. Nguyen, ``ISBNet: A 3D point cloud instance segmentation network with instance-aware sampling and box-aware dynamic convolution,'' in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2023, pp. 13550--13559.`
- **差异**：(a)(b)(c)；3 位作者全列；`B. -S.` → `B.-S.`；出版城市 Vancouver 删除。

---

## 五、允许的差异类型与元数据瑕疵汇总

**允许的呈现层差异（数据逐字一致，只是格式精简——这是官方示例允许的）：**

1. **出版处缩写**：全称 + 城市 → ICASSP 缩写（官方示例 "IEEE Trans. ASSP" 即缩写式）。
2. **题名大小写**：出版物原大小写 → 句首大写（专有名词如 ISBNet/SAM/PointNet++ 保留）。
3. **删 DOI 与月份**：官方 Ingalls 示例没有这两项。
4. **排版细节**：`J. -E.` → `J.-E.`（Xplore 空格瑕疵）；`et al.` 用斜体；`ß` 写 `{\ss}`。
5. **作者数规则**：>6 位按 IEEE 规则写"第一作者 et al."（IEEE 官方串本身也如此）。

**必须留意的两处源数据瑕疵（不是我们写错）：**

- **regionplc**：IEEE 串作 "Q. Xiaojuan"（名姓颠倒），实际署名 Xiaojuan Qi → 写 `X. Qi`。
- **kpconv**：IEEE 串作 "L. Guibas"，完整署名是 Leonidas J. Guibas → 可写 `L. J. Guibas`。

**页码体系提醒**：IEEE Xplore 页码与 CVF Open Access / Google Scholar 常不同（如 KPConv 6410-6419
vs 11215-11224）。按"从 IEEE 复制"的要求，一律取 **Xplore** 值。

---

## 六、快速自查清单

- [ ] 25 条在正文都有引用，无未定义 `\cite`，首现顺序 = 文献表顺序。
- [ ] 16 篇 IEEE 的 Cite This 串与文献表逐字段一致（作者/卷/期/页码/年份）。
- [ ] 9 篇非 IEEE 取的是出版方官方记录（arXiv / NeurIPS / DBLP / PMLR / BMVA / Crossref / OpenReview）。
- [ ] >6 位作者的条目都是"第一作者 + et al."，≤6 位全列。
- [ ] 出版处已缩写、无 DOI/月份/城市；题名句首大写。
- [ ] 文献表字号 ≥9 pt（保持 `\ninept`）。
- [ ] 正文 ≤4 页、第 5 页仅文献（**当前英文 6 页，尚未满足，待压页**）。

---

*本文件与 `文献核查.md`（历轮核查记录）配套：本文件说明"怎么手动核 + 每条的数据来源与原始值"，
`文献核查.md` 记录历轮修正结论。*
