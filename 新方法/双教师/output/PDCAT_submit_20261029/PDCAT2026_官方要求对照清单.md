# PDCAT 2026 投稿官方要求对照清单

- 论文：Dual-Teacher Consensus Distillation with Reliability-Aware Re-Weighting for Generalized Few-Shot 3D Semantic Segmentation
- 投稿系统编号：1125（Meteor，Main track (Second round)）
- 对照日期：2026-10-29
- 结论速览：会议与 LNCS 的硬性要求均已满足；存在 4 项需要作者确认或补全的事项（见文末“待办与风险”），另有 3 项非硬性的格式提示。

---

## A. 会议层面要求（PDCAT 2026）

来源：<https://www.pd-cat.org/2026/submission.html>

| # | 官方要求 | 我方现状 | 判定 |
|---|---|---|---|
| A1 | 投稿须为**原创、未发表**的英文研究论文（original and unpublished research papers in English） | 英文稿；原创性本身需作者确认，且 ICASSP 5076 仍在审（见 D1） | ⚠ 待确认 |
| A2 | 应呈现新的研究结果或有分量的实践经验 | 提出双教师共识蒸馏方法，含 1-shot/5-shot 新结果 | ✅ |
| A3 | 按 **Springer LNCS** 格式排版 | 使用 `llncs.cls` + `splncs04.bst` | ✅ |
| A4 | 投稿必须是 **PDF** | 已上传 PDF | ✅ |
| A5 | 正文**不超过 14 页，含参考文献** | 12 页 | ✅ |
| A6 | 可选附录不计入页数 | 未设附录 | ✅（不适用） |
| A7 | 通过 PDCAT2026 投稿门户（Meteor）提交 | 已在 Meteor 建立投稿，ID 1125 | ✅ |
| A8 | 录用后须完成 Springer 版权表，终稿符合 Springer 格式 | 尚未到该阶段 | ⏳ 录用后 |

---

## B. Springer LNCS 作者指南

主来源（Springer 计算机科学会议论文作者指南，PDF）：
<https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/27841326/data/v2>
入口页：<https://www.springernature.com/gp/authors/publish-a-book/step-by-step-conference-proceedings>

| # | 官方要求 | 我方现状 | 判定 |
|---|---|---|---|
| B1 | 使用官方 LaTeX/Word 模板；Word 必须 docx，不得 docm | LaTeX + 官方 `llncs.cls` | ✅ |
| B2 | 字体应与所用模板一致（LaTeX 模板基于 CMR）；使用其他字体的论文会由排版方转换 | 当前 `main.tex` 加载了 `newtxtext`、`newtxmath`，实际字体为 TeXGyreTermes（Times 风格），非 CMR | ⚠ 非硬性偏差 |
| B3 | 作者姓名、单位、邮箱、ORCID 必须最终且正确；送出版社后不能再增删作者 | PDF 中为 Qifei Du、Yaofo Chen、Cen Chen，单位均为华南理工，ORCID 齐全；系统中 Cen Chen 的单位为空 | ⚠ 系统信息待补 |
| B4 | 所有非文本内容（图、表图片）需提供替代文本（Alt Text） | 源文件三张图均有 `\Description`；PDF 未打标签，指南说明由主席要求或排版方处理 | ✅（源文件层面） |
| B5 | 插图必须清晰可读；示意图尽量用矢量图；线图分辨率至少 800 dpi（最好 1200 dpi） | 图 1 为矢量线条 + 嵌入位图混合，嵌入位图有效分辨率约 695–1035 dpi，其中两块略低于 800 dpi | ⚠ 轻微 |
| B6 | 图内文字不得小于 6 pt（约 2 mm 字高） | 图 1 中最细小的公式行偏小，接近或低于 6 pt | ⚠ 轻微 |
| B7 | 正文、表格、公式不使用彩色 | 表 1 的 “Ours” 行有浅灰底纹；灰度在黑白印刷中安全 | △ 可接受 |
| B8 | 图题必须在图下方，表题必须在表格上方 | 三图三表均符合 | ✅ |
| B9 | 图表必须在正文中被交叉引用 | Fig. 1–3、Table 1–3 均在正文引用 | ✅ |
| B10 | 表格与公式必须可编辑，不能以图片形式粘贴 | 均为 LaTeX 原生表格与公式 | ✅ |
| B11 | 公式居中、独立成行、连续编号、右对齐 | 公式 (1)–(9)，编号连续 | ✅ |
| B12 | 无需自行添加页码或页眉（running heads），由出版社统一处理 | 当前有页眉与页码（模板 `runningheads` 选项的默认效果）；指南为“无需”，非禁止 | △ 可接受 |
| B13 | 文件命名不要过长，以免出版社打不开 | 文件名为 `du_pdcat.pdf`（12 个字符） | ✅ |
| B14 | 利益披露：必须声明竞争利益，或明确声明“无竞争利益” | 已在结论后、参考文献前写明 “The authors have no competing interests…” | ✅（事实需作者确认） |
| B15 | 致谢作为三级标题放在文末（可选） | 已有 Acknowledgment，含两项基金号 | ✅ |
| B16 | 附录放在参考文献之前（如适用） | 无附录 | ✅（不适用） |
| B17 | LaTeX 作者需提供 bib/bbl 文件（终稿阶段） | 项目中有 `references.tex`；终稿阶段需提供 `.bbl` | ⏳ 终稿阶段 |
| B18 | 避免自定义环境 | 未使用自定义环境 | ✅ |

---

## C. Springer 出版政策

| # | 政策要求 | 来源 | 我方现状 | 判定 |
|---|---|---|---|---|
| C1 | 披露可能影响工作的关系或利益；无利益时也需明确声明 | <https://www.springernature.com/gp/policies/book-publishing-policies> | 已有“无竞争利益”声明 | ✅ |
| C2 | 需告知编辑/出版方正在其他出版方考虑的相关稿件；重叠内容需说明新增部分 | <https://www.springernature.com/gp/authors/book-authors-code-of-conduct> | ICASSP 5076 状态需作者确认并披露 | ⚠ 待确认 |
| C3 | 生成式 AI 使用政策 | 指南第 2 节链接的 Springer Nature AI 政策 | 若撰写过程使用了生成式 AI，需要按政策披露 | ⚠ 待确认 |

---

## D. 投稿系统（Meteor）状态

来源：<https://meteor.springer.com/PDCAT2026>；作者手册为门户内 “Help Guide for Authors”

| # | 项目 | 现状 | 判定 |
|---|---|---|---|
| D1 | 稿件文件 | `du_pdcat.pdf`，3,094,426 字节，SHA-256 与本地 Overleaf 产物完全一致 | ✅ |
| D2 | 标题 | 与 PDF 标题逐字一致 | ✅ |
| D3 | 作者 | Qifei Du、Yaofo Chen、Cen Chen，顺序与 PDF 一致 | ✅ |
| D4 | 作者单位 | Qifei Du、Yaofo Chen 已填华南理工；Cen Chen 为空（其记录绑定本人账号，字段锁定） | ⚠ |
| D5 | 通讯作者 | 系统标记 Qifei Du 与 Cen Chen；PDF 脚注仅写 Cen Chen | △ 可选统一 |
| D6 | 邮件通知 | 三位作者均勾选接收项目邮件 | ✅ |
| D7 | 状态 | Ready for Submission；待办仅 “Submit Manuscript” | ✅ |
| D8 | 提交前修改 | 可删除/替换文件、修改作者，未锁定 | ✅ |
| D9 | 提交后修改 | 锁定；需审稿人要求修改、页面出现 Reopen（受截止日限制），或联系组委会/技术支持 | 说明 |
| D10 | 最终提交 | **未点击**，按作者要求保留给本人操作 | ⏳ |

---

## E. 文件命名是否有要求

**结论：PDCAT 2026 没有规定投稿文件名；我们无需改名。**

- PDCAT 投稿页只规定格式（LNCS）、语言（英文）、文件类型（PDF）和页数，**未出现任何文件名规则**。
  来源：<https://www.pd-cat.org/2026/submission.html>
- Springer LNCS 作者指南只有一条相关建议：文件名不要过长，以免出版社难以打开。原文意为“请勿使用过长的文件名来标记文件”。
  来源：<https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/27841326/data/v2>（第 4 节）
- 当前文件名 `du_pdcat.pdf` 只有 12 个字符，符合同一建议；系统中也被自动识别为 “Main Document”。
- 注意：ICASSP 曾要求下载名必须是第一作者姓氏（`du.pdf`），那是 ICASSP paper kit 的规定，**不适用于 PDCAT**，不要混用。

---

## F. 待办与风险

1. **ICASSP 5076 双投**：按上次记录仍在审（通知日期 2027-01-13）。PDCAT 要求原创未发表，Springer 也要求披露在其他出版方审稿中的相关稿件。请在 Submit 前决定如何处理。
2. **第二轮截止日已过**：官网第二轮投稿截止为 2026-10-20（AoE），今天是 2026-10-29；系统仍允许提交，但是否受理由组委会决定。
3. **Cen Chen 单位为空**：其作者记录绑定本人 Springer 账号，字段锁定，需他本人登录补全。
4. **通讯作者标记**：系统有两位（你与 Cen Chen），PDF 脚注只有 Cen Chen；如需完全一致可只保留他。
5. **可选格式项**：表 1 灰色底纹可去掉；图 1 最小公式行可再放大；如需严格贴合模板字体，可移除 `newtxtext/newtxmath` 改用 CMR（会增加页数，需重新核页）。

---

## G. 来源汇总

| 来源 | 链接 |
|---|---|
| PDCAT 2026 投稿要求 | <https://www.pd-cat.org/2026/submission.html> |
| PDCAT 2026 首页 | <https://www.pd-cat.org/2026/> |
| PDCAT 2026 投稿门户（Meteor） | <https://meteor.springer.com/PDCAT2026> |
| Springer 会议论文集作者步骤 | <https://www.springernature.com/gp/authors/publish-a-book/step-by-step-conference-proceedings> |
| Springer 计算机科学会议论文作者指南（PDF） | <https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/27841326/data/v2> |
| Springer 图书出版政策（利益披露） | <https://www.springernature.com/gp/policies/book-publishing-policies> |
| Springer 图书作者行为准则（关联稿件） | <https://www.springernature.com/gp/authors/book-authors-code-of-conduct> |
| LNCS 官方 LaTeX 模板 | <https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj> |
| LNCS 系列作者信息页 | <https://link.springer.com/series/558> |
| PDCAT 页所链 LNCS 指南入口 | <https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines> |

本地留存副本：

- Springer 作者指南 PDF：`output/PDCAT_paper_examples_20261029/04_Springer_Computer_Science_Author_Instructions.pdf`
- Meteor 作者手册 PDF：`output/PDCAT_submit_20261029/meteor_author_guide.pdf`
- 投稿用 PDF：`output/PDCAT_submit_20261029/du_pdcat_v2.pdf`
