**ICASSP 2027 投稿规范与参考文献逐项审核报告**

审核日期：2026-09-21。审核对象：[用户提供的 du.pdf](D:/Users/feifei/Downloads/du.pdf)，共 5 页。题名中文译意：《面向广义少样本三维语义分割的双教师共识锚点与监督重加权》。作者顺序：Qifei Du、Yaofo Chen、Cen Chen。

**结论：当前版本尚不能判为完全符合投稿要求。** 明确要处理的是缺少伦理合规声明和缺少利益冲突声明。经用户提供的 ICASSP 2026 样板及 2027 官网示例 PDF 复核，8 pt 首页脚注属于模板默认惯例，可保留；图 1 小字改列可读性优化建议，不再仅因小于 9 pt 就判为明确投稿违规。正文页数、文件大小、纸张、主要字号、字体嵌入等基本项目通过。35 篇文献都能找到对应论文；32 条书目信息未发现实质性错配，2 条有页码版本差异，1 条正式出版信息尚未核全。另有 ScanNet200 数据集来源引用不充分的问题。

本文报告区分“通过”“基本符合”“需修改”“待确认”“版本差异”。“待确认”不等于不符合；“能找到论文”不等于作者声称的所有实验结论已获独立验证。本次没有修改论文或向 Overleaf 推送。

**审核范围与证据**

直接提取并测量该 PDF 的 5 页，逐页检查渲染结果，检查第 4 页灰度效果；参考本地英文源码辅助检查摘要词数和引用顺序。按工作区要求已检查 Overleaf 最新历史：版本 529，与已读基线相同。版面结论全部来自用户提供的 PDF，没有用本地重新编译结果替代。

PDF 指纹 SHA-256：`388278f531d160a0fd7dd11b341d4b4ed18f0ee3540e64f0e72479835889551e`。文件大小 2,296,524 字节；PDF 1.5；pdfTeX 生成；创建时间记录为北京时间 2026-09-20 20:57:48。没有据此推定它与远程最新版本逐字相同。

官网依据包含：[Paper Kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)、[实际投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php)、[会议政策](https://2027.ieeeicassp.org/about/sps-policies/)、[编辑政策](https://2027.ieeeicassp.org/about/editorial-policies/)、[作者指南](https://2027.ieeeicassp.org/author-guidelines/)、[征稿范围](https://2027.ieeeicassp.org/call-for-papers/)、[重要日期](https://2027.ieeeicassp.org/important-dates/)、[IEEE PDF 技术规范](https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/Author-PDF-Guide-V32.pdf)及[IEEE 参考文献格式指南](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE_Reference_Guide.pdf)。

官网存在未同步的旧表述，采用以下处理：

- 截止日期：Paper Kit 表中仍有 9 月 16 日；实际投稿入口明确北京时间 **2026-09-24 20:00**，即 9 月 23 日 AoE 午夜。本报告采用实际投稿入口与最新重要日期页面。[当前截止时间](https://cmsworkshops.com/ICASSP2027/papers.php)
- 第 5 页：旧作者指南及 Kit 的个别段落仅写参考文献；当前 Kit 的主要规则与实际投稿入口明确还允许资助致谢、伦理声明。利益冲突声明可按会议政策放在参考文献页的致谢中。[投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php)、[会议政策](https://2027.ieeeicassp.org/about/sps-policies/)
- 这是普通会议长稿审核；没有套用 OJSP 或竞赛短稿的页数规则。ICASSP 2027 为单盲评审，作者姓名应保留。[编辑政策](https://2027.ieeeicassp.org/about/editorial-policies/)

**一、论文文件与版式逐项核对**

以下“实际情况”均为本稿测量或阅读结果。版式依据为 [Paper Kit 的格式、模板及兼容性规定](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)，字体和图像技术检查另依据 [IEEE PDF 规范](https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/Author-PDF-Guide-V32.pdf)。

| 编号 | 检查项 | 本稿实际情况 | 结论 |
|---|---|---|---|
| F01 | 投稿文件形式 | 可正常读取的 PDF 1.5，5 页完整 | 通过 |
| F02 | 文件名 | 第一作者姓 Du，文件名为 du.pdf | 通过 |
| F03 | 文件体积 | 2.30 MB，低于 5 MB 上限 | 通过 |
| F04 | 总页数 | 5 页 | 通过 |
| F05 | 技术内容分页 | 正文、图表、结论均在前 4 页结束 | 通过 |
| F06 | 第 5 页内容 | 只有参考文献；没有实验、附录或正文延续 | 通过，但需要为声明腾出版面 |
| F07 | 语言 | 论文主体为英文 | 通过；不等同于逐句语言润色完成 |
| F08 | 纸张 | 每页 612 × 792 PDF pt，即 US Letter | 通过 |
| F09 | 页序、旋转 | 正常从首页到参考文献页，无倒序或横置页面 | 通过 |
| F10 | 模板 | 本地 spconf.sty 与本次从官网取得的版本做 LF 归一化比较，一致；PDF 布局相符 | 通过，未见使用旧版布局的证据 |
| F11 | 双栏与横向版心 | 文字左界约 19.20 mm，整体宽约 178.01 mm；双栏约 86 mm、栏间约 6 mm | 基本符合 |
| F12 | 顶部和底部 | 首页标题最上方墨迹约 33.16 mm；普通页正文顶约 26.4–28.7 mm；最下文字约到页面纵坐标 255.16 mm | 有毫米级模板偏差，未见明显越界；不判硬性违规，见下文说明 |
| F13 | 正文与参考文献字号 | 主字号 8.966 PDF pt，换算为 9 TeX pt；表格和图注也采用约 9 TeX pt | 通过；不能把 8.966 当成违规的 8.97 号字 |
| F14 | 首页普通脚注字号 | 共一说明、通讯信息、邮箱、ORCID 等正文约 7.970 PDF pt，即 8 TeX pt；与用户样板及 2027 官网示例脚注相同 | **修正为可保留**：模板默认排版，不列为必须修改 |
| F15 | 图 1 内部普通文字 | 检出约 4.30–8.60 PDF pt；大量模块说明在 5–6 pt 左右；2027 官网示例图中也有约 4.92–5.28 PDF pt 刻度字 | **修正为可读性建议**：不以所有图内字均须达到 9 pt 作机械判定；长说明字仍建议适当放大 |
| F16 | 图 2、图 3 内部文字 | 栅格图，无法像矢量字那样精确提取字号；列标题、图例在整页尺度下偏小 | 建议放大或重排；没有冒充精确字号测量 |
| F17 | 数学上标、下标 | 存在小于主字号的上下标，这是正常数学排版 | 不按普通文字字号违规处理 |
| F18 | 行距 | 典型基线间距约 3.67 mm，相当于 2.72 行/cm | 通过 |
| F19 | 字体家族 | 正文主要为 Nimbus Roman，数学字体为 Computer Modern；图内亦有 Times New Roman | 通过，未见明显字体替代问题 |
| F20 | 字体嵌入与子集化 | 21 个字体资源均能提取到实际嵌入数据，且为子集；无 Type 3 字体 | 通过 |
| F21 | 加密及文档保护 | 无密码、无加密限制，文本可提取 | 通过 |
| F22 | 标题样式 | 全大写、粗体、跨两栏居中；无数学表达式和生僻任务缩写 | 通过 |
| F23 | 作者及机构 | 三位作者和华南理工大学单位信息位于标题下；共一、通讯标识清晰 | 通过 PDF 展示要求 |
| F24 | 摘要长度 | 按连字符词作一词统计约 143 词 | 通过 |
| F25 | 摘要位置与高度 | 位于左栏顶部；正文块高约 61.9 mm；到引言标题约 14.3 mm | 基本符合 |
| F26 | 关键词 | 5 项，逗号分隔 | 通过 |
| F27 | 章节层级 | 一级标题大写、加粗、居中；二级标题左对齐 | 通过 |
| F28 | 段内粗体标签 | 存在若干段首粗体短标签 | 不是明确违规；若当作三级标题，建议按单独一行处理 |
| F29 | 图表编号与题注 | 图 1–3、表 1–3 均有编号、题注，并在正文提及 | 通过 |
| F30 | 图表边界及叠压 | 逐页未见图表截断、文字叠压、遮挡正文 | 通过 |
| F31 | 图像清晰度 | 图 2、3 有效打印分辨率约 618、620 dpi；图 1 内点云位图局部约 607–1170 dpi | 分辨率通过；高 dpi 不能弥补字太小 |
| F32 | 黑白可读性 | 第 4 页灰度后浅色分割区域弱化，仅用颜色区分类别的图例难辨 | 存在可读性风险，建议提高对比度并增加非颜色区分方式 |
| F33 | 页码、水印 | 没有自行添加页码或草稿水印 | 通过 |
| F34 | 参考文献编号 | 共 35 条；首次引用次序与文后编号一致；未发现孤立条目或未定义引用 | 通过 |
| F35 | 引用基本格式 | 编号、作者首字母、题名、载体、年份等均具备；使用 et al. 的条目作者数均超过 6 人 | 基本通过，具体出版细节见第三部分 |

字号判定补充：PDF 用 1/72 英寸的 point，TeX pt 用 1/72.27 英寸，两者略有差异。主字号 8.966 PDF pt 对应 9 TeX pt；首页 7.970 则确实约为 8 TeX pt。图 1 中“学生 PTv3”约 5.00 PDF pt、“结构不变”约 4.30、“从重加权监督中学习”约 4.35，均为普通说明字，不是数学上下标。这些说明字的可读性应在最终页面尺寸下评估，较长且难读的说明建议放大；不再把全部图内字达到 9 pt 作为必改结论。

首页脚注确属常见 LaTeX 默认尺寸；进一步实测发现 2027 官网示例 PDF 的致谢脚注也为 8 TeX pt。网页文字与示例成品在此并不完全一致，因此撤回“脚注必须调大”的判断，按官方模板默认惯例保留即可。ORCID 要求针对投稿系统，官网没有要求把三人的 ORCID 全部印在 PDF 脚注，可以精简这部分为正常字号腾空间。[官网字号、作者与 ORCID 规定](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)

边距判定补充：测量的是实际字形墨迹边界，不等于 TeX 的版心盒边界；官方毫米与英寸数值也有四舍五入。Kit FAQ 允许模板测量的小差异，明确不要求极端精确。本稿没有据此被判为“正文超页”或明显版心违规；建议完成字号和声明修改后，用 Overleaf 最终 PDF 再检查版心。

**二、补充投稿政策与系统事项**

| 编号 | 核对事项 | 本稿或本次可见证据 | 判断与处理 | 官方依据 |
|---|---|---|---|---|
| P01 | 伦理合规独立声明 | 5 页均没有对应独立章节 | **需补**。即使不需要伦理审批，仍需如实说明；不能只因用公开数据就跳过声明 | [会议政策](https://2027.ieeeicassp.org/about/sps-policies/) |
| P02 | 利益冲突有/无 | 没有利益冲突或无利益冲突声明 | **需补**。无利益冲突也要明确写出 | [会议政策](https://2027.ieeeicassp.org/about/sps-policies/) |
| P03 | 资助及相关关系 | 未见资助致谢 | **待作者确认**。有资助必须列明；没有资助时可据实声明，不替作者假定“无” | [会议政策](https://2027.ieeeicassp.org/about/sps-policies/) |
| P04 | 人/动物研究审批适用性 | 方法处理公共室内三维数据，未见新招募受试者描述 | 适用性及数据许可事实需作者确认；公开数据不自动豁免所有责任 | [会议政策](https://2027.ieeeicassp.org/about/sps-policies/) |
| P05 | AI 内容披露 | 未见披露语句，无法从 PDF 判断实际使用方式 | 若 AI 实质生成文字、图像或代码，需披露工具、位置和程度；仅语法润色通常不属强制披露范围 | [作者指南](https://2027.ieeeicassp.org/author-guidelines/) |
| P06 | LLM 使用边界与核验 | PDF 无法证明创作和验证过程 | 待作者确认：不能整章或大量关键内容由 LLM 生成；采用的文字、图像和代码应经过充分核验 | [当前投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php) |
| P07 | 三人 ORCID | PDF 列出三组 ORCID，格式及校验位均正确 | 仅通过格式检查；还需保证真实归属，并逐人在系统填写，印在 PDF 不能代替系统录入 | [ORCID 要求](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P08 | 系统与 PDF 作者一致 | PDF 为 Qifei Du → Yaofo Chen → Cen Chen | 系统未查看，须核对姓名拼法、人数、顺序完全一致 | [投稿检查](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P09 | 系统题名与摘要 | PDF 的题名、摘要可正常提取 | 系统未查看，须与 PDF 一致 | [投稿检查](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P10 | 作者联系方式 | PDF 有机构、邮箱；不要求在稿内写每人完整邮寄地址 | 投稿表中的每人机构、邮箱、邮寄地址需补齐并核对 | [提交信息](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P11 | 每位作者投稿总数 | 单份 PDF 无法判断 | 每位作者合计最多 9 篇，计入 OJSP 联合通道及会议相关联的 workshop/challenge/demo；需作者自查 | [投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php)、[编辑政策](https://2027.ieeeicassp.org/about/editorial-policies/) |
| P12 | 原创、无一稿多投 | 未执行 iThenticate，也无法检查所有其他投稿 | 待作者确认，不能由格式审核宣称已通过 | [编辑政策](https://2027.ieeeicassp.org/about/editorial-policies/) |
| P13 | 主题范围与投稿分类 | 三维视觉、语义分割及机器学习，属于所列研究方向 | 范围基本适配；系统具体 EDICS 分类尚未核对 | [征稿范围](https://2027.ieeeicassp.org/call-for-papers/) |
| P14 | 与已有工作的关系 | 引言讨论相关工作，引用了主要任务和技术来源 | 结构满足；ScanNet200 来源引用需补，见下文 | [内容要求](https://cmsworkshops.com/ICASSP2027/papers.php) |
| P15 | 开源与复现材料 | 稿件是否公开完整代码不影响本次形式判断 | 官网鼓励共享，并非本稿必须提供 GitHub 链接的硬性要求 | [编辑政策](https://2027.ieeeicassp.org/about/editorial-policies/) |
| P16 | 投稿通道 | 本报告按普通会议论文审核 | 若为受邀 special session，按组织者指定入口；不要误投 OJSP、竞赛短稿或 workshop | [实际投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php) |
| P17 | 成功提交及文档检查 | 没有查看在线投稿记录 | 需拿到论文号、提交确认和有效状态；本地 PDF 合格不等于系统已接收 | [投稿检查](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P18 | 版权表 | 初稿阶段没有证据要求现在已签署 | 录用后终稿提交时办理，不把初稿缺版权表判成 PDF 缺陷 | [版权要求](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P19 | 作者注册及现场报告 | 属录用后事项 | 至少一位作者按非学生费率注册，一次最多覆盖 4 篇；现场报告。代理需获批准 | [会议政策](https://2027.ieeeicassp.org/about/sps-policies/)、[注册要求](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php) |
| P20 | 后续节点 | 当前尚未到录用阶段 | 录用通知 2027-01-13；终稿 01-27；作者注册 02-10；公开预览 04-16，届时再核官网 | [重要日期](https://2027.ieeeicassp.org/important-dates/) |

应补的伦理章节标题按官方要求使用“伦理标准合规声明”对应的英文名称。具体内容必须由真实实验过程、数据许可及审批适用性支持。可将伦理声明和资助/利益冲突致谢放入第 5 页，但该页目前已接近排满，必须重新安排，不能以缩小参考文献字号来挤入。[会议政策](https://2027.ieeeicassp.org/about/sps-policies/)

**三、35 篇参考文献逐篇核验**

编号与 PDF 第 5 页一致。下表题名使用中文译意或方法名，便于辨认；不是建议把英文论文的参考文献改成中文。作者核对包括稿中列出的姓名首字母、姓氏及顺序；使用 et al. 时核对首作者及完整作者名单对应关系。出版社元数据以 DOI / Crossref 登记记录为主，并与 CVF、NeurIPS、PMLR、ICLR、BMVA、arXiv 或作者机构记录交叉核对。未把搜索返回的相似题名自动当作同一论文。

“通过”表示本次未发现所列字段错配；“页码版本差异”表示检索源互不一致，不能宣称已获得唯一一致的页码结论；“部分确认”明确指出证据缺口。

| 文献 | 题名中文译意 / 方法 | 作者核对 | 会刊、年份、卷期 | 页码 / 编号核对 | 结论与核验来源 |
|---|---|---|---|---|---|
| [1] | 三维点云深度学习综述 | Y. Guo、H. Wang、Q. Hu、H. Liu、L. Liu、M. Bennamoun，6 人顺序一致 | IEEE 模式分析与机器智能汇刊（TPAMI），2021，43(12) | 4338–4364，一致 | **通过**。正式卷期为 2021，DOI 内的 2020 是早期在线年份，不构成年份错误。[出版记录](https://doi.org/10.1109/TPAMI.2020.3005434) |
| [2] | 三维点云理解的深度学习综述 | Haoming Lu、Humphrey Shi，与 H. Lu、H. Shi 一致 | arXiv，2020 | 2009.08920，一致；无会刊页码要求 | **通过**。首发 2020；后续版本更新不要求把首发年份改为 2021。[arXiv 原始记录](https://arxiv.org/abs/2009.08920) |
| [3] | PointNet++：度量空间中点集的深度层次特征学习 | C. R. Qi、L. Yi、H. Su、L. J. Guibas，一致 | 神经信息处理系统进展（NeurIPS），2017，卷 30 | 稿件 5099–5108；Curran 目录起页 5100，下篇起页 5110 | **作者、题名、会年通过；页码版本差异**。详见后文，不直接判错。[NeurIPS 原文](https://proceedings.neurips.cc/paper/2017/hash/d8bf84be3800d12f74d8b05e9b89836f-Abstract.html)、[出版目录](https://www.proceedings.com/content/039/039083webtoc.pdf) |
| [4] | KPConv：点云的灵活与可变形卷积 | H. Thomas、C. R. Qi、J.-E. Deschaud、B. Marcotegui、F. Goulette、L. J. Guibas，一致 | 国际计算机视觉会议（ICCV），2019 | 6410–6419，与 IEEE 登记一致 | **通过**。CVF 另一套页码不能据以直接改错。[出版记录](https://doi.org/10.1109/ICCV.2019.00651) |
| [5] | Point Transformer V3：更简单、更快、更强 | Xiaoyang Wu 等 9 人，首作者缩写 X. Wu 一致 | 计算机视觉与模式识别会议（CVPR），2024 | 4840–4851，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52733.2024.00463) |
| [6] | Mask3D：三维语义实例分割的掩码 Transformer | J. Schult、F. Engelmann、A. Hermans、O. Litany、S. Tang、B. Leibe，一致 | 国际机器人与自动化会议（ICRA），2023 | 8216–8223，一致 | **通过**。[出版记录](https://doi.org/10.1109/ICRA48891.2023.10160590)、[作者机构记录](https://publications.rwth-aachen.de/record/977496) |
| [7] | OneFormer3D：统一点云分割的单一 Transformer | M. Kolodiazhnyi、A. Vorontsova、A. Konushin、D. Rukhovich，一致 | CVPR，2024 | 20943–20953，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52733.2024.01979) |
| [8] | ScanNet：具有丰富标注的室内场景三维重建 | A. Dai、A. X. Chang、M. Savva、M. Halber、T. Funkhouser、M. Nießner，一致 | CVPR，2017 | 2432–2443，与 IEEE 登记一致 | **书目通过，但正文用途需补引用**：本条是 ScanNet 原论文，不是 ScanNet200 基准论文。[出版记录](https://doi.org/10.1109/CVPR.2017.261) |
| [9] | ScanNet++：高保真室内三维场景数据集 | C. Yeshwanth、Y.-C. Liu、M. Nießner、A. Dai，一致 | ICCV，2023 | 12–22，一致 | **通过**。[出版记录](https://doi.org/10.1109/ICCV51070.2023.00008) |
| [10] | 基于视觉语言模型的广义少样本三维点云分割（GFS-VL） | Zhaochong An 等 7 人，首作者与缩写一致 | CVPR，2025 | 16997–17007，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52734.2025.01584) |
| [11] | 为广义少样本三维点云分割学习层次正交原型（HOP3D） | Yifei Zhao、Fanyu Zhao、Zhongyuan Zhang、Shengtang Wu、Yixuan Lin、Yinsheng Li，6 人与稿件一致 | 稿件写国际多媒体与博览会（ICME），2026；作者公开记录写已被 ICME 2026 录用 | 稿件无页码；本次未取得正式 IEEE 出版页码/DOI | **部分确认**：论文及作者真实可查，录用有作者发布的证据；正式出版信息未闭环。不能补猜测页码。[arXiv 记录](https://arxiv.org/abs/2603.19788)、[作者项目页](https://fdueblab-hop3d.github.io/) |
| [12] | 克服神经网络中的灾难性遗忘 | James Kirkpatrick 等 14 人，首作者一致 | 美国国家科学院院刊（PNAS），2017，114(13) | 3521–3526，一致 | **通过**。[出版记录](https://doi.org/10.1073/pnas.1611835114) |
| [13] | 语义分割增量学习中的背景建模（MiB） | F. Cermelli、M. Mancini、S. Rota Bulò、E. Ricci、B. Caputo，一致 | CVPR，2020 | 9230–9239，与 IEEE 登记一致 | **通过**。无需改回 CVF 的 9233–9242。[出版记录](https://doi.org/10.1109/CVPR42600.2020.00925) |
| [14] | PLOP：持续语义分割中的无遗忘学习 | A. Douillard、Y. Chen、A. Dapogny、M. Cord，一致 | CVPR，2021 | 4039–4049，与 IEEE 登记一致 | **通过**。CVF 的 4040–4050 是另一套页码。[出版记录](https://doi.org/10.1109/CVPR46437.2021.00403) |
| [15] | 用于少样本学习的原型网络 | J. Snell、K. Swersky、R. S. Zemel，一致 | NeurIPS，2017，卷 30 | 稿件 4077–4087；Curran 目录起页 4078，下篇起页 4089 | **作者、题名、会年通过；页码版本差异**。详见后文。[NeurIPS 原文](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)、[出版目录](https://www.proceedings.com/content/039/039083webtoc.pdf) |
| [16] | 少样本三维点云语义分割（AttMPTI） | N. Zhao、T.-S. Chua、G. H. Lee，一致 | CVPR，2021 | 8869–8878，与 IEEE 登记一致 | **通过**。CVF 页码不同不构成自动纠错依据。[出版记录](https://doi.org/10.1109/CVPR46437.2021.00876) |
| [17] | 重新思考少样本三维点云语义分割（COSeg） | Zhaochong An 等 8 人，首作者一致 | CVPR，2024 | 3996–4006，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52733.2024.00383) |
| [18] | 通过几何词实现广义少样本点云分割（GW） | Y. Xu、C. Hu、N. Zhao、G. H. Lee，一致 | ICCV，2023 | 21449–21458，与 IEEE 登记一致 | **通过**。CVF 的 21506–21515 不用于覆盖 IEEE 版页码。[出版记录](https://doi.org/10.1109/ICCV51070.2023.01966) |
| [19] | 基于原型的增量少样本分割（PIFS） | F. Cermelli、M. Mancini、Y. Xian、Z. Akata、B. Caputo，一致 | 英国机器视觉会议（BMVC），2021 | 文章编号 139 | **通过**。139 是文章编号，不是只有第 139 页，也不是缺少终页。[BMVA 出版记录](https://doi.org/10.5244/C.35.139) |
| [20] | 面向少样本与零样本三维语义分割的原型适配与投影 | S. He、X. Jiang、W. Jiang、H. Ding，一致 | IEEE 图像处理汇刊（TIP），2023，卷 32 | 3199–3211，一致 | **通过**。原题使用 Adaption，稿件保留该拼法正确。[出版记录](https://doi.org/10.1109/TIP.2023.3279660) |
| [21] | 从自然语言监督中学习可迁移视觉模型（CLIP） | Alec Radford 等 12 人，首作者一致 | 国际机器学习会议（ICML），2021；PMLR 卷 139 | 8748–8763，一致 | **通过**。卷 139 指论文集系列卷号；可更清楚标明 PMLR。[PMLR 原始记录](https://proceedings.mlr.press/v139/radford21a.html) |
| [22] | RegionPLC：开放世界三维理解的区域点云—语言对比学习 | J. Yang、R. Ding、W. Deng、Z. Wang、X. Qi，与原文一致 | CVPR，2024 | 19823–19832，一致 | **通过**。Crossref 将末位作者姓名拆分异常，CVF 原文确认是 Xiaojuan Qi；稿件 X. Qi 无误。[CVF 原文](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_RegionPLC_Regional_Point-Language_Contrastive_Learning_for_Open-World_3D_Scene_Understanding_CVPR_2024_paper.html)、[出版记录](https://doi.org/10.1109/CVPR52733.2024.01874) |
| [23] | Open3DIS：二维掩码引导的开放词汇三维实例分割 | Phuc Nguyen 等 7 人，首作者一致 | CVPR，2024 | 4018–4028，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52733.2024.00385) |
| [24] | Grounded SAM：组装开放世界模型以处理多种视觉任务 | Tianhe Ren 等 17 人，首作者一致 | arXiv，2024 | 2401.14159，一致 | **通过**。按预印本引用不要求虚构会刊名或连续页码。[arXiv 原始记录](https://arxiv.org/abs/2401.14159) |
| [25] | 分割一切（SAM） | Alexander Kirillov 等 12 人，首作者一致 | ICCV，2023 | 3992–4003，与 IEEE 登记一致 | **通过**。CVF 的 4015–4026 属另一套页码。[出版记录](https://doi.org/10.1109/ICCV51070.2023.00371) |
| [26] | ISBNet：实例感知采样与框感知动态卷积的三维点云实例分割网络 | T. D. Ngo、B.-S. Hua、K. Nguyen，一致 | CVPR，2023 | 13550–13559，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52729.2023.01302) |
| [27] | OpenScene：开放词汇三维场景理解 | S. Peng、K. Genova、C. Jiang、A. Tagliasacchi、M. Pollefeys、T. Funkhouser，一致 | CVPR，2023 | 815–824，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52729.2023.00085) |
| [28] | PLA：语言驱动的开放词汇三维场景理解 | R. Ding、J. Yang、C. Xue、W. Zhang、S. Bai、X. Qi，一致 | CVPR，2023 | 7010–7019，一致 | **通过**。[出版记录](https://doi.org/10.1109/CVPR52729.2023.00677) |
| [29] | OpenMask3D：开放词汇三维实例分割 | A. Takmaz、E. Fedele、R. W. Sumner、M. Pollefeys、F. Tombari、F. Engelmann，一致 | NeurIPS，2023，卷 36 | 68367–68390，一致 | **通过**。[NeurIPS 原文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d77b5482e38339a8068791d939126be2-Abstract-Conference.html)、[出版记录](https://doi.org/10.52202/075280-2989) |
| [30] | 多模态有助于少样本三维点云语义分割 | Zhaochong An 等 8 人，首作者一致 | 国际学习表征会议（ICLR），2025 | 会议在线论文，无传统连续页码 | **通过**。不能把没有页码当成引用不完整。[ICLR 正式论文集](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8b21a7ea42cbcd1c29a7a88c444cce45-Abstract-Conference.html) |
| [31] | 现代神经网络的校准 | C. Guo、G. Pleiss、Y. Sun、K. Q. Weinberger，一致 | ICML，2017；PMLR 卷 70 | 1321–1330，一致 | **通过**。同 [21]，卷 70 属 PMLR。[PMLR 原始记录](https://proceedings.mlr.press/v70/guo17a.html) |
| [32] | FlexMatch：利用课程伪标签提升半监督学习 | Bowen Zhang 等 7 人，首作者一致 | NeurIPS，2021，卷 34 | 18408–18419，官方 BibTeX 一致 | **通过**。[NeurIPS 原始记录](https://proceedings.neurips.cc/paper/2021/hash/995693c15f439e3d189b06e89d145dd5-Abstract.html) |
| [33] | FreeMatch：半监督学习的自适应阈值 | Yidong Wang 等 12 人，首作者一致 | ICLR，2023 | 无传统连续页码 | **通过**。会议年是 2023，不应被预印本首发 2022 混淆。[ICLR 官方论文页](https://iclr.cc/virtual/2023/poster/11372) |
| [34] | SoftMatch：解决半监督学习中的数量—质量权衡 | Hao Chen 等 9 人，首作者一致 | ICLR，2023 | 无传统连续页码 | **通过**。稿件 trade-off 与官方题名 Tradeoff 的连字符差异不影响身份核验；可按正式题名统一。[ICLR 官方论文页](https://iclr.cc/virtual/2023/poster/11376) |
| [35] | 基于有效样本数的类别平衡损失 | Y. Cui、M. Jia、T.-Y. Lin、Y. Song、S. Belongie，一致 | CVPR，2019 | 9260–9269，与 IEEE 登记一致 | **通过**。CVF 的 9268–9277 属另一套页码。[出版记录](https://doi.org/10.1109/CVPR.2019.00949) |

**四、文献问题的具体处理**

**1. ScanNet200 应补原始基准来源。**

第 1 页结果概述以及实验数据集介绍用 [8] 对应 ScanNet200，而 [8] 是 2017 年 ScanNet 原始数据集论文。它能说明底层扫描数据来源，但未充分标明后来建立的 200 类长尾基准。建议保留 ScanNet 引用，并在 ScanNet200 首次使用和实验数据集处补引：David Rozenberszki、Or Litany、Angela Dai，《自然场景中语言引导的室内三维语义分割》，ECCV 2022，LNCS 13693，125–141，DOI 10.1007/978-3-031-19827-4_8。[ScanNet200 作者项目页](https://rozdavid.github.io/scannet200)、[作者机构书目](https://portal.fis.tum.de/en/publications/language-grounded-indoor-3d-semantic-segmentation-inthewild)、[正式出版记录](https://doi.org/10.1007/978-3-031-19827-4_8)

这是“引用来源不够准确完整”，不是“[8] 这篇文章是假的”，也不是 [8] 作者或页码写错。

**2. HOP3D 不应判成搜不到，但要补齐出版状态。**

已找到 arXiv:2603.19788，题名、6 位作者和顺序与稿件一致；作者在 arXiv 注释及项目主页标注 ICME 2026 录用。本次没有获得 IEEE 正式出版记录中的页码或 DOI，因此不把“论文总共 6 页”推导成“会议页码 1–6”。建议取得正式记录后补齐；若尚无可核验的正式元数据，采用可追溯的预印本编号，并准确注明已公布的录用状态。[arXiv 作者发布记录](https://arxiv.org/abs/2603.19788)

**3. PointNet++ 和原型网络：保留页码版本差异，不做武断纠正。**

- [3] 稿件的 5099–5108 与常用索引记录一致；NeurIPS 目前官方 BibTeX 的 pages 字段为空。Curran 的正式纸本目录则列 PointNet++ 从 5100 开始，下篇从 5110 开始，由此推得纸本范围 5100–5109。
- [15] 稿件的 4077–4087 同样有索引记录支持；NeurIPS 官方 BibTeX 的 pages 字段也为空。Curran 目录列该文从 4078 开始，下篇从 4089 开始，由此推得纸本范围 4078–4088。

因此两条都标为“页码版本差异”，不计作已确认错引。如果统一采用 Curran 纸本作为书目依据，可以采用对应纸本页码；如果采用 NeurIPS 在线官方 BibTeX，应遵循其现有书目信息，并保留论文链接供追溯。不要仅用搜索结果多数票宣称某一组页码唯一正确。[Curran 出版目录](https://www.proceedings.com/content/039/039083webtoc.pdf)、[PointNet++ 官方条目](https://proceedings.neurips.cc/paper/2017/hash/d8bf84be3800d12f74d8b05e9b89836f-Abstract.html)、[原型网络官方条目](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)

**4. 下列 IEEE 页码已经匹配，不建议改回 CVF 页码。**

| 文献 | 稿件 / IEEE 登记页码 | CVF 开放版页码 | 本次判断 |
|---|---|---|---|
| [4] KPConv | 6410–6419 | 6411–6420 | 保留稿件页码 |
| [8] ScanNet | 2432–2443 | 5828–5839 | 保留稿件页码；另补 ScanNet200 引用 |
| [13] MiB | 9230–9239 | 9233–9242 | 保留稿件页码 |
| [14] PLOP | 4039–4049 | 4040–4050 | 保留稿件页码 |
| [16] AttMPTI | 8869–8878 | 8873–8882 | 保留稿件页码 |
| [18] GW | 21449–21458 | 21506–21515 | 保留稿件页码 |
| [25] SAM | 3992–4003 | 4015–4026 | 保留稿件页码 |
| [35] 类别平衡损失 | 9260–9269 | 9268–9277 | 保留稿件页码 |

依据为第三部分各条 DOI 对应的出版商登记记录；这些差异来自不同发布版本的分页体系。上表用于防止把“两个来源不同”误当成“稿件写错”，不要求在正式参考文献中同时放两套页码。

**5. 其他格式细节。**

[21]、[31] 可在卷号前明确 PMLR 系列，提高书目信息清晰度；[34] 可把题名连字符与官方题名统一。这些属于规范化建议，不是会议、年份或作者错配。ICLR 在线论文和 arXiv 预印本未列连续页码合理；BMVC 第 139 号写为文章编号合理。没有发现一律必须给所有文献补 DOI 才能投稿的本会专门要求。

**五、建议修改顺序及提交前复核**

1. 先补伦理合规独立章节，以及资助/利益冲突声明。资助、审批和利益关系必须依据作者真实情况填写；检查是否还需 AI 内容披露。
2. 首页 8 pt 脚注可保留。图 1–3 按实际可读性优化，优先放大较长且难读的说明、提高灰度对比；这属于质量建议，不再一律要求所有图内文字达到 9 pt。正文、图注、参考文献维持现有 9 pt。
3. 补 ScanNet200 原始基准引用；补证 HOP3D 出版状态；对 [3]、[15] 选择统一且可追溯的页码来源。
4. 重新取得 Overleaf 实际编译 PDF，复核技术内容仍不超过前 4 页、总共不超过 5 页，且新增声明、参考文献、字号与图表边界均合规。
5. 在线核对三位作者顺序、各自 ORCID、题名、摘要、联系方式及投稿数量，取得有效提交确认。截止以北京时间 2026-09-24 20:00 为准。[实际投稿入口](https://cmsworkshops.com/ICASSP2027/papers.php)

审核产物：[PDF 测量记录](C:/Ai/a800/新方法/双教师/output/audit_20260921/pdf_metrics.json)、[PDF 提取文本](C:/Ai/a800/新方法/双教师/output/audit_20260921/pdf_text.txt)、[第 4 页灰度预览](C:/Ai/a800/新方法/双教师/output/audit_20260921/page4_gray.jpg)、[NeurIPS 2017 出版目录证据图](C:/Ai/a800/新方法/双教师/output/audit_20260921/curran_pages.jpg)。Crossref 查询缓存含未被采用的相似候选，不能把缓存中的每个候选都视为已核实文献；以本报告逐条结论为准。

本次审核没有独立复现实验、验证原始数据真实性或对全部既有研究做穷尽性新颖性比较。格式与书目核验通过的项目，不代表会议必然录用，也不代替投稿系统的文档检查。


**2026-09-21 追加复核：与已录用样板和官网模板对照后的修正**

用户提供的样板为《面向少样本点云分割的变分推断不确定性感知原型学习》（UPL）。本地 PDF 带 arXiv:2603.19757v1 标记，是作者公开版本；arXiv 注释和作者项目页确认其为 ICASSP 2026 录用论文，项目页标为口头报告。可以据其观察已录用论文的排版惯例，但不能直接认定该文件就是 IEEE 最终出版版。[作者发布记录](https://arxiv.org/abs/2603.19757)、[作者项目页](https://fdueblab-upl.github.io/)

| 对照项目 | 用户提供的 UPL 样板 | du.pdf | 2027 官网示例 PDF | 修正判断 |
|---|---|---|---|---|
| 正文 | 8.966 PDF pt = 9 TeX pt | 8.966 PDF pt = 9 TeX pt | 9.963 PDF pt = 10 TeX pt；源码保留可选 ninept 设置 | 两篇论文均为正常 9 pt，不是全局缩成小于 9 pt |
| 脚注 | 7.970 PDF pt = 8 TeX pt | 同左 | 致谢脚注同为 7.970 PDF pt = 8 TeX pt | 可保留，撤回必须改大的结论 |
| 参考文献 | 9 TeX pt | 9 TeX pt | 10 TeX pt | 两篇论文均正常 |
| 表格主体 | 第 3 页主表约 8.692 PDF pt，即 8.73 TeX pt | 约 9 TeX pt | 无对应比较表格 | 样板存在轻微缩放，不能据此认定所有低于 9 pt 的内容都会被拒 |
| 图内文字 | 图 1 为栅格内容，普通标签明显小于正文，不能精确提取矢量字号 | 图 1 普通字约 4.30–8.60 PDF pt | 部分刻度约 4.92–5.28 PDF pt，明显小于正文 | 可读性建议；不机械判成明确不合规 |
| 正文行距 | 约 10.411 PDF pt | 约 10.411 PDF pt | 默认 10 pt 正文，非本项同设置对照 | 样板与你稿件的正文疏密设置相同 |

测量来源为用户指定两份 PDF 和从 [ICASSP 2027 官网下载的示例 PDF](https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/Template.pdf)。官方样例文字自身也写 9 pt 下限，但成品脚注、图内刻度实际更小，这一内在差异应在审核时明确说明。此前只按文字下限把脚注、全部图中文字列为必改项，过于严格，已修正上文 F14、F15 及修改顺序。

图内坐标刻度和长句式模块说明承担的阅读负担不同，因此“都有小字”不能证明每幅图同样易读；仍应以实际大小下能否快速辨认作为优化依据。伦理和利益冲突声明则是 2027 会议政策明确要求的内容，不能仅凭 2026 作者公开版本未写就取消本届要求。[2027 会议政策](https://2027.ieeeicassp.org/about/sps-policies/)
