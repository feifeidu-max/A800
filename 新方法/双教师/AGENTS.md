# 工作约定（本工作区）

## 汇报语言
- 向用户汇报、解释、写报告时，**一律使用中文**。
- 引用论文内容时（英文 LaTeX 原文、师兄或用户对英文版的改动等），**先翻译成中文再汇报**，不要直接粘贴英文原文。
- 这条只约束"汇报语言"：论文文件本身仍按投稿要求维护（英文版 = 英文，中文完稿 = 中文）。

（由用户于 2026-09-12 明确要求："以后都是"，如需取消可直接删除本文件或本节。）

## 写作约定：缩写的首次出现
- **概念类缩写**（本文自有的任务/术语，如 GFS-PCS、VLM）：在每一章（含 Abstract）**第一次出现**时先写全称再缩写，不允许"上一章展开过、本章直接用"。
- **度量/通用技术缩写**（HM、IoU、mIoU、CE、ECE 等）：大家都懂，**不做全称展开**，保持简洁写法。
- **别人的方法/骨干名缩写**（HOP3D、GFS-VL、RegionPLC、Open3DIS、ISBNet、AttMPTI、CLIP、SAM、Grounded-SAM、PTv3 等）：要么在首次出现处**打上引用标签**（如 HOP3D \cite{hop3d}），要么写出全称。二者取一即可。
- 数据集名（ScanNet200、ScanNet++ 等）在首次出现处带引用即可。

（由用户于 2026-09-13 提出，同日澄清范围："指标 HM 和 IoU 不需要完整写，我说的是那些别人的方法缩写，要么打上引用标签例如 hop3d，要么就写好全称"；"ce 和 ece 这些大家都懂的也不用"。）

## 修改与推送流程
- **默认改完就推送，不必等用户说"推送"**；但顺序必须是**先报告改动内容、再推送**（同一轮内，报告在前、推送在后）。
- 默认推送目标是**英文版 Overleaf**（项目 `6a9bd93f0f457c902636e35c`）；GitHub 与中文版 Overleaf 仍需用户明确指示。
- 推送后核验：内容与本地一致（LF 归一化）、Overleaf 远程编译 Errors 0。

（由用户于 2026-09-13 明确要求："现在开始，你默认改完就推送，不过你要先报告完再推送"。）

## 改动前先确认 Overleaf 有没有被人动过（最小步骤，别拉整包）
- **所有 Overleaf 项目都适用**：每次修改、上传覆盖或同步前，先核对本次实际操作的项目最新历史，确认自上次读取后是否有新改动；不能拿 ICASSP 项目的历史代替 PDCAT 或其他项目的检查。PDCAT 项目为 `6ae1669bf86e28565c4353f9`。用户要求在网页端检查时，在对应项目的 Overleaf History 中查看；不要依赖本地旧稿判断云端是否有变化。
- 如果有新改动，先读取和对齐相关远程内容，保留他人修改，再基于最新稿操作；如果无法确认最新状态，不覆盖云端。需要本地同步时只同步受影响的文件，不无条件拉取整包。较长操作或上传覆盖前，再确认期间没有出现新改动。
- **ICASSP 英文版具体流程**：每次要动论文之前（改 `.tex`、推送、重新编译取 PDF、跑任何基于当前稿的判断），先跑一次：

  ```bash
  python overleaf_work/ol_lastmod.py 6a9bd93f0f457c902636e35c
  ```

  只打一次 `/project/<id>/updates?min_count=1` 历史接口（**约 1.6 秒**），打印最新版本号、最后改动时间、改动文件、改动者，
  并与上次读取时记录的版本号比较。
- **退出码即结论**：`0` = 版本号未变（无新改动，本地基线有效，直接动手）；`3` = 有新改动，**这时才**拉取对齐：
  `python overleaf_work/pull_ol.py <project_id> <out_dir> main.tex spconf.sty`，再做 LF 归一化 diff
  （`diff <(tr -d '\r' < 远程/main.tex) <(tr -d '\r' < 本地/main.tex)`），**以远程为准**更新基线后再改。
- 读完/改完某一版后，用 `python overleaf_work/ol_lastmod.py <project_id> --mark` 把该版本记为"已读取"，
  下次比较才有基准；状态存在 `~/.olsauth/lastseen_<project_id>.json`。`--show` 可只看最近 5 条历史（谁、何时、动了哪个文件）。
- **不要**每次无脑拉 zip 比 diff——整包约 5–10 秒且要落盘，只在退出码 3 时才做。
- **文件大小相同 ≠ 内容没变**：改页码这类等长替换（`9233--9242` → `9230--9239`）不改变字节数；
  所以"没新版本"要以历史接口的版本号为准，一旦版本号变了就必须真 diff，不能用 `ls -la` 的 size/时间戳代替比对。

（2026-09-18 教训：用户更新后 `main.tex` 仍是 38,152 字节，险些据此误判"没改动"，实际三条文献页码已被修正。）

（由用户于 2026-09-18 明确要求："你每次修改前都要更新一下看看当前最新的overleaf是否已经产生改动"；
同日追加："只取看 overleaf 的最新历史记录在你读取的时间点之后有没有被人动过的最小步骤就行…不要大费周章把这个拉下来做比较这样太浪费时间了"。）

## 版面判定必须以 Overleaf 产物为准
- 本地 tectonic 用 XeTeX、Overleaf 用 pdfLaTeX，**同一份源码的分页会不同**，不能用本地编译的 PDF 判断"是否超出页数/某段落在第几页"。
- 正确做法：用 `overleaf_work/grab_ol_pdf2.py <project_id> out.pdf`（打开编辑器、等 "Download PDF" 按钮就绪再点，事件驱动，约 9 秒）把 Overleaf 真正编译出的 PDF 抓下来，再用 pymupdf 量分页、渲染截图核对。

（2026-09-13 教训：曾据本地 XeTeX 产物误判"正文超出 0.27 页"，实际 Overleaf 产物中正文正好在第 4 页结束。）

## Overleaf 推送/编译/取 PDF：走快速路线（HTTP 直传）
- **Windows 侧直接跑同名脚本即可，不需要 WSL**：快速路线是纯 HTTP，与平台无关。
  - 推送：`python overleaf_work/ol_push_local.py --project-id <id> --folder <目录> [--files a.tex b.sty]` → 约 5 秒（HTTP 直传约 2 秒 + zip 字节级核验约 3 秒）。
  - 编译：`python overleaf_work/ol_compile_local.py --project-id <id>` → 约 5 秒；输出 JSON 里 `"mode": "http"`、`errors`（读 `stats.latexmk-errors`），切编译器仍走 UI。
  - 取 PDF：`python overleaf_work/grab_ol_pdf2.py <id> out.pdf` → 约 9 秒（事件驱动等 "Download PDF" 按钮就绪）。
- **怎么确认走的是快速路线**：推送打印 `[push] 路径=http 用时 x.xs`；编译 JSON 里 `"mode": "http"`。看到 `browser` / `"mode": "ui"` 就是回退了浏览器路径（慢 10 倍以上）。
- 快速实现细节：`POST /project/<id>/upload?folder_id=<根目录id>` + 现取的 `X-CSRF-Token`；folder_id 每项目首次抓一次、缓存在 `~/.olsauth/folder_ids.json`，缓存可疑时加 `--refresh-folder-id`。任何一步失败自动回退浏览器实现，老用法不会坏。
- 技能文档：`D:\Users\feifei\.zcode\skills\overleaf-control\SKILL.md`（含凭据位置、cookie 过期重登、接口边界）。

（由用户于 2026-09-15 明确要求："Windows 侧直接用 Windows 的 python 跑同名脚本就行——快速路线是纯 HTTP，与平台无关"；实测推送 5.4s / 编译 4.7s / 取 PDF 9.3s。）

## 服务器访问：使用 `ssh a800`
- 连计算服务器（A800 那台）**使用 `ssh a800`**。此约定按用户于 2026-09-20 的最新说明更新，覆盖此前使用 `ssh 800` 的约定；本日已实测登录成功。
- **2026-11-05 起走新跳板机**（旧 `a800-jump` 120.24.72.185 已失效）：公网 `frp-leg.com:38936`，账号 `gpu-jump`（**只允许端口转发，无 shell、无 sftp**，密码认证）。本机 `~/.ssh/config` 的 `a800` 已改为 `ProxyCommand "/d/Users/feifei/.ssh/a800_proxy.sh" %h %p`，该脚本自动用 `~/.ssh/gpu_jump_askpass.sh`（mode 700）回答跳板密码，因此 **`ssh a800` 不需要任何环境变量**，脚本/监督器照旧可直接调用。
  - 坑：本机 Clash 会把 `frp-leg.com` 解析成 fake-IP（198.18.x.x），走域名会在 banner 阶段超时；配置里用真实 IP `157.148.128.227`（DNS 另有 `59.36.97.245`，前者不通时改 `Host gpu-jump-ip` 的 HostName）。
  - 3090 服务器：`ssh 3090-via-pi`（内网 `10.10.40.87:22`，同样经 gpu-jump）。**2026-11-05 实测 duqifei 的密钥被拒**，需用户提供 3090 的账号/密码后再补配置。
- 抓 PDF 用 `overleaf_work/grab_ol_pdf2.py`（点 "Download PDF" 按钮，比 `grab_ol_pdf.py` 拦截请求更稳）；量溢出用 `overleaf_work/overfull3.py`（先跑 `overfull2.py` 标定版心右界）。
- 用 pymupdf：`python overleaf_work/pdfpng.py x.pdf 前缀 120` 渲染页面截图。
- **注意 Git Bash heredoc / `python -c` 会吃掉反斜杠**（`\\section` 变成 `\section`、`\n` 变成换行），涉及反斜杠的脚本一律先 Write 成文件再运行。

（2026-09-14 曾要求使用 `ssh 800`；2026-09-20 用户更新为："现在是通过ssh a800链接服务器，你有疑问的东西可以去服务器上验证"。）

## 符号定义
- 论文里出现的**每一个数学符号都必须在正文中有定义**（含分位数、指示函数、每个可调系数）。新增定义时不要因此压缩实验数字。

（由用户于 2026-09-14 明确要求："这是个很严重的问题，所有符号必须都要在正文中有定义，你逐个核查并补全，先不用管页数超限制。"）

## 英文版 Overleaf 项目已改名为 `du`（2026-09-20，所有 agent 必读）
- 目的：满足 ICASSP 2027 paper kit "The filename of the document file should be the first author's last name, followed by the appropriate extension"——第一作者 Qifei Du，**浏览器里点 "Download PDF" 下载下来的文件必须叫 du.pdf**。
- 原理：Overleaf 的 PDF 下载名跟的是**项目名**，不是根文档名。所以做法是把项目 `ICASSP2027_DualTeacher` 改名为 **`du`**（`POST /project/<id>/rename`，JSON 字段 `{"newProjectName": "du"}`），下载名即 `du.pdf`（已用 playwright 截获 `download.suggested_filename` 实证）。**主文件仍叫 `main.tex`，没有改名**（曾一度误改成 du.tex，已当场退回，本地/云端均已是 main.tex）。
- 对所有 agent 的影响：所有命令照旧用 `main.tex`，不需要任何改动；唯一变化是项目列表里英文版显示为 **du**（`6a9bd93f0f457c902636e35c` 不变），中文两个项目名未动。
- 可复用脚本：`overleaf_work/check_download_name.py`（验证下载名）、`revert_and_rename_project.py`（doc 改名回退 + 项目改名参考实现）。2026 改版后 websocket 已抓不到文件树，`/entities` 接口只给路径不给 id；**同名上传是 upsert、返回现存文档 entity_id**，这是拿到 doc id 的可靠办法。

（由用户于 2026-09-20 明确要求："我是要让下载下来的pdf也能改名，不是tex改名"——依据 kit 原文第一作者 Qifei Du → du.pdf。）

## 标准修改流程：改本地 → 推 Overleaf → 覆盖 ICASSP 投稿系统（2026-09-24 起固定）

用户说"我更新了 overleaf，请上传到 icassp"或提出任何论文改动时，**一律走这五步**：

1. **查 Overleaf**：`python overleaf_work/ol_lastmod.py 6a9bd93f0f457c902636e35c`（退出码 0 = 无新改动）。
2. **改 + 推**：改 `ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex` → `python overleaf_work/ol_push_local.py --project-id 6a9bd93f0f457c902636e35c --folder ICASSP2027投稿/ICASSP2027_DualTeacher --files main.tex`（须打印 `[push] 路径=http` + 核验 True）。
3. **编译核验**：`python overleaf_work/ol_compile_local.py --project-id 6a9bd93f0f457c902636e35c`（须 `"mode": "http"`、`"errors": 0`）。
4. **抓产物**：`python overleaf_work/grab_ol_pdf2.py 6a9bd93f0f457c902636e35c <out.pdf>`。
5. **覆盖投稿系统**（见下节），**并核验哈希一致**。

### 投稿系统操作要点

- 入口：`https://cmsworkshops.com/ICASSP2027/Papers/FindPaper.asp`，论文号 **5076**、口令 **EFAF0A5B**。
- 修订流程（多步 ASP 表单，用 playwright 走）：填论文号+口令 → 勾 `IEEEPrivacyAgree` / `IEEETermsAgree` / `attestation` 三个框 → `Continue to Author Entry` → `Continue to Verification and File Upload` → `set_input_files('#fileToUpload', ...)` → 点 `input[name="Upload"]`。
- **上传文件名必须是 `du.pdf`**（Kit 要求 = 第一作者姓）。传前先 `cp` 成 `du.pdf`，否则系统回执会记成别的名字（曾误传成 `du_v555.pdf`）。系统存储时会自动加时间戳前缀，这是 Kit 明文规定的正常行为。
- 可复用脚本：`output/audit_20260921/rev_upload*.py`（每个版本一个，改 `SRC` 路径即可）。

### ⚠️ 每次都要检查**标题和摘要**有没有变

**投稿系统里的标题、摘要字段不会随 PDF 自动更新。** 论文一改这两项，系统里就挂着旧内容：

- 系统标题字段自己的提示原文："Title should be in ALL CAPS and should **EXACTLY match** the paper submitted."
- Kit 要求 the abstract "should be **identical** to the abstract text submitted electronically"。
- 实例：2026-09-23 正文删掉了 ScanNet200 的 1-shot 结果 `44.47/43.12`，系统摘要却还写着；2026-09-24 改了论文标题，系统标题也还挂着旧标题。

- 所以每次上传前，**必须比对系统标题/摘要与 PDF 的标题/摘要**（标题需全大写；摘要去连字符去空白后应完全相同）。
- 若不一致，从 LaTeX 源码取干净文本写入（**不要用 PDF 提取版**，PDF 有断词连字符），写入前后做**断言**：除目标字段外所有字段必须未变动。
- 参考实现：`output/audit_20260921/update_abstract.py`（改摘要）、`update_title.py`（改标题）。
- 改完在作者页和核验页各看一次标题，确认表单里也同步了。

### 上传后核验

状态页 `https://cmsworkshops.com/ICASSP2027/Papers/FindPaperStatus.asp`（论文号+口令）→ 取 `Current Submitted Paper` 的下载链接 → 下载后与本地产物比 `sha256sum`，**必须一致**。同时确认系统回执 `All required file uploads are complete.`、`Revised Submission Time Stamp` 已更新。

（由用户于 2026-09-24 明确要求："同步到 overleaf，然后覆盖到 icassp，以后都是这个修改流程"。）

## 两条已定的口径（2026-09-24，别再重复提）

- **中文完稿 `ICASSP2027投稿/中文完稿/` 是草稿，不用管、不用同步。** 英文版改动一律不要求同步到中文版；中文版 Overleaf 也不需要推。以后不要把它列为"待办"或"不一致"。
- **伦理合规声明与利益冲突声明：确定不写。** 依据是实测——ICASSP 2026 的 11 篇录用论文（含同实验室的 UPL 样板）**0 篇**写了 "Compliance with Ethical Standards"，而 2026 与 2027 的 SPS 政策原文完全相同（都写着 required）。所以这是"规则写了但实际不执行"，不必补。第 5 页保留 `6. ACKNOWLEDGMENT`（含两个基金号的资助声明）即可。

（由用户于 2026-09-24 明确确认："那就是圆满了，中文不用管，是草稿，伦理核对了其他人也没写，可以不写"。）

## 投稿已完成（2026-09-24 收尾状态）

- 系统生效件：`20260924062936_240978_5076.pdf`，sha256 `5cd6ea0f…`，= Overleaf **v577** 产物，2,293,290 字节，5 页。
- 状态：`Paper Upload COMPLETE` / `Paper Inspection IN PROGRESS` / `Technical Committee Review IN PROGRESS`。
- 全项合规审计结论：**唯一不符合项（图 1 内 `Times-Roman` 未嵌入）已修复**；其余全部达标。已知但接受的非阻塞项：图 1 内文字 4.3–6.5pt（官方 2027 示例同样低于 9pt）、首页标题顶 33.2mm vs 35mm（模板级偏差）、hop3d 无页码（ICME 2026 未上 Xplore）。
- 后续节点：2027-01-13 录用通知 → 01-27 终稿 → 02-10 作者注册 → 05-16~21 多伦多 MTCC 到场报告。

## CSCWD 2027 投稿（EasyChair）：永不点 Submit（2026-11-28 起长期有效）

- 用户明确要求"**以后都是不点 submit，记住**"：在 EasyChair（以及任何投稿系统）里，agent 只负责填写表单、上传/更新附件、核验字段，**最终的 Submit 按钮永远留给用户本人点击**。任何情况下都不得代点 Submit，也不得用脚本触发提交动作。
- 当前进行中的工作流（"我的 overleaf 已更新 → 你更新最新版到官网"）固定为：查 Overleaf 最新历史 → 云端编译 → 页面内抓取编译产物 PDF（不走浏览器下载按钮）→ 本地校验 → 替换 EasyChair 表单附件 → 逐字核验标题/摘要/关键词 → 停手等用户提交。
- 附件只存在于浏览器表单里（客户端 File 对象）：替换附件、核验时**不得刷新或关闭表单标签页**；会话过期时按既有流程重新登录并重开新表单填写。
- 投稿项目：Overleaf `6b08f7b548be0fb580a48892`（CSCWD 2027 - Support-Guided Indoor 3D Perception）；EasyChair 活表单以当次会话实际 URL 为准，旧表单标签页可能是会话已死的残留，不要用。
- **版本号口径（2026-11-29）**：一律使用 Overleaf 云端真实版本号（历史接口 `fromV/toV` 字段，如 v151），本地 PDF/tex 存档命名也用它；严禁再用"按同步次数自增"的自编号（v113/v115/v121 那套已作废）。
- **"上传"是明确的同步触发词（2026-11-29）**：用户还在改稿期间**不要**上传/同步到官网；只有用户说"上传"（= 已改完）时，才执行 Overleaf → EasyChair 的完整同步流程。上传前先核对历史版本号，确认云端在用户说"上传"之后没有更新的改动。
- **最终生效投稿（2026-11-29 提交；2026-11-30 全面更新至 v184）**：EasyChair 论文号 **1635**（submission id 7889272），页面 `https://easychair.org/conferences/submission?a=38049162&submission=7889272`。**当前最终状态（2026-11-30）**：
  - 作者 5 人：1. Qifei Du（通讯，South China University of Technology）、2. Huilin Cai（非通讯）、3. Xing Jin（非通讯）、4. Jianfeng Fan（通讯）、5. Bin Wang（通讯）。**后四位在 EasyChair 的机构统一为 119 字符全称 "Test Center of Electronic Components, China Electronic Product Reliability and Environmental Testing Research Institute"（用户 2026-11-30 最终确定：全称版本带 "The " 是 123 字符超 120 上限，只能去掉 "The "；该文字与 PDF 的 ² 机构全称一致，仅少 "The " 与城市）**。注意：author_update 表格的机构单元格有时渲染为空白但存储值正确（submission 页显示正常）。
  - PDF = Overleaf **v184** 构建，sha256 `1d09427779a6bdef42437587748661e3885247925f11bb5d54e0c23b7f4c0ab1`，3,832,922 字节，6 页，入库时间 Nov 30 07:47 UTC（EasyChair 文件名仍为 `CSCWD_2027_paper__1635.pdf`）。
  - 摘要 v182 版（987 字符，"On our HOP3D reproduction"），v184 未变；标题/关键词/topics 未变。v184 相对 v182 只改了两处：实验段一句改写 + 致谢改回基金资助声明（GuangDong 2026A1515010388 / CPSF GZC20251043）。
  - 历史：v174（2 作者）→ v175（单作者）→ v182（5 作者、双机构）→ v184（仅措辞+致谢）。
- **旧投稿 1599 已撤稿（2026-11-29，用户明确指示代理执行）**：原 3 作者版（v173 PDF，sha `de386df9…`）已通过 "Withdraw Without Email" 撤下，EasyChair 提示 "The submission has been withdrawn!"；撤稿后原 author 会话页会显示 Page Expired，属正常。
- **作者端更新入口已实证存在（2026-11-29）**：提交确认页提供 "Update information / Update topics / Update authors / **Update file**" 四个链接（即截止前可改字段、可重传 PDF）；截止后是否仍开放取决于主席设置，未验证。更新按钮的点击按约定仍留给用户。
- **会话超时教训（2026-11-29，一天内三次）**：EasyChair 空闲约 2 小时即过期，过期后已填表单与客户端附件全部作废（曾两次因此丢失整张表单）；且旧页面点 Submit 会静默失败（跳到 Page Expired，不落库——用户曾以为已提交）。所以：**填完表单后应尽快提交，不要跨长时间等待；提交后必须到 My Submissions 核实论文号出现**，不能只看页面跳转。


