# -*- coding: utf-8 -*-
"""Build the PDCAT 2026 special-issue CFP status spreadsheet."""
from datetime import date

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT = r"C:\Ai\a800\新方法\双教师\PDCAT扩刊\PDCAT2026_特刊CFP与截止日期.xlsx"
TODAY = date(2026, 12, 3)

PURPLE = "741B5B"
HEAD_FILL = PatternFill("solid", fgColor=PURPLE)
GREEN = PatternFill("solid", fgColor="C6EFCE")
YELLOW = PatternFill("solid", fgColor="FFF2CC")
GRAY = PatternFill("solid", fgColor="E7E6E6")
RED = PatternFill("solid", fgColor="FFC7CE")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

rows = [
    # no, abbr, full, publisher, official tag, SI title, cfp status, deadline, decision, link, note
    (1, "IoTJ", "IEEE Internet of Things Journal", "IEEE", "Special Issue",
     "未检索到 PDCAT 2026 专刊；走常设 Expanded Conference Papers 通道",
     "无专刊 CFP（常设通道）", None, "-", None,
     "https://ieee-iotj.org/expanded-conference-papers/",
     "官网标注 IF 5.039（期刊页 2024 IF 8.9）；常设通道无固定截止，需在会议论文基础上有实质扩展"),
    (2, "JSA", "Journal of Systems Architecture", "Elsevier", "Special Issue",
     "未检索到公开特刊页",
     "待确认（未见公开 CFP）", None, "-", None,
     "https://www.sciencedirect.com/journal/journal-of-systems-architecture",
     "CCF-B；官网标注 IF 4.3；ScienceDirect 反爬，且搜索引擎未见索引，可能尚未发布"),
    (3, "JPDC", "Journal of Parallel and Distributed Computing", "Elsevier", "Special Issue",
     "未检索到公开特刊页",
     "待确认（未见公开 CFP）", None, "-", None,
     "https://www.sciencedirect.com/journal/journal-of-parallel-and-distributed-computing",
     "CCF-B；官网标注 IF 4.0；同上，可能尚未发布"),
    (4, "PC", "Parallel Computing", "Elsevier", "Pending",
     "-",
     "未发布（官网标 Pending）", None, "-", None,
     "https://www.sciencedirect.com/journal/parallel-computing",
     "CCF-B；官网标注 IF 0.98；PDCAT 官网明确写 Pending，尚无特刊安排"),
    (5, "FGCS", "Future Generation Computer Systems", "Elsevier", "Special Issue",
     "未检索到公开特刊页",
     "待确认（未见公开 CFP）", None, "-", None,
     "https://www.sciencedirect.com/journal/future-generation-computer-systems",
     "CCF-C；官网标注 IF 5.79；同上，可能尚未发布"),
    (6, "JSC", "The Journal of Supercomputing", "Springer", "Special Issue",
     "Springer Collections 中无 PDCAT 2026 专刊",
     "无 PDCAT 专刊 CFP", None, "-", None,
     "https://link.springer.com/journal/11227/collections",
     "官网链接指向 JSC 投稿指南；在售 SI 均与 PDCAT 无关（如 PDSEC 2026、MPS 等）"),
    (7, "CCPE", "Concurrency and Computation: Practice and Experience", "Wiley", "Special Issue",
     "Near-Data Computing and Edge Storage Systems: Architectures and In-Situ Processing",
     "已发布，开放投稿", date(2027, 3, 31), "未标注中位值", None,
     "https://onlinelibrary.wiley.com/page/journal/15320634/homepage/call-for-papers/si-2026-001048",
     "CCF-C；官网标注 IF 2.09；客座编辑含 Cen Chen（华南理工，本文作者）；"
     "页面未写 PDCAT，但 PDCAT 官网直链此页；Wiley 页面原文 Submission deadline: 31 March 2027"),
    (8, "THPC", "CCF Transactions on High Performance Computing", "Springer（CCF 主办）",
     "Special Issue", "Selected Papers from PDCAT 2026",
     "已发布，开放投稿", date(2027, 2, 1), "初审中位 20 天", None,
     "https://link.springer.com/collections/hadhfhchdc",
     "CCF-C；IF 1.4（2025）；Springer 页面原文：Open for submissions / Submission deadline 01 February 2027"),
    (9, "HCIS", "Human-centric Computing and Information Sciences", "KCIA（韩国）",
     "Special Issue", "SI2026-06 Edge Computing Networking & Architectures",
     "已发布，开放投稿", date(2026, 12, 31),
     "首轮意见≤4 周；修回后≤2 周给录用", None,
     "https://www.hcisj.com/issues/issue_view.php?wr_id=39&type=1",
     "IF 3.9（官网标注）；投稿时 Article Type 选 SI2026-06；页面本身未写 PDCAT，但 PDCAT 官网直链此页"),
    (10, "IJPP", "International Journal of Parallel Programming", "Springer",
     "Special Issue", "Edge Computing Networking & Architectures",
     "已发布，开放投稿", date(2027, 2, 1), "初审中位 46 天", None,
     "https://link.springer.com/collections/feacfbdhce",
     "IF 1.1（2025）；Springer 页面原文：Open for submissions / Submission deadline 01 February 2027"),
    (11, "IJPCC", "International Journal of Pervasive Computing and Communications", "Emerald",
     "（官网未标 Special Issue，仅列刊）",
     "Advances in Efficient and Collaborative AI for Pervasive Systems",
     "已发布，开放投稿", date(2027, 8, 31), "未标注", None,
     "https://www.emerald.com/ijpcc/calls-for-submissions/2204/advances-in-efficient-and-collaborative-ai-for",
     "IF 0.9（官网标注）；客座编辑含 Cen Chen（华南理工，本文作者）；"
     "主题明确列了 distillation / 轻量推理，与本文最贴；开放 2026-12-01，截止 31/08/2027；"
     "页面未写 PDCAT，但 PDCAT 官网直链此页；索引类型需按单位要求另核"),
]

wb = Workbook()
ws = wb.active
ws.title = "特刊CFP总表"

headers = ["序号", "期刊简称", "期刊全称", "出版商", "PDCAT 官网标注", "特刊名称/主题",
           "CFP 状态", "投稿截止日期", "距截止（天）", "审稿速度参考", "链接", "备注"]
ws.append(headers)
for c in range(1, len(headers) + 1):
    cell = ws.cell(row=1, column=c)
    cell.fill = HEAD_FILL
    cell.font = Font(bold=True, color="FFFFFF", size=11)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER

for r in rows:
    no, abbr, full, pub, tag, si, status, ddl, decision, _x, link, note = r
    days = (ddl - TODAY).days if isinstance(ddl, date) else None
    ws.append([no, abbr, full, pub, tag, si, status, ddl if isinstance(ddl, date) else "—",
               days if days is not None else "—", decision, link, note])
    row = ws.max_row
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=row, column=c)
        cell.border = BORDER
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        if c in (1, 2, 4, 8, 9):
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    st = ws.cell(row=row, column=7)
    if status.startswith("已发布") or status.startswith("CFP 已上线"):
        st.fill = GREEN
    elif status.startswith("待确认"):
        st.fill = YELLOW
    elif status.startswith("无") or status.startswith("未发布"):
        st.fill = GRAY
    if isinstance(ddl, date):
        dc = ws.cell(row=row, column=8)
        dc.number_format = "yyyy-mm-dd"
        dc.font = Font(bold=True)
        if days is not None and days <= 30:
            dc.fill = RED
        elif isinstance(ws.cell(row=row, column=9).value, int):
            ws.cell(row=row, column=9).font = Font(bold=True, color="C00000")
    ws.cell(row=row, column=12).font = Font(size=9, color="404040")
    link_cell = ws.cell(row=row, column=11)
    if link:
        link_cell.hyperlink = link
        link_cell.font = Font(color="0563C1", underline="single", size=9)
    ws.row_dimensions[row].height = 46

widths = {"A": 5, "B": 9, "C": 34, "D": 15, "E": 20, "F": 40, "G": 16,
          "H": 13, "I": 9, "J": 20, "K": 46, "L": 50}
for col, w in widths.items():
    ws.column_dimensions[col].width = w
ws.row_dimensions[1].height = 30
ws.freeze_panes = "C2"
ws.auto_filter.ref = "A1:L12"

# ---- notes sheet ----
ws2 = wb.create_sheet("来源与口径")
notes = [
    ("PDCAT 2026 特刊 CFP 与截止日期 — 来源与口径", ""),
    ("", ""),
    ("整理时间", "2026-12-03（北京时间）"),
    ("官方名单（1/2）", "https://www.pd-cat.org/2026/  — 首页列出 11 个候选 SCI 期刊及 Special Issue / Pending 标注"),
    ("官方名单（2/2）", "https://www.pd-cat.org/2026/submission.html — 投稿页同一名单"),
    ("关键结论", "官网只给名单，不给截止日期；DDL 需逐刊到 CFP 页面核对"),
    ("第一档：已发布且有明确 DDL",
     "HCIS 2026-12-31（SI2026-06）；THPC 2027-02-01（Selected Papers from PDCAT 2026）；"
     "IJPP 2027-02-01（Edge Computing Networking & Architectures）；"
     "CCPE 2027-03-31（Near-Data Computing and Edge Storage Systems）；"
     "IJPCC 2027-08-31（Advances in Efficient and Collaborative AI for Pervasive Systems）"),
    ("第二档：CFP 页面已上线、DDL 未读取",
     "无——11 个刊中凡有公开 CFP 页面的 5 个（HCIS、THPC、IJPP、CCPE、IJPCC）均已读到明确截止日期"),
    ("CCPE 特别注意",
     "客座编辑含 Cen Chen（华南理工大学，本文作者）；截止 2027-03-31；"
     "主题偏近数据计算/边缘存储，需按该 SI 主题调整故事线"),
    ("IJPCC 特别注意",
     "客座编辑含 Cen Chen（华南理工，本文作者）；截止 2027-08-31，是目前最晚的一条线；"
     "主题明确包含 distillation 与轻量推理，与本论文最贴；但期刊层次最低（IF 0.9），索引类型按单位要求确认"),
    ("第三档：官网标 Special Issue 但未见公开 CFP",
     "JSA、JPDC、FGCS。ScienceDirect 反爬且搜索引擎未见索引，判断为尚未发布或仅内部约稿，需持续盯"),
    ("第四档：无 PDCAT 专刊",
     "JSC（Springer Collections 无 PDCAT 2026 专刊，官网链接只是投稿指南）；"
     "IoTJ（无专刊页，走常设 Expanded Conference Papers，无固定 DDL）；"
     "PC（官网明确标 Pending）"),
    ("容易混淆", "TCIS 不在 2026 名单；2026 官网只有上表 11 个刊（往年 PDCAT 网站出现过 TCIS）"),
    ("日期口径", "以各刊 CFP 页面显示为准：Springer 集合页显示 01 February 2027；HCIS 显示 31 December 2026；"
     "官网未统一注明 AoE，按期刊页面字面日期理解"),
    ("提醒", "HCIS 距今仅 28 天，是当前唯一“近期可投”的已发布特刊；THPC/IJPP 还有 60 天"),
]
for i, (k, v) in enumerate(notes, start=1):
    ws2.cell(row=i, column=1, value=k)
    ws2.cell(row=i, column=2, value=v)
    ws2.cell(row=i, column=1).font = Font(bold=True, size=10)
    ws2.cell(row=i, column=2).alignment = Alignment(wrap_text=True, vertical="top")
    ws2.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    if i == 1:
        ws2.cell(row=i, column=1).font = Font(bold=True, size=14, color=PURPLE)
ws2.column_dimensions["A"].width = 30
ws2.column_dimensions["B"].width = 110
ws2.row_dimensions[1].height = 24

wb.save(OUT)
print("saved:", OUT)
