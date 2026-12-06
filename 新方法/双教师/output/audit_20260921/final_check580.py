import pymupdf, re, json, unicodedata, os, time, difflib

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

# ---- 1. 从系统读取全部元数据 ----
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1500, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(1.5)
    SYS = {
        "title": page.input_value('[name="PaperTitle"]'),
        "abstract": page.input_value('[name="PaperAbstract"]'),
        "keywords": page.input_value('[name="PaperKeywords"]'),
        "topic1": page.evaluate("() => { const s=document.getElementById('Topic1'); return s.options[s.selectedIndex].text.trim(); }"),
        "topic2": page.evaluate("() => { const s=document.getElementById('Topic2'); return s.options[s.selectedIndex].text.trim(); }"),
        "source": page.evaluate("() => (document.querySelector('[name=AuthorSource]:checked')||{}).value || '(none)'"),
    }
    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    authors = []
    n = page.locator('button[value="Edit"]').count()
    for i in range(n):
        page.locator('button[value="Edit"]').nth(i).click()
        time.sleep(1.6)
        a = page.evaluate("""() => { const o={};
            document.querySelectorAll('form input, form select').forEach(e=>{
                if(!e.name) return;
                if(['hidden','button','submit','file'].includes(e.type)) return;
                if(e.type==='checkbox'||e.type==='radio'){ if(e.checked) o[e.name]=e.value; return; }
                const v=(e.value||'').trim(); if(v) o[e.name]=v.slice(0,120);
            }); return o; }""")
        authors.append(a)
    b.close()
SYS["authors"] = authors
json.dump(SYS, open(OUT + "/system_meta_final.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---- 2. 从 PDF 提取 ----
doc = pymupdf.open("output/audit_20260921/du_v580.pdf")
p1 = doc[0].get_text()
full = "\n".join(p.get_text() for p in doc)

def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"\s+", " ", s).strip()

def squash(s):
    return re.sub(r"[\s\-\u00ad]", "", norm(s))

def verdict(a, b):
    return "✅ 一致" if squash(a) == squash(b) else "❌ 不一致"

print("=" * 80)
print("投稿系统记录  vs  PDF 内容  —— 逐字段核对")
print("=" * 80)

# 题名
m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", p1, re.S)
pdf_title = norm(m.group(1)) if m else ""
print("\n【1】题名")
print("   系统: %s" % SYS["title"])
print("   PDF : %s" % pdf_title)
print("   -> %s" % verdict(SYS["title"], pdf_title))

# 摘要
m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", p1, re.S)
pdf_abs = norm(m.group(1)) if m else ""
print("\n【2】摘要")
print("   系统 %d 字符 / %d 词" % (len(SYS["abstract"]), len(SYS["abstract"].split())))
print("   PDF  %d 字符 / %d 词" % (len(pdf_abs), len(pdf_abs.split())))
print("   -> %s" % verdict(SYS["abstract"], pdf_abs))
if squash(SYS["abstract"]) != squash(pdf_abs):
    sm = difflib.SequenceMatcher(None, squash(SYS["abstract"]), squash(pdf_abs))
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print("      %-8s 系统=%r PDF=%r" % (tag, squash(SYS["abstract"])[i1:i2], squash(pdf_abs)[j1:j2]))

# 作者
print("\n【3】作者（姓名 / 顺序 / 单位 / ORCID）")
pdf_authors_line = [l.strip() for l in p1.split("\n") if re.match(r"^(Qifei|Yaofo|Cen)\b", l.strip())]
print("   PDF 作者行: %s" % (pdf_authors_line or "(未找到)"))
for i, a in enumerate(SYS["authors"], 1):
    nm = "%s %s" % (a.get("NameFirst", ""), a.get("NameLast", ""))
    oid = a.get("ORCid", "")
    print("   [%d] %-14s %-38s ORCID %s" % (i, nm, a.get("Affiliation", ""), oid))
    print("        姓名在 PDF 中: %s | ORCID 在 PDF 中: %s | 邮箱在 PDF 中: %s" % (
        "✅" if nm in p1 else "❌", "✅" if oid and oid in p1 else "❌",
        "✅" if a.get("Email") and a["Email"] in p1 else "— (PDF 未印)"))
sys_order = [("%s %s" % (a.get("NameFirst", ""), a.get("NameLast", ""))) for a in SYS["authors"]]
pdf_order = []
for nm in sys_order:
    if nm in p1:
        pdf_order.append(nm)
print("   系统顺序: %s" % sys_order)
print("   顺序一致: %s" % ("✅" if sys_order == pdf_order else "❌"))

# 关键词
m = re.search(r"Index Terms[—\-–:]*\s*(.*?)\s*1\.\s*INTRODUCTION", p1, re.S)
pdf_kw = norm(m.group(1)) if m else ""
print("\n【4】关键词 / Index Terms")
print("   系统: %s" % SYS["keywords"])
print("   PDF : %s" % pdf_kw)
print("   -> %s  （系统 %d 项 / PDF %d 项，规定至多 5 项）" % (
    verdict(SYS["keywords"], pdf_kw),
    len([x for x in SYS["keywords"].split(",") if x.strip()]),
    len([x for x in pdf_kw.split(",") if x.strip()])))

# 主题 / 来源
print("\n【5】主题分类与作者来源（PDF 无对应字段）")
print("   Primary  : %s" % SYS["topic1"])
print("   Secondary: %s" % SYS["topic2"])
print("   来源     : %s" % SYS["source"])

# 附加
print("\n【6】附加检查")
print("   页数: %d | 文献: %d 条" % (doc.page_count,
      len(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))))
print("   页码残留: %d | XXX/TODO/DRAFT: %d" % (
    sum(len([1 for blk in pg.get_text("dict")["blocks"] if blk.get("type") == 0
             for ln in blk["lines"] for sp in ln["spans"] if sp["text"].strip() and sp["bbox"][1] > 755])
        for pg in doc),
    sum(len(re.findall(k, full)) for k in ("XXX", "TODO", "DRAFT"))))
