import pymupdf, re, json, unicodedata, os, time, hashlib, difflib

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
PDF = "output/audit_20260921/du_v559.pdf"

# ================= 第 1 重：系统字段 =================
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1500, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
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
    SYS["authors"] = authors
    b.close()

# ================= 第 2 重：PDF 内容 =================
doc = pymupdf.open(PDF)
p1 = doc[0].get_text()
full = "\n".join(p.get_text() for p in doc)

def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"\s+", " ", s).strip()

def squash(s):
    return re.sub(r"[\s\-\u00ad]", "", norm(s))

def v(a, b):
    return "✅ 一致" if squash(a) == squash(b) else "❌ 不一致"

print("=" * 80)
print("第 1+2 重：投稿系统记录  vs  PDF 内容")
print("=" * 80)

m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", p1, re.S)
pdf_title = norm(m.group(1)) if m else ""
print("\n【1】题名")
print("   系统: %s" % SYS["title"])
print("   PDF : %s" % pdf_title)
print("   -> %s" % v(SYS["title"], pdf_title))

m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", p1, re.S)
pdf_abs = norm(m.group(1)) if m else ""
print("\n【2】摘要")
print("   系统 %d 字符 / %d 词" % (len(SYS["abstract"]), len(SYS["abstract"].split())))
print("   PDF  %d 字符 / %d 词" % (len(pdf_abs), len(pdf_abs.split())))
print("   -> %s" % v(SYS["abstract"], pdf_abs))

print("\n【3】作者")
for i, a in enumerate(SYS["authors"], 1):
    nm = "%s %s" % (a.get("NameFirst", ""), a.get("NameLast", ""))
    oid = a.get("ORCid", "")
    print("   [%d] %-14s %-38s ORCID %s" % (i, nm, a.get("Affiliation", ""), oid))
    print("        姓名在 PDF: %s | ORCID 在 PDF: %s" % (
        "✅" if nm in p1 else "❌", "✅" if oid and oid in p1 else "❌"))
sys_order = ["%s %s" % (a.get("NameFirst", ""), a.get("NameLast", "")) for a in SYS["authors"]]
print("   顺序 %s -> %s" % (sys_order, "✅ 与 PDF 一致" if all(n in p1 for n in sys_order) else "❌"))

m = re.search(r"Index Terms[—\-–:]*\s*(.*?)\s*1\.\s*INTRODUCTION", p1, re.S)
pdf_kw = norm(m.group(1)) if m else ""
print("\n【4】关键词")
print("   系统: %s" % SYS["keywords"])
print("   PDF : %s" % pdf_kw)
print("   -> %s" % v(SYS["keywords"], pdf_kw))

print("\n【5】主题 / 来源")
print("   Primary  : %s" % SYS["topic1"])
print("   Secondary: %s" % SYS["topic2"])
print("   来源     : %s" % SYS["source"])

# ================= 第 3 重：系统里那份 PDF 文件 =================
print("\n" + "=" * 80)
print("第 3 重：系统里实际生效的 PDF 文件")
print("=" * 80)
import subprocess
ck = "output/audit_20260921/kit/ckm.txt"
if os.path.exists(ck):
    os.remove(ck)
subprocess.run(["curl", "-sL", "--noproxy", "*", "-c", ck, "-A", "Mozilla/5.0",
                BASE + "FindPaperStatus.asp", "-o", os.devnull], check=False)
subprocess.run(["curl", "-sL", "--noproxy", "*", "-b", ck, "-A", "Mozilla/5.0",
                "-d", "PaperNum=5076&AccessCode=EFAF0A5B&Action=FindPaper&FindPaperNum=Find+Paper",
                BASE + "FindPaperStatus.asp",
                "-o", "output/audit_20260921/kit/status_triple.html"], check=False)
s = open("output/audit_20260921/kit/status_triple.html", encoding="utf-8", errors="ignore").read()
NEW = re.search(r"Uploads/Proposals/PaperNum/5076/([0-9]+_[0-9]+_5076\.pdf)", s)
mst = re.search(r"Revised Submission Time Stamp:</strong>\s*([^<]*)", s)
mtl = re.search(r"Paper Title:</strong>\s*(.*?)</p>", s, re.S)
print("   最新记录: %s" % (NEW.group(1) if NEW else "?"))
print("   Revised Submission Time Stamp: %s" % (mst.group(1).strip() if mst else "?"))
print("   状态页标题: %s" % (re.sub(r"\s+", " ", mtl.group(1)).strip() if mtl else "?"))
if NEW:
    subprocess.run(["curl", "-sL", "--noproxy", "*", "-b", ck, "-A", "Mozilla/5.0",
                    "-e", BASE + "FindPaperStatus.asp",
                    BASE + "Uploads/Proposals/PaperNum/5076/" + NEW.group(1),
                    "-o", "output/audit_20260921/submitted_triple.pdf"], check=False)
    h1 = hashlib.sha256(open("output/audit_20260921/submitted_triple.pdf", "rb").read()).hexdigest()
    h2 = hashlib.sha256(open(PDF, "rb").read()).hexdigest()
    d2 = pymupdf.open("output/audit_20260921/submitted_triple.pdf")
    print("   系统件 %d 页 / %d 字节" % (d2.page_count, os.path.getsize("output/audit_20260921/submitted_triple.pdf")))
    print("   系统件 sha256: %s" % h1)
    print("   本地产物 sha256: %s" % h2)
    print("   -> %s" % ("✅ 字节级一致" if h1 == h2 else "❌ 不一致"))
    t2 = d2[0].get_text()
    m2 = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", t2, re.S)
    print("   系统件标题: %s" % (re.sub(r"\s+", " ", m2.group(1)).strip() if m2 else "?"))
    n2 = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d2[-1].get_text())))
    print("   系统件: 文献 %d 条 | 第5页小节 %s" % (
        len(n2), re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", d2[4].get_text())))
