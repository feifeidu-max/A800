import pymupdf, re, json, unicodedata, difflib, os, time

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(1.5)
    sys_abs = page.input_value('[name="PaperAbstract"]')
    sys_title = page.input_value('[name="PaperTitle"]')
    b.close()

json.dump({"title": sys_title, "abstract": sys_abs},
          open("output/audit_20260921/kit/system_meta_now.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

doc = pymupdf.open("output/audit_20260921/du_v555.pdf")
p1 = doc[0].get_text()
m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", p1, re.S)
pdf_abs = m.group(1).strip() if m else ""


def squash(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"[\s\-\u00ad]", "", s)


a, bb = squash(sys_abs), squash(pdf_abs)
print("=" * 78)
print("投稿系统里的摘要  vs  PDF 里的摘要")
print("=" * 78)
print("  系统: %d 字符（含空白） / squash 后 %d" % (len(sys_abs), len(a)))
print("  PDF : %d 字符（含空白） / squash 后 %d" % (len(pdf_abs), len(bb)))
print("  >>> 完全一致: %s" % ("是" if a == bb else "否 ❌"))

if a != bb:
    print("\n【差异明细】")
    sm = difflib.SequenceMatcher(None, a, bb)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print("  %-8s 系统=%r  PDF=%r" % (tag, a[i1:i2], bb[j1:j2]))

print("\n【系统摘要原文】")
print("  " + sys_abs)
print("\n【PDF 摘要原文】")
print("  " + re.sub(r"\s+", " ", pdf_abs))
