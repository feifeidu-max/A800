# -*- coding: utf-8 -*-
"""严格只读：只读取投稿系统当前值，不点击任何会提交表单的按钮。"""
import os, time, re, json, hashlib, subprocess

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright
import pymupdf

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')          # 只查询，不改数据
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)

    print("=== 系统里保存的字段（只读）===")
    title = page.input_value('[name="PaperTitle"]')
    abstr = page.input_value('[name="PaperAbstract"]')
    kw = page.input_value('[name="PaperKeywords"]')
    t1 = page.evaluate("() => { const s=document.getElementById('Topic1'); return s.options[s.selectedIndex].text.trim(); }")
    t2 = page.evaluate("() => { const s=document.getElementById('Topic2'); return s.options[s.selectedIndex].text.trim(); }")
    src = page.evaluate("() => (document.querySelector('[name=AuthorSource]:checked')||{}).value || '(none)'")
    print("  题名 (%d 字符): %s" % (len(title), title))
    print("  摘要 (%d 字符 / %d 词)" % (len(abstr), len(abstr.split())))
    print("  关键词 (%d 项): %s" % (len([x for x in kw.split(',') if x.strip()]), kw))
    print("  Primary  : %s" % t1)
    print("  Secondary: %s" % t2)
    print("  作者来源 : %s" % src)
    # 注意：不点 Continue to Author Entry（那会提交表单刷新时间戳）
    b.close()

print()
print("=== 下载当前生效文件并比对（只读）===")
ck = "output/audit_20260921/kit/ckro2.txt"
if os.path.exists(ck):
    os.remove(ck)
subprocess.run(["curl", "-sL", "--noproxy", "*", "-c", ck, "-A", "Mozilla/5.0",
                BASE + "FindPaperStatus.asp", "-o", os.devnull], check=False)
s = open("output/audit_20260921/kit/status_ro.html", encoding="utf-8", errors="ignore").read()
m = re.search(r"Current Submitted Paper.*?href=\"(Uploads/Proposals/PaperNum/5076/[0-9]+_[0-9]+_5076\.pdf)\"", s, re.S)
url = BASE + m.group(1) if m else None
print("  当前生效: %s" % (m.group(1) if m else "?"))
if url:
    out = "output/audit_20260921/submitted_now.pdf"
    subprocess.run(["curl", "-sL", "--noproxy", "*", "-b", ck, "-A", "Mozilla/5.0",
                    "-e", BASE + "FindPaperStatus.asp", url, "-o", out], check=False)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print("  系统件 sha256: %s" % h)
    print("  我最后上传的 : %s" % hashlib.sha256(open("output/audit_20260921/du_v580.pdf", "rb").read()).hexdigest())
    print("  >>> %s" % ("一致 ✅" if h == hashlib.sha256(open("output/audit_20260921/du_v580.pdf","rb").read()).hexdigest() else "不一致 ❌"))
    d = pymupdf.open(out)
    seen = {}
    for pg in d:
        for f in pg.get_fonts(full=True):
            seen[f[3]] = f
    bad = []
    for bf, f in seen.items():
        try:
            info = d.extract_font(f[0]); emb = bool(info and info[3])
        except Exception:
            emb = False
        if not emb or not re.match(r"^[A-Z]{6}\+", bf):
            bad.append(bf)
    print("  %d 页 | 字体 %d 个 | 问题字体: %s" % (d.page_count, len(seen), bad if bad else "无 ✅"))
    print("  文献 %d 条" % len(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text()))))
