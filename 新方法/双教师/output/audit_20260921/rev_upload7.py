# -*- coding: utf-8 -*-
"""ICASSP 2027：上传最新 Overleaf 产物 v542 覆盖当前提交。"""
import os, time, re, hashlib, shutil

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright
import pymupdf

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
SRC = "output/audit_20260921/du_v557.pdf"
UP = "output/audit_20260921/du.pdf"

# 上传前内容自检
doc = pymupdf.open(SRC)
full = "\n".join(p.get_text() for p in doc)
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))
print("源文件自检: %d 页 / %d 字节 (%.2f MiB)" % (doc.page_count, os.path.getsize(SRC),
                                             os.path.getsize(SRC) / 1048576))
print("  第5页文献 %d 条 [%d]..[%d] | 第5页小节 %s" % (
    len(nums), nums[0], nums[-1],
    re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", doc[4].get_text())))
print("  XXX/TODO/DRAFT 残留: %d" % sum(len(re.findall(k, full)) for k in ("XXX", "TODO", "DRAFT")))

shutil.copyfile(SRC, UP)
print("\n上传源 -> %s   sha256=%s" % (UP, hashlib.sha256(open(UP, "rb").read()).hexdigest()))

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100}, accept_downloads=True)
    page = ctx.new_page()

    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(1.5)

    t = page.input_value('[name="PaperTitle"]')
    a = page.input_value('[name="PaperAbstract"]')
    print("\n元数据: 题名 %d 字符 / 摘要 %d 字符" % (len(t), len(a)))

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    at = re.sub(r"\s+", " ", page.inner_text("body"))
    m = re.search(r"Author List (.*?)REPEAT", at)
    print("作者: %s" % (m.group(1).strip()[:120] if m else "?"))

    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)
    before = re.sub(r"\s+", " ", page.inner_text("body"))
    mb = re.search(r"Paper Submitted ([^:]+):", before)
    print("上传前系统记录: %s" % (mb.group(1) if mb else "?"))

    page.set_input_files("#fileToUpload", UP)
    page.click('input[name="Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=180000)
    time.sleep(5)

    page.screenshot(path=OUT + "/step12_after.png", full_page=True)
    after = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step12_after.txt", "w", encoding="utf-8").write(after)
    print("\n=== 上传结果 ===")
    print(after[:600])
    b.close()
