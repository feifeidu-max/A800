# -*- coding: utf-8 -*-
"""ICASSP 2027：上传 du (3).pdf 覆盖当前提交。"""
import os, time, re, hashlib

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
PDF = "D:/Users/feifei/Downloads/du (3).pdf"

print("待上传文件: %s" % PDF)
print("  %d 字节  sha256=%s" % (os.path.getsize(PDF),
      hashlib.sha256(open(PDF, "rb").read()).hexdigest()))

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

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)

    # 记录上传前的提交时间
    before_txt = re.sub(r"\s+", " ", page.inner_text("body"))
    m = re.search(r"Paper Submitted ([^:]+):", before_txt)
    print("\n上传前系统记录: Paper Submitted %s" % (m.group(1) if m else "?"))

    page.set_input_files("#fileToUpload", PDF)
    print("已选择文件，提交上传…")
    page.click('input[name="Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=180000)
    time.sleep(5)

    page.screenshot(path=OUT + "/step4_after_upload.png", full_page=True)
    open(OUT + "/step4_after_upload.html", "w", encoding="utf-8").write(page.content())
    after = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step4_after_upload.txt", "w", encoding="utf-8").write(after)

    print("\nURL:", page.url)
    print("\n=== 上传后页面文本 ===")
    print(after[:2600])
    b.close()
