# -*- coding: utf-8 -*-
"""ICASSP 2027：上传最新 Overleaf 产物 v540 覆盖当前提交。"""
import os, time, re, hashlib, shutil

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
SRC = "output/audit_20260921/du_v540.pdf"
UP = "output/audit_20260921/du.pdf"

shutil.copyfile(SRC, UP)
print("上传源: %s -> %s" % (SRC, UP))
print("  %d 字节  sha256=%s" % (os.path.getsize(UP), hashlib.sha256(open(UP, "rb").read()).hexdigest()))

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

    # 上传前核对元数据未被改动
    t = page.input_value('[name="PaperTitle"]')
    a = page.input_value('[name="PaperAbstract"]')
    k = page.input_value('[name="PaperKeywords"]')
    print("\n题名长度 %d / 摘要 %d 字符 / 关键词 %d 字符" % (len(t), len(a), len(k)))
    print("题名: %s" % t[:70])

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)

    at = re.sub(r"\s+", " ", page.inner_text("body"))
    m = re.search(r"Author List (.*?)REPEAT", at)
    print("作者: %s" % (m.group(1).strip()[:130] if m else "?"))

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

    page.screenshot(path=OUT + "/step6_after.png", full_page=True)
    after = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step6_after.txt", "w", encoding="utf-8").write(after)
    print("\nURL:", page.url)
    print("\n=== 上传结果 ===")
    print(after[:700])
    b.close()
