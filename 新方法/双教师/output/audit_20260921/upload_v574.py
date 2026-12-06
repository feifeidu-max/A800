# -*- coding: utf-8 -*-
"""ICASSP 2027：上传含新作者（4 人）的 PDF，并核对作者列表。"""
import os, time, re, hashlib, shutil

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
SRC = "output/audit_20260921/du_v574.pdf"
UP = "output/audit_20260921/du.pdf"

shutil.copyfile(SRC, UP)
print("上传源 -> %s\n  %d 字节  sha256=%s" % (
    UP, os.path.getsize(UP), hashlib.sha256(open(UP, "rb").read()).hexdigest()))

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1200}, accept_downloads=True)
    page = ctx.new_page()
    page.on("dialog", lambda d: d.accept())

    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    print("\n题名长度 %d | 摘要 %d 字符" % (
        len(page.input_value('[name="PaperTitle"]')),
        len(page.input_value('[name="PaperAbstract"]'))))

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(3)

    t = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    i = t.find("Author List"); j = t.find("REPEAT FOR EACH AUTHOR")
    print("\n=== 作者页显示的作者列表 ===")
    print(t[i:j] if i >= 0 and j > i else "(未定位)")

    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(3)
    v = re.sub(r"\s+", " ", page.inner_text("body"))
    ma = re.search(r"Authors (.*?) Review Topic", v)
    print("核验页作者: %s" % (ma.group(1).strip()[:200] if ma else "(未定位)"))
    mb = re.search(r"Paper Submitted ([^:]+):", v)
    print("上传前文件时间: %s" % (mb.group(1) if mb else "?"))

    page.set_input_files("#fileToUpload", UP)
    page.click('input[name="Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=180000)
    time.sleep(5)

    page.screenshot(path=OUT + "/step17_after.png", full_page=True)
    after = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step17_after.txt", "w", encoding="utf-8").write(after)
    print("\n=== 提交结果 ===")
    print(after[:600])
    b.close()
