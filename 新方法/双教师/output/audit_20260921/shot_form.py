# -*- coding: utf-8 -*-
"""截取投稿系统修订表单，看摘要字段的实际渲染。"""
import os, time, re

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1200})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)

    # 表单整体截图
    page.screenshot(path="output/audit_20260921/kit/form_full.png", full_page=True)
    # 摘要字段单独截图
    el = page.query_selector('[name="PaperAbstract"]')
    if el:
        el.scroll_into_view_if_needed()
        time.sleep(0.5)
        el.screenshot(path="output/audit_20260921/kit/form_abstract.png")
        box = el.bounding_box()
        val = page.input_value('[name="PaperAbstract"]')
        print("摘要 textarea: bbox=%s" % box)
        print("  value 长度 = %d" % len(val))
        print("  value 前 80 字符 = %r" % val[:80])
    else:
        print("未找到 PaperAbstract 元素")

    # 作者页和核验页里显示的摘要
    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    t = re.sub(r"\s+", " ", page.inner_text("body"))
    m = re.search(r"Paper Abstract (.*?) Author List", t)
    print("\n作者页显示的摘要: %s" % (m.group(1).strip()[:160] + "..." if m else "(未找到)"))

    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)
    page.screenshot(path="output/audit_20260921/kit/verify_page.png", full_page=True)
    t2 = re.sub(r"\s+", " ", page.inner_text("body"))
    m2 = re.search(r"Paper Abstract (.*?) Authors", t2)
    print("核验页显示的摘要: %s" % (m2.group(1).strip()[:160] + "..." if m2 else "(未找到)"))
    m3 = re.search(r"Paper Submitted ([^:]+):", t2)
    print("当前已提交文件时间: %s" % (m3.group(1) if m3 else "?"))
    b.close()
