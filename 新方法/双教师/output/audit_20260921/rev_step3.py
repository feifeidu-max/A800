# -*- coding: utf-8 -*-
"""ICASSP 2027 修订流程 step3：走到 Verification & File Upload 页，保存状态（不上传）。"""
import os, time, re

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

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

    print("URL:", page.url)
    page.screenshot(path=OUT + "/step3_upload.png", full_page=True)
    open(OUT + "/step3_upload.html", "w", encoding="utf-8").write(page.content())

    txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step3_upload.txt", "w", encoding="utf-8").write(txt)
    print("\n=== 页面文本 ===")
    print(txt[:3000])

    print("\n=== 表单控件（含 file）===")
    for it in page.evaluate("""() => {
        const out=[];
        document.querySelectorAll('input,select,textarea,form').forEach(e=>{
            out.push({tag:e.tagName,type:e.type||'',name:e.name||'',id:e.id||'',
                      action:e.getAttribute&&e.getAttribute('action')||'',
                      enctype:e.getAttribute&&e.getAttribute('enctype')||'',
                      value:(e.value||'').slice(0,70),required:!!e.required});
        }); return out; }"""):
        if it["type"] == "hidden" and it["name"] not in ("Action", "SubAction", "PaperNum"):
            continue
        print("  %-8s %-10s name=%-20s id=%-18s action=%-18s enc=%-24s req=%-5s %r" % (
            it["tag"], it["type"], it["name"], it["id"], it["action"], it["enctype"], it["required"], it["value"]))

    print("\n=== 按钮 ===")
    for x in page.evaluate("""() => Array.from(document.querySelectorAll('input[type=button],input[type=submit],button'))
        .map(e=>({v:e.value||e.textContent.trim(), oc:(e.getAttribute('onclick')||'').slice(0,160)}))"""):
        print("   %r\n      onclick=%r" % (x["v"][:60], x["oc"]))
    b.close()
