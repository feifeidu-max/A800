# -*- coding: utf-8 -*-
"""ICASSP 2027 修订流程 step2：勾选声明 -> Continue to Author Entry -> 保存作者页状态。"""
import os, time, json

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

    # 勾选三个声明框
    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    print("已勾选: IEEEPrivacyAgree / IEEETermsAgree / Attestation")

    # 记录当前值，确认没被改动
    before = page.evaluate("""() => ({
        t: document.querySelector('[name=PaperTitle]').value,
        a: document.querySelector('[name=PaperAbstract]').value,
        k: document.querySelector('[name=PaperKeywords]').value,
        t1: document.getElementById('Topic1').value,
        t2: document.getElementById('Topic2').value
    })""")
    print("提交前值: topic1=%s topic2=%s title_len=%d abs_len=%d kw_len=%d" % (
        before["t1"], before["t2"], len(before["t"]), len(before["a"]), len(before["k"])))

    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)
    print("\nURL:", page.url)
    page.screenshot(path=OUT + "/step2_author.png", full_page=True)
    open(OUT + "/step2_author.html", "w", encoding="utf-8").write(page.content())

    txt = page.inner_text("body")
    import re
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    open(OUT + "/step2_author.txt", "w", encoding="utf-8").write(txt)
    print("\n=== 页面可见文本（前 2500 字符）===")
    print(txt[:2500])

    print("\n=== 表单控件 ===")
    info = page.evaluate("""() => {
        const out = [];
        document.querySelectorAll('input,select,textarea').forEach(e => {
            out.push({tag:e.tagName, type:e.type||'', name:e.name||'', id:e.id||'',
                      value:(e.value||'').slice(0,60), checked:!!e.checked, required:!!e.required});
        });
        return out;
    }""")
    for it in info:
        if it["type"] == "hidden":
            continue
        print("  %-8s %-10s name=%-20s id=%-20s chk=%-5s req=%-5s %r" % (
            it["tag"], it["type"], it["name"], it["id"], it["checked"], it["required"], it["value"]))
    print("\n=== 按钮 ===")
    for x in page.evaluate("""() => Array.from(document.querySelectorAll('input[type=button],input[type=submit],button,a.btn'))
        .map(e=>({v:e.value||e.textContent.trim(), oc:(e.getAttribute('onclick')||'').slice(0,150), h:(e.getAttribute('href')||'').slice(0,80)}))"""):
        print("   %r onclick=%r href=%r" % (x["v"][:45], x["oc"], x["h"]))
    b.close()
