# -*- coding: utf-8 -*-
"""ICASSP 2027 投稿系统：进入修订流程，走到第一个表单并保存页面状态（不提交任何内容）。"""
import os, sys, time

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
PAPER = "5076"
CODE = "EFAF0A5B"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1000}, accept_downloads=True)
    page = ctx.new_page()

    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', PAPER)
    page.fill('input[name="AccessCode"]', CODE)
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    print("URL:", page.url)
    print("TITLE:", page.title())

    page.screenshot(path=OUT + "/step1_form.png", full_page=True)
    html = page.content()
    open(OUT + "/step1_form.html", "w", encoding="utf-8").write(html)

    # 列出所有表单控件
    print("\n=== 表单控件 ===")
    info = page.evaluate("""() => {
        const out = [];
        document.querySelectorAll('input,select,textarea').forEach(e => {
            out.push({tag: e.tagName, type: e.type||'', name: e.name||'', id: e.id||'',
                      value: (e.value||'').slice(0,70), checked: !!e.checked, required: !!e.required});
        });
        return out;
    }""")
    for it in info:
        if it["type"] in ("hidden",) and it["name"] not in ("Action", "PaperNum", "StartTimeStamp"):
            continue
        print("  %-8s %-12s name=%-22s id=%-22s checked=%-5s req=%-5s val=%r" % (
            it["tag"], it["type"], it["name"], it["id"], it["checked"], it["required"], it["value"]))

    print("\n=== 提交按钮 ===")
    btns = page.evaluate("""() => Array.from(document.querySelectorAll('input[type=button],input[type=submit],button'))
        .map(e => ({v: e.value||e.textContent.trim(), oc: (e.getAttribute('onclick')||'').slice(0,120)}))""")
    for x in btns:
        print("   %r  onclick=%r" % (x["v"][:50], x["oc"]))

    b.close()
print("\n已保存 step1_form.png / step1_form.html")
