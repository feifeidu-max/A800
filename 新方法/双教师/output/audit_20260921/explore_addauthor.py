# -*- coding: utf-8 -*-
"""探查 ICASSP 投稿系统的『Add an author』表单结构（不提交）。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1500, "height": 1200})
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

    print("=== 当前作者列表 ===")
    for x in page.evaluate("""() => Array.from(document.querySelectorAll('#AuthorList li, #AuthorList tr, #AuthorList div'))
        .map(e=>e.textContent.trim()).filter(t=>t && t.length<200)"""):
        print("   %s" % x[:120])

    print("\n=== 按钮（含 onclick）===")
    for x in page.evaluate("""() => Array.from(document.querySelectorAll('input[type=button],input[type=submit],button'))
        .map(e=>({v:(e.value||e.textContent||'').trim(), oc:(e.getAttribute('onclick')||'').slice(0,140)}))"""):
        print("   %-42r %s" % (x["v"][:42], x["oc"]))

    # 点 Add an author，看表单字段
    page.click('input[value="Add an author"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)
    page.screenshot(path="output/audit_20260921/kit/add_author.png", full_page=True)
    open("output/audit_20260921/kit/add_author.html", "w", encoding="utf-8").write(page.content())

    print("\n=== Add-author 表单字段 ===")
    for it in page.evaluate("""() => {
        const out=[];
        document.querySelectorAll('form input,form select,form textarea').forEach(e=>{
            if(!e.name) return;
            if(e.type==='hidden') return;
            out.push({tag:e.tagName,type:e.type,name:e.name,id:e.id,req:!!e.required,
                      val:(e.value||'').slice(0,40),
                      label:(document.querySelector('label[for="'+e.id+'"]')||{}).textContent||''});
        }); return out; }"""):
        print("   %-8s %-10s name=%-20s id=%-20s req=%-5s label=%r" % (
            it["tag"], it["type"], it["name"], it["id"], it["req"], (it["label"] or "").strip()[:40]))

    print("\n=== 表单内按钮 ===")
    for x in page.evaluate("""() => Array.from(document.querySelectorAll('input[type=button],input[type=submit],button'))
        .map(e=>({v:(e.value||e.textContent||'').trim(), oc:(e.getAttribute('onclick')||'').slice(0,150)}))"""):
        print("   %-38r %s" % (x["v"][:38], x["oc"]))

    print("\n=== 当前作者数（确认没有意外新增）===")
    print("   Edit 按钮数: %d" % page.locator('button[value="Edit"]').count())
    b.close()
