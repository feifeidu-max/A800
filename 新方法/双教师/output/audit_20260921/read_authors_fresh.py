# -*- coding: utf-8 -*-
"""稳健读取 ICASSP 投稿系统当前作者列表（全新会话，逐个点 Edit 后等页面稳定）。"""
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
    time.sleep(2)
    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(3)

    print("=== 作者列表区域文字 ===")
    txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    i = txt.find("Author List")
    j = txt.find("REPEAT FOR EACH AUTHOR")
    print(txt[i:j] if i >= 0 and j > i else "(未定位)")

    ids = page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
        .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")
    print("\n作者 id: %s  (共 %d 个)" % (ids, len(ids)))

    print("\n=== 逐个读取 ===")
    for k in range(len(ids)):
        # 每次重新定位，避免 DOM 变化导致点错
        page.locator('button[value="Edit"]').nth(k).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(2)
        a = page.evaluate("""() => { const o={};
            ['NameFirst','NameLast','Email','Affiliation','AddressCountry','ORCid'].forEach(n=>{
                const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.value.trim():'(字段缺失)';});
            ['ContactAuthor','StudentAuthor'].forEach(n=>{
                const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.checked:null;});
            const r=document.querySelector('[name="IEEEContactOptOut"]:checked'); o['IEEEContactOptOut']=r?r.value:'(none)';
            return o; }""")
        flag = "  <<< 空白条目" if not a["NameFirst"] and not a["NameLast"] else ""
        print("  [%d] id=%s  %-12s %-12s | %-38s | %-8s | ORCID=%-20s | contact=%-5s%s" % (
            k + 1, ids[k], a["NameFirst"], a["NameLast"], a["Affiliation"],
            a["AddressCountry"], a["ORCid"], a["ContactAuthor"], flag))

    page.screenshot(path="output/audit_20260921/kit/author_state.png", full_page=True)
    b.close()
