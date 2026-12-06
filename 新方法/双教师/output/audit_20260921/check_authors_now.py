# -*- coding: utf-8 -*-
"""用全新会话检查作者列表，确认是否残留空白作者。"""
import os, time, re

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
    time.sleep(2.5)

    print("=== 全新会话里的作者列表 ===")
    txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    i = txt.find("Author List")
    j = txt.find("REPEAT FOR EACH AUTHOR")
    print(txt[i:j] if i >= 0 and j > i else txt[:800])

    n = page.locator('button[value="Edit"]').count()
    print("\nEdit 按钮数（= 作者条目数）: %d" % n)
    ids = page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
        .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")
    print("作者 id 列表: %s" % ids)

    print("\n=== 逐个读取作者（确认有无空白）===")
    for k in range(n):
        page.locator('button[value="Edit"]').nth(k).click()
        time.sleep(1.5)
        a = page.evaluate("""() => { const o={};
            ['NameFirst','NameLast','Email','Affiliation','AddressCountry','ORCid'].forEach(n=>{
                const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.value.trim():'(无)';});
            const c=document.querySelector('[name="ContactAuthor"]'); o['ContactAuthor']=c?c.checked:null;
            const s=document.querySelector('[name="StudentAuthor"]'); o['StudentAuthor']=s?s.checked:null;
            return o; }""")
        print("  [%d] id=%s  %s %s | %s | %s | %s | ORCID=%s | contact=%s student=%s" % (
            k + 1, ids[k] if k < len(ids) else "?",
            a.get("NameFirst"), a.get("NameLast"), a.get("Email"),
            a.get("Affiliation"), a.get("AddressCountry"), a.get("ORCid"),
            a.get("ContactAuthor"), a.get("StudentAuthor")))
    b.close()
