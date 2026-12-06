# -*- coding: utf-8 -*-
"""读取 ICASSP 投稿系统里每位作者的完整记录，含地址类字段与必填标记。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
FIELDS = ["NameFirst", "NameLast", "Email", "OtherEmails", "Affiliation",
          "Department", "AddressStreet1", "AddressStreet2", "AddressCity",
          "AddressState", "AddressZip", "AddressCountry", "Phone", "Fax", "ORCid"]

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1500, "height": 1300})
    page = ctx.new_page()
    page.on("dialog", lambda d: d.accept())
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

    ids = page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
        .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")
    print("作者 id: %s" % ids)

    for k in range(len(ids)):
        page.locator('button[value="Edit"]').nth(k).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(2)
        rec = page.evaluate("""(flds) => {
            const o = {};
            flds.forEach(n => {
                const e = document.querySelector('[name="'+n+'"]');
                if (!e) { o[n] = null; return; }
                o[n] = {val: (e.value||'').trim(), required: !!e.required, tag: e.tagName};
            });
            const r = document.querySelector('[name="IEEEContactOptOut"]:checked');
            o['__optout'] = r ? r.value : '(none)';
            ['ContactAuthor','StudentAuthor','ReviewerOffer'].forEach(n=>{
                const e=document.querySelector('[name="'+n+'"]'); o['__'+n]= e? e.checked : null;});
            return o;
        }""", FIELDS)

        print("\n" + "=" * 84)
        print("作者 %d  (id=%s)" % (k + 1, ids[k]))
        print("=" * 84)
        for n in FIELDS:
            v = rec.get(n)
            if v is None:
                print("   %-16s (无此字段)" % n)
                continue
            mark = "必填" if v["required"] else "选填"
            state = "✅ 已填" if v["val"] else ("— 空" if not v["required"] else "❌ 空(必填)")
            print("   %-16s [%s] %-12s %s" % (n, mark, state, v["val"][:60]))
        print("   %-16s %s" % ("IEEEContactOptOut", rec.get("__optout")))
        print("   %-16s contact=%s student=%s reviewer=%s" % (
            "复选框", rec.get("__ContactAuthor"), rec.get("__StudentAuthor"), rec.get("__ReviewerOffer")))
    b.close()
