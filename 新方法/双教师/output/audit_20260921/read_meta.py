# -*- coding: utf-8 -*-
"""读取 ICASSP 2027 投稿系统里记录的元数据（题名/摘要/主题/关键词/作者），不修改任何内容。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
res = {}

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1500, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(1.5)

    res["title"] = page.input_value('[name="PaperTitle"]')
    res["abstract"] = page.input_value('[name="PaperAbstract"]')
    res["keywords"] = page.input_value('[name="PaperKeywords"]')
    res["topic1"] = page.evaluate("() => { const s=document.getElementById('Topic1'); return s.options[s.selectedIndex].text; }")
    res["topic2"] = page.evaluate("() => { const s=document.getElementById('Topic2'); return s.options[s.selectedIndex].text; }")
    res["author_source"] = page.evaluate("() => (document.querySelector('[name=AuthorSource]:checked')||{}).value || ''")

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    open(OUT + "/author_full.html", "w", encoding="utf-8").write(page.content())

    # 逐个作者点 Edit，读取详情
    authors = []
    n = page.locator('input[value="Edit"]').count()
    print("作者数: %d" % n)
    for i in range(n):
        page.locator('input[value="Edit"]').nth(i).click()
        time.sleep(1.5)
        a = page.evaluate("""() => {
            const o = {};
            document.querySelectorAll('#AuthFields input, #AuthFields select, #AuthFields textarea, form input, form select').forEach(e => {
                if (!e.name) return;
                if (['hidden','button','submit'].includes(e.type)) return;
                if (e.type === 'checkbox' || e.type === 'radio') { if (e.checked) o[e.name] = e.value; }
                else o[e.name] = (e.value || '').slice(0, 120);
            });
            return o;
        }""")
        authors.append(a)
        print("\n--- 作者 %d ---" % (i + 1))
        for k, v in a.items():
            if v not in ("", None):
                print("   %-22s %r" % (k, v))
    res["authors"] = authors
    b.close()

json.dump(res, open(OUT + "/system_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n已保存 system_meta.json")
