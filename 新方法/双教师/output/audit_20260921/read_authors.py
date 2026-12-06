# -*- coding: utf-8 -*-
"""读取投稿系统里的三位作者完整记录（不修改任何内容）。"""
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
    ctx = b.new_context(viewport={"width": 1500, "height": 1100})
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

    btns = page.locator('button[value="Edit"]')
    n = btns.count()
    print("作者数: %d" % n)
    authors = []
    for i in range(n):
        page.locator('button[value="Edit"]').nth(i).click()
        time.sleep(1.8)
        a = page.evaluate("""() => {
            const o = {};
            document.querySelectorAll('form input, form select, form textarea').forEach(e => {
                if (!e.name) return;
                if (['hidden','button','submit','file'].includes(e.type)) return;
                if (e.type === 'checkbox' || e.type === 'radio') { if (e.checked) o[e.name] = e.value; return; }
                const v = (e.value || '').trim();
                if (v) o[e.name] = v.slice(0, 140);
            });
            return o;
        }""")
        authors.append(a)
        print("\n--- 作者 %d ---" % (i + 1))
        for k, v in a.items():
            print("   %-24s %r" % (k, v))
    json.dump(authors, open(OUT + "/system_authors.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已保存 system_authors.json")
    b.close()
