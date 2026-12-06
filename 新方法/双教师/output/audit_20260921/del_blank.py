# -*- coding: utf-8 -*-
"""删除残留的空白作者条目（id 64455），只保留 4 位真实作者。"""
import os, time, re

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
TARGET = "64455"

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

    ids = page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
        .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")
    print("删除前 id: %s" % ids)
    if TARGET not in ids:
        print("目标 %s 不在列表中，无需删除" % TARGET)
    else:
        idx = ids.index(TARGET)
        print("点击第 %d 个条目的 Delete" % (idx + 1))
        page.locator('button[value="Delete"]').nth(idx).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(3)

    # 复核
    txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    i = txt.find("Author List"); j = txt.find("REPEAT FOR EACH AUTHOR")
    print("\n=== 删除后作者列表 ===")
    print(txt[i:j] if i >= 0 and j > i else "(未定位)")

    ids2 = page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
        .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")
    print("删除后 id: %s  (共 %d 个)" % (ids2, len(ids2)))

    print("\n=== 逐个复核 ===")
    for k in range(len(ids2)):
        page.locator('button[value="Edit"]').nth(k).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(2)
        a = page.evaluate("""() => { const o={};
            ['NameFirst','NameLast','Email','Affiliation','AddressCountry','ORCid'].forEach(n=>{
                const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.value.trim():'';});
            return o; }""")
        print("  [%d] %-10s %-10s | %-38s | %-7s | %s | %s" % (
            k + 1, a["NameFirst"], a["NameLast"], a["Affiliation"],
            a["AddressCountry"], a["ORCid"], a["Email"]))
    b.close()
