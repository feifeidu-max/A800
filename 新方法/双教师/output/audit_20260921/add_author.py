# -*- coding: utf-8 -*-
"""ICASSP 2027：清理空白作者 + 新增 Xiaokang Wang 并移到第 3 位（不提交，先看结果）。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

NEW = {
    "NameFirst": "Xiaokang",
    "NameLast": "Wang",
    "Email": "kxwang@zzu.edu.cn",
    "Affiliation": "Zhengzhou University",
    "AddressCountry": "China",
    "ORCid": "0000-0002-0981-6204",
}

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

    def ids():
        return page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
            .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")

    def read_all():
        out = []
        n = page.locator('button[value="Edit"]').count()
        for k in range(n):
            page.locator('button[value="Edit"]').nth(k).click()
            time.sleep(1.4)
            out.append(page.evaluate("""() => { const o={};
                ['NameFirst','NameLast','Email','Affiliation','AddressCountry','ORCid'].forEach(n=>{
                    const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.value.trim():'';});
                ['ContactAuthor','StudentAuthor'].forEach(n=>{
                    const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.checked:null;});
                const r=document.querySelector('[name="IEEEContactOptOut"]:checked');
                o['IEEEContactOptOut']=r?r.value:'(none)';
                return o; }"""))
        return out

    before = read_all()
    print("=== 改动前 %d 个条目 ===" % len(before))
    for i, a in enumerate(before, 1):
        print("  [%d] %-12s %-12s %-38s optout=%s" % (
            i, a["NameFirst"] or "(空)", a["NameLast"] or "(空)", a["Affiliation"] or "(空)", a["IEEEContactOptOut"]))

    blanks = [i for i, a in enumerate(before) if not a["NameFirst"] and not a["NameLast"]]
    print("\n空白条目位置（从 0 计）: %s" % blanks)

    # ---- 1. 删除多余的空白条目（保留第一个用于填新作者）----
    for idx in sorted(blanks[1:], reverse=True):
        page.locator('button[value="Delete"]').nth(idx).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(2)
        print("  已删除第 %d 个空白条目" % (idx + 1))

    after_del = read_all()
    print("\n=== 删除后 %d 个条目 ===" % len(after_del))
    for i, a in enumerate(after_del, 1):
        print("  [%d] %-12s %-12s %-38s" % (i, a["NameFirst"] or "(空)", a["NameLast"] or "(空)", a["Affiliation"] or "(空)"))

    # ---- 2. 填第一个空白为新作者 ----
    target = [i for i, a in enumerate(after_del) if not a["NameFirst"] and not a["NameLast"]]
    if not target:
        print("\n没有空白条目可填，需先 Add an author")
        b.close()
        raise SystemExit(1)
    ti = target[0]
    print("\n填第 %d 个条目为 Xiaokang Wang" % (ti + 1))
    page.locator('button[value="Edit"]').nth(ti).click()
    time.sleep(1.5)

    page.fill('[name="NameFirst"]', NEW["NameFirst"])
    page.fill('[name="NameLast"]', NEW["NameLast"])
    page.fill('[name="Email"]', NEW["Email"])
    page.fill('[name="Affiliation"]', NEW["Affiliation"])
    page.select_option('[name="AddressCountry"]', label=NEW["AddressCountry"])
    page.fill('[name="ORCid"]', NEW["ORCid"])
    # 与现有作者一致：ContactAuthor 勾选，IEEEContactOptOut 选 No
    if not page.is_checked('[name="ContactAuthor"]'):
        page.check('[name="ContactAuthor"]')
    page.check('[id="IEEEContactOptOutN"]')

    filled = page.evaluate("""() => { const o={};
        ['NameFirst','NameLast','Email','Affiliation','AddressCountry','ORCid'].forEach(n=>{
            const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.value.trim():'';});
        ['ContactAuthor','StudentAuthor'].forEach(n=>{
            const e=document.querySelector('[name="'+n+'"]'); o[n]=e?e.checked:null;});
        const r=document.querySelector('[name="IEEEContactOptOut"]:checked'); o['IEEEContactOptOut']=r?r.value:'(none)';
        return o; }""")
    print("  填入值: %s" % json.dumps(filled, ensure_ascii=False))

    page.click('input[value="Save Author Information"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)

    after_save = read_all()
    print("\n=== 保存后 %d 个条目 ===" % len(after_save))
    for i, a in enumerate(after_save, 1):
        print("  [%d] %-12s %-12s | %-38s | %s | ORCID=%s | contact=%s" % (
            i, a["NameFirst"], a["NameLast"], a["Affiliation"], a["AddressCountry"], a["ORCid"], a["ContactAuthor"]))

    ids_now = ids()
    newpos = [i for i, a in enumerate(after_save) if a["NameLast"] == "Wang"]
    print("\n新作者当前位置: 第 %d 位 (目标第 3 位)" % (newpos[0] + 1 if newpos else -1))

    # ---- 3. 上移到第 3 位 ----
    if newpos and newpos[0] > 2:
        page.locator('button[value="Up"]').nth(newpos[0] - 1).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(2.5)
        final = read_all()
        print("\n=== 上移后 ===")
        for i, a in enumerate(final, 1):
            print("  [%d] %-12s %-12s | %s" % (i, a["NameFirst"], a["NameLast"], a["Affiliation"]))

    page.screenshot(path="output/audit_20260921/kit/author_final.png", full_page=True)
    open("output/audit_20260921/kit/author_final.html", "w", encoding="utf-8").write(page.content())
    b.close()
