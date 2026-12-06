# -*- coding: utf-8 -*-
"""删除残留空白作者（处理 confirm 弹窗）。"""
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

    dialogs = []
    def on_dialog(d):
        dialogs.append("%s: %s" % (d.type, d.message))
        d.accept()          # 关键：接受 confirm
    page.on("dialog", on_dialog)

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

    def ids():
        return page.evaluate("""() => Array.from(document.querySelectorAll('button[value="Edit"]'))
            .map(e => (e.getAttribute('onclick')||'').match(/'([0-9]+)'/)[1])""")

    print("删除前 id: %s" % ids())

    # 逐个检查并删除所有空白条目
    for _ in range(4):
        cur = ids()
        blanks = []
        for k in range(len(cur)):
            page.locator('button[value="Edit"]').nth(k).click()
            page.wait_for_load_state("domcontentloaded", timeout=90000)
            time.sleep(1.8)
            a = page.evaluate("""() => { const o={};
                ['NameFirst','NameLast'].forEach(n=>{const e=document.querySelector('[name="'+n+'"]');o[n]=e?e.value.trim():'';});
                return o; }""")
            if not a["NameFirst"] and not a["NameLast"]:
                blanks.append(cur[k])
        if not blanks:
            print("没有空白条目了")
            break
        print("发现空白条目: %s" % blanks)
        tgt = blanks[0]
        idx = ids().index(tgt)
        print("  删除 id=%s (第 %d 个)" % (tgt, idx + 1))
        page.locator('button[value="Delete"]').nth(idx).click()
        page.wait_for_load_state("domcontentloaded", timeout=90000)
        time.sleep(3)

    print("\n弹窗记录: %s" % dialogs)

    txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    i = txt.find("Author List"); j = txt.find("REPEAT FOR EACH AUTHOR")
    print("\n=== 最终作者列表 ===")
    print(txt[i:j] if i >= 0 and j > i else "(未定位)")
    print("最终 id: %s  (共 %d 个)" % (ids(), len(ids())))
    page.screenshot(path="output/audit_20260921/kit/author_clean.png", full_page=True)
    b.close()
