# -*- coding: utf-8 -*-
"""读取 ICASSP 2027 投稿系统当前的全部字段值（只读）。"""
import os, time, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100})
    page = ctx.new_page()
    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)

    snap = page.evaluate("""() => {
        const o = {};
        document.querySelectorAll('form input, form select, form textarea').forEach(e => {
            if (!e.name) return;
            if (e.type === 'checkbox' || e.type === 'radio') { if (e.checked) o[e.name] = e.value; return; }
            if (e.type === 'hidden' || e.type === 'button' || e.type === 'submit') return;
            o[e.name] = e.value;
        });
        const t1 = document.getElementById('Topic1'), t2 = document.getElementById('Topic2');
        o['__Topic1'] = t1 ? t1.options[t1.selectedIndex].text.trim() : '';
        o['__Topic2'] = t2 ? t2.options[t2.selectedIndex].text.trim() : '';
        return o;
    }""")

    print("=" * 78)
    print("投稿系统当前字段值")
    print("=" * 78)
    for k, v in snap.items():
        if k == "PaperAbstract":
            print("\n  PaperAbstract: 长度 %d 字符" % len(v))
            if v.strip():
                print("     内容: %s" % v)
            else:
                print("     >>> 空！")
        else:
            print("\n  %-16s %s" % (k, v))

    json.dump(snap, open("output/audit_20260921/kit/system_now.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已保存 system_now.json")
    b.close()
