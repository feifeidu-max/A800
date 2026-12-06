# -*- coding: utf-8 -*-
"""ICASSP 2027：把投稿系统里的摘要更新为最新版，并重新上传同一份 PDF 保持一致。"""
import os, time, re, json, hashlib

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
PDF = "output/audit_20260921/du_v555.pdf"
NEW_ABS = json.load(open(OUT + "/new_abstract.json", encoding="utf-8"))["new_abstract"]

print("将写入的新摘要: %d 字符 / %d 词" % (len(NEW_ABS), len(NEW_ABS.split())))
print("PDF sha256: %s" % hashlib.sha256(open(PDF, "rb").read()).hexdigest())

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100}, accept_downloads=True)
    page = ctx.new_page()

    page.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    page.fill('input[name="PaperNum"]', "5076")
    page.fill('input[name="AccessCode"]', "EFAF0A5B")
    page.click('input[name="FindPaperNum"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(1.5)

    # 记录改动前的全部字段
    before = page.evaluate("""() => {
        const o = {};
        document.querySelectorAll('form input, form select, form textarea').forEach(e => {
            if (!e.name) return;
            if (e.type === 'checkbox' || e.type === 'radio') { o[e.name] = e.checked ? e.value : '(unchecked)'; return; }
            if (e.type === 'hidden' || e.type === 'button' || e.type === 'submit') return;
            o[e.name] = e.value;
        });
        const t1 = document.getElementById('Topic1'), t2 = document.getElementById('Topic2');
        o['__Topic1'] = t1 ? t1.options[t1.selectedIndex].text.trim() : '';
        o['__Topic2'] = t2 ? t2.options[t2.selectedIndex].text.trim() : '';
        return o;
    }""")
    print("\n=== 改动前 ===")
    for k, v in before.items():
        print("   %-22s %s" % (k, (v[:75] + '...') if len(str(v)) > 75 else v))

    # 只替换摘要
    page.fill('[name="PaperAbstract"]', NEW_ABS)
    print("\n已写入新摘要")

    after = page.evaluate("""() => {
        const o = {};
        document.querySelectorAll('form input, form select, form textarea').forEach(e => {
            if (!e.name) return;
            if (e.type === 'checkbox' || e.type === 'radio') { o[e.name] = e.checked ? e.value : '(unchecked)'; return; }
            if (e.type === 'hidden' || e.type === 'button' || e.type === 'submit') return;
            o[e.name] = e.value;
        });
        const t1 = document.getElementById('Topic1'), t2 = document.getElementById('Topic2');
        o['__Topic1'] = t1 ? t1.options[t1.selectedIndex].text.trim() : '';
        o['__Topic2'] = t2 ? t2.options[t2.selectedIndex].text.trim() : '';
        return o;
    }""")
    print("\n=== 逐字段比对（确认只有摘要变了）===")
    for k in before:
        if before[k] != after.get(k):
            print("   [变更] %-22s 旧=%r" % (k, str(before[k])[:60]))
            print("          %-22s 新=%r" % ("", str(after.get(k))[:60]))
        else:
            print("   [不变] %-22s %s" % (k, str(before[k])[:60]))

    assert after['PaperAbstract'] == NEW_ABS, "摘要写入不一致"
    for k in before:
        if k != 'PaperAbstract':
            assert before[k] == after.get(k), "字段 %s 被意外改动" % k
    print("\n>>> 断言通过：除摘要外所有字段均未变动")

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    at = re.sub(r"\s+", " ", page.inner_text("body"))
    m = re.search(r"Author List (.*?)REPEAT", at)
    print("作者: %s" % (m.group(1).strip()[:120] if m else "?"))

    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)

    page.set_input_files("#fileToUpload", PDF)
    page.click('input[name="Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=180000)
    time.sleep(5)

    page.screenshot(path=OUT + "/step10_after.png", full_page=True)
    after_txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step10_after.txt", "w", encoding="utf-8").write(after_txt)
    print("\n=== 提交结果 ===")
    print(after_txt[:600])
    b.close()
