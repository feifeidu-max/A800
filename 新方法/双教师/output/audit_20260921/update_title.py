# -*- coding: utf-8 -*-
"""ICASSP 2027：更新投稿系统标题字段 + 上传新 PDF（标题改动同步）。"""
import os, time, re, json, hashlib, shutil

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright
import pymupdf

OUT = "output/audit_20260921/kit"
BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"
SRC = "output/audit_20260921/du_v559.pdf"
UP = "output/audit_20260921/du.pdf"

# 从 PDF 取新标题（系统要求 ALL CAPS 且与论文完全一致）
doc = pymupdf.open(SRC)
t1 = doc[0].get_text()
m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", t1, re.S)
NEW_TITLE = re.sub(r"\s+", " ", m.group(1)).strip()
print("PDF 里的新标题:")
print("   %s" % NEW_TITLE)
print("   长度 %d 字符 / 全大写 %s" % (len(NEW_TITLE), NEW_TITLE.isupper()))
assert NEW_TITLE.isupper(), "标题不是全大写，与系统要求不符"

shutil.copyfile(SRC, UP)
print("\n上传文件: %s  sha256=%s" % (UP, hashlib.sha256(open(UP, "rb").read()).hexdigest()))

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

    def snapshot():
        return page.evaluate("""() => {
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

    before = snapshot()
    print("\n=== 改动前标题 ===\n   %s" % before["PaperTitle"])
    page.fill('[name="PaperTitle"]', NEW_TITLE)
    after = snapshot()
    print("=== 改动后标题 ===\n   %s" % after["PaperTitle"])

    print("\n=== 逐字段比对 ===")
    for k in before:
        if before[k] != after.get(k):
            print("   [变更] %-16s\n          旧=%s\n          新=%s" % (k, str(before[k])[:80], str(after.get(k))[:80]))
        else:
            print("   [不变] %-16s %s" % (k, str(before[k])[:60]))

    assert after["PaperTitle"] == NEW_TITLE, "标题写入不一致"
    for k in before:
        if k != "PaperTitle":
            assert before[k] == after.get(k), "字段 %s 被意外改动" % k
    print("\n>>> 断言通过：除标题外所有字段均未变动（摘要保持 1118 字符）")

    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        page.check(cid)
    page.click('input[value="Continue to Author Entry"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    at = re.sub(r"\s+", " ", page.inner_text("body"))
    mm = re.search(r"Author List (.*?)REPEAT", at)
    print("作者: %s" % (mm.group(1).strip()[:110] if mm else "?"))
    # 确认作者页显示的标题也更新了
    mt = re.search(r"Paper Title (.*?) Paper Abstract", at)
    print("作者页标题: %s" % (mt.group(1).strip()[:100] if mt else "?"))

    page.click('input[value="Continue to Verification and File Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2.5)
    vt = re.sub(r"\s+", " ", page.inner_text("body"))
    mt2 = re.search(r"Paper Title (.*?) Paper Abstract", vt)
    print("核验页标题: %s" % (mt2.group(1).strip()[:100] if mt2 else "?"))

    page.set_input_files("#fileToUpload", UP)
    page.click('input[name="Upload"]')
    page.wait_for_load_state("domcontentloaded", timeout=180000)
    time.sleep(5)

    page.screenshot(path=OUT + "/step14_after.png", full_page=True)
    after_txt = re.sub(r"\n\s*\n+", "\n", page.inner_text("body"))
    open(OUT + "/step14_after.txt", "w", encoding="utf-8").write(after_txt)
    print("\n=== 提交结果 ===")
    print(after_txt[:500])
    b.close()
