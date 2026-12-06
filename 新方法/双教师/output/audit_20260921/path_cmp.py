# -*- coding: utf-8 -*-
"""对比 Submission.asp 的两条访问路径：直接打开 vs 经 FindPaper 带凭据进入。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

BASE = "https://cmsworkshops.com/ICASSP2027/Papers/"

SNAP_JS = """() => {
    const o = {};
    document.querySelectorAll('form input, form select, form textarea').forEach(e => {
        if (!e.name) return;
        if (e.type === 'checkbox' || e.type === 'radio') { if (e.checked) o[e.name] = e.value; return; }
        if (e.type === 'hidden' || e.type === 'button' || e.type === 'submit') return;
        o[e.name] = e.value;
    });
    const t1 = document.getElementById('Topic1'), t2 = document.getElementById('Topic2');
    o['__Topic1'] = t1 ? t1.options[t1.selectedIndex].text.trim() : '(无 Topic1)';
    o['__Topic2'] = t2 ? t2.options[t2.selectedIndex].text.trim() : '(无 Topic2)';
    return o;
}"""

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])

    # ---------- 路径 A：直接打开 Submission.asp ----------
    ctxA = b.new_context(viewport={"width": 1400, "height": 1100})
    pgA = ctxA.new_page()
    pgA.goto(BASE + "Submission.asp", wait_until="domcontentloaded", timeout=90000)
    time.sleep(2)
    snapA = pgA.evaluate(SNAP_JS)
    print("=" * 78)
    print("路径 A：直接打开 Submission.asp（不输论文号口令）")
    print("=" * 78)
    for k, v in snapA.items():
        print("   %-18s %s" % (k, ("(空)" if v == "" else str(v)[:70])))

    # ---------- 路径 B：经 FindPaper.asp 带凭据进入 ----------
    ctxB = b.new_context(viewport={"width": 1400, "height": 1100})
    pgB = ctxB.new_page()
    pgB.goto(BASE + "FindPaper.asp", wait_until="domcontentloaded", timeout=90000)
    pgB.fill('input[name="PaperNum"]', "5076")
    pgB.fill('input[name="AccessCode"]', "EFAF0A5B")
    pgB.click('input[name="FindPaperNum"]')
    pgB.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    snapB = pgB.evaluate(SNAP_JS)
    print("\n" + "=" * 78)
    print("路径 B：经 FindPaper.asp 输入论文号 5076 + 口令后进入（URL 也是 Submission.asp）")
    print("=" * 78)
    print("   实际 URL: %s" % pgB.url)
    for k, v in snapB.items():
        print("   %-18s %s" % (k, ("(空)" if v == "" else str(v)[:70])))

    # ---------- 路径 C：从作者页继续，看核验页 ----------
    for cid in ("#IEEEPrivacyAgree", "#inputIEEETermsAgree", "#attestation"):
        pgB.check(cid)
    pgB.click('input[value="Continue to Author Entry"]')
    pgB.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(2)
    t = re.sub(r"\s+", " ", pgB.inner_text("body"))
    print("\n" + "=" * 78)
    print("路径 C：作者页 / 核验页显示的论文信息")
    print("=" * 78)
    for label, pat in [("标题", r"Paper Title (.*?) Paper Abstract"),
                       ("摘要", r"Paper Abstract (.*?) Author List")]:
        m = re.search(pat, t)
        s = m.group(1).strip() if m else "(未找到)"
        print("   %s: 长度 %d" % (label, len(s)))
        print("       %s" % (s[:150] + ("..." if len(s) > 150 else "")))

    json.dump({"direct": snapA, "viacreds": snapB},
              open("output/audit_20260921/kit/path_cmp.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    b.close()
