# -*- coding: utf-8 -*-
"""拉取 ICASSP 2027 投稿系统的完整主题列表，并标出与本文相关的候选。"""
import os, time, re, json

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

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
    time.sleep(2)

    opts = page.evaluate("""() => {
        const s = document.getElementById('Topic1');
        return Array.from(s.options).map(o => ({v: o.value, t: o.text.trim()}));
    }""")
    json.dump(opts, open("output/audit_20260921/kit/topics_all.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("主题总数: %d" % len(opts))
    b.close()

# 打印全部
print("\n" + "=" * 90)
print("全部主题")
print("=" * 90)
for o in opts:
    if o["v"]:
        print("  %-10s %s" % (o["v"], o["t"]))

# 关键词筛候选
print("\n" + "=" * 90)
print("与本文相关的候选（含 3D / point / segmentation / machine learning / video analysis 等）")
print("=" * 90)
KW = ["3d", "point cloud", "segmentation", "machine learning", "deep learning",
      "content analysis", "video analysis", "recognition", "multidim"]
for o in opts:
    t = o["t"].lower()
    if any(k in t for k in KW):
        print("  %-10s %s" % (o["v"], o["t"]))
