# -*- coding: utf-8 -*-
"""只读：登录 author response 页，查看是否已有评审意见（不提交任何内容）。"""
import os, time, re, html

for k in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
    for kk in (k, k.upper()):
        os.environ.pop(kk, None)
os.environ["no_proxy"] = "*"

from playwright.sync_api import sync_playwright

URL = "https://cmsworkshops.com/ICASSP2027/papers/author_response.php"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-proxy-server"])
    ctx = b.new_context(viewport={"width": 1400, "height": 1100})
    page = ctx.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=90000)
    time.sleep(1.5)
    page.fill('#papernum', "5076")
    page.fill('#password', "EFAF0A5B")
    page.click('input[type="submit"]')
    page.wait_for_load_state("domcontentloaded", timeout=90000)
    time.sleep(3)

    print("URL:", page.url)
    txt = page.inner_text("body")
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    print("=" * 80)
    open("output/audit_20260921/kit/reviews.txt","w",encoding="utf-8").write(txt); print("已保存 reviews.txt, 长度", len(txt))
    print("=" * 80)

    # 表单控件（了解可填写什么，但不填不提交）
    print("\n=== 页面表单控件 ===")
    for it in page.evaluate("""() => {
        const out=[];
        document.querySelectorAll('form input,form select,form textarea').forEach(e=>{
            if(!e.name) return;
            out.push({tag:e.tagName,type:e.type||'',name:e.name,id:e.id,
                      val:(e.value||'').slice(0,60), ro:e.readOnly, dis:e.disabled});
        }); return out; }"""):
        print("  %-8s %-10s name=%-18s id=%-16s ro=%-5s dis=%-5s %r" % (
            it["tag"], it["type"], it["name"], it["id"], it["ro"], it["dis"], it["val"]))

    # 统计评审块
    n_rev = len(re.findall(r"(?i)review\s*(?:#|id)?\s*[:\-]?\s*[A-Z0-9]{4}", txt))
    print("\n评审标识匹配数: %d" % n_rev)
    page.screenshot(path="output/audit_20260921/kit/author_response.png", full_page=True)
    b.close()
