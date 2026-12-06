import re, os, hashlib, pymupdf, subprocess

print("=" * 80)
print("【1】本地源码  ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex")
print("=" * 80)
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
m = re.search(r"\\title\{(.*?)\}", src, re.S)
print("  \\title = %s" % (re.sub(r"\s+", " ", m.group(1)).strip() if m else "(未找到)"))
m2 = re.search(r"\\textbf\{Anchors\}.*?\\\\", src, re.S)
print("  Table 2 表头 = %s" % (re.sub(r"\s+", " ", m2.group(0)).strip() if m2 else "(未找到)"))
print("  花括号写法 \\{Sec. 残留: %d 处" % len(re.findall(r"\\\{Sec\.", src)))

print()
print("=" * 80)
print("【2】Overleaf 远端源码（重新拉取 v559）")
print("=" * 80)
os.makedirs("output/audit_20260921/kit/olcheck", exist_ok=True)
subprocess.run(["python", "overleaf_work/pull_ol.py", "6a9bd93f0f457c902636e35c",
                "output/audit_20260921/kit/olcheck", "main.tex"],
               capture_output=True)
rpath = "output/audit_20260921/kit/olcheck/main.tex"
if os.path.exists(rpath):
    rs = open(rpath, encoding="utf-8", errors="ignore").read()
    m = re.search(r"\\title\{(.*?)\}", rs, re.S)
    print("  \\title = %s" % (re.sub(r"\s+", " ", m.group(1)).strip() if m else "(未找到)"))
    m2 = re.search(r"\\textbf\{Anchors\}.*?\\\\", rs, re.S)
    print("  Table 2 表头 = %s" % (re.sub(r"\s+", " ", m2.group(0)).strip() if m2 else "(未找到)"))
    print("  花括号写法 \\{Sec. 残留: %d 处" % len(re.findall(r"\\\{Sec\.", rs)))
    print("  与本地一致: %s" % (rs.replace("\r", "") == src.replace("\r", "")))
else:
    print("  拉取失败")

print()
print("=" * 80)
print("【3】ICASSP 投稿系统里那份 PDF（实际生效文件）")
print("=" * 80)
p = "output/audit_20260921/submitted_triple.pdf"
d = pymupdf.open(p)
print("  文件: %s" % p)
print("  %d 页 / %d 字节   sha256=%s" % (
    d.page_count, os.path.getsize(p), hashlib.sha256(open(p, 'rb').read()).hexdigest()))

t1 = d[0].get_text()
m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", t1, re.S)
print("\n  【标题】第 1 页实际渲染：")
print("     %s" % (re.sub(r"\s+", " ", m.group(1)).strip() if m else "(未找到)"))

print("\n  【Table 2 表头】第 4 页实际渲染：")
t4 = d[3].get_text()
for line in t4.split("\n"):
    if ("CSR" in line or "RAR" in line) and "Sec" in line:
        print("     %r" % line.strip())

full = "\n".join(pg.get_text() for pg in d)
print("\n  【花括号检查】")
print("     '{Sec.' 出现: %d 处" % len(re.findall(r"\{Sec\.", full)))
print("     '(Sec.' 出现: %d 处" % len(re.findall(r"\(Sec\.", full)))
print("\n  【旧标题残留】")
print("     'CONSENSUS ANCHORS AND SUPERVISION': %d 处" % len(re.findall("CONSENSUS ANCHORS AND SUPERVISION", full)))
print("     'CONSENSUS DISTILLATION': %d 处" % len(re.findall("CONSENSUS DISTILLATION", full)))
