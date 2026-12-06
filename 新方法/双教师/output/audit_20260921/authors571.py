import re
s = open("output/audit_20260921/ol571/main.tex", encoding="utf-8", errors="ignore").read()

print("=== \\title ===")
m = re.search(r"\\title\{(.*?)\}", s, re.S)
print("  %s" % (re.sub(r"\s+", " ", m.group(1)).strip() if m else "(未找到)"))

print("\n=== \\name 行（逐字）===")
m = re.search(r"\\name\{(.*?)\}\s*\n", s, re.S)
if not m:
    m = re.search(r"\\name\{.*", s)
print(m.group(0) if m else "(未找到)")

print("\n=== \\address ===")
m = re.search(r"\\address\{.*", s)
print(m.group(0) if m else "(未找到)")

print("\n=== 作者姓名逐个抽取 ===")
if m:
    pass
mn = re.search(r"\\name\{(.*)", s)
line = mn.group(1) if mn else ""
# 去掉 \thanks{...} 块
line_clean = re.sub(r"\\thanks\{.*?\}\}", "", line, flags=re.S)
line_clean = re.sub(r"\\thanks\{.*", "", line_clean, flags=re.S)
names = re.findall(r"([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)+)", line_clean)
print("  按出现顺序: %s" % names)

print("\n=== 是否含新作者 ===")
for k in ["Xiaokang", "Wang", "kxwang", "zzu.edu.cn", "0000-0002-0981-6204"]:
    print("  %-22s %d 次" % (k, len(re.findall(re.escape(k), s))))

print("\n=== \\thanks 块 ===")
for t in re.findall(r"\\thanks\{(.*?)\}\}", s, re.S):
    print("  - %s" % re.sub(r"\s+", " ", t)[:300])
