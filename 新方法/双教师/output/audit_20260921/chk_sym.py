import re
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()

print("=== 含 'Cn' 或 mathcal C 的所有位置 ===")
for m in re.finditer(r".{90}(\\mathcal\{C\}|C_\{?n\}?|C_n).{90}", src):
    print("  ...%s..." % re.sub(r"\s+", " ", m.group(0)))
    print()

print("=== Eq.9 那一段原文 ===")
i = src.find("byte-identical to the baseline")
print(re.sub(r"\s+", " ", src[max(0, i - 900):i + 60]))
print()

print("=== 检查新引入符号的定义 ===")
for sym, pat in [("C_n", r"C_\{?n\}?|\\mathcal\{C\}_n"),
                 ("\\mathcal{C}", r"\\mathcal\{C\}")]:
    n = len(re.findall(pat, src))
    print("  %-14s 出现 %d 次" % (sym, n))

print()
print("=== 'novel IDs' / 'novel classes' 的定义处 ===")
for m in re.finditer(r"[^.]{0,120}(novel (?:IDs?|classes)[^.]{0,80})\.", src):
    s = re.sub(r"\s+", " ", m.group(0)).strip()
    if len(s) < 240:
        print("  - %s" % s)
