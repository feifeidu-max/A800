import re, json

src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S)
abs_tex = m.group(1).strip() if m else ""
# 去掉 LaTeX 命令/换行，得到纯文本
abs_plain = re.sub(r"\s+", " ", abs_tex).strip()

print("=== 源码摘要（纯文本，%d 字符 / %d 词）===" % (len(abs_plain), len(abs_plain.split())))
print(abs_plain)
print()

# 与系统里现有的对比
sys_old = json.load(open("output/audit_20260921/kit/system_meta_now.json", encoding="utf-8"))["abstract"]
print("=== 系统里现有摘要（%d 字符）===" % len(sys_old))
print(sys_old)
print()

import difflib
print("=== 差异 ===")
sm = difflib.SequenceMatcher(None, sys_old, abs_plain)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag != "equal":
        print("  %-8s 旧=%r  新=%r" % (tag, sys_old[i1:i2], abs_plain[j1:j2]))

json.dump({"new_abstract": abs_plain},
          open("output/audit_20260921/kit/new_abstract.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n已保存 new_abstract.json")
