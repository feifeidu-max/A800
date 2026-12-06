import re, html
s = open("output/audit_20260921/kit/status2.html", encoding="utf-8", errors="ignore").read()
s2 = re.sub(r"\s+", " ", s)
i = s2.lower().find("remain open")
print("...%s..." % s2[max(0, i - 200):i + 400])
print()
# 找所有数字型倒计时
for m in re.finditer(r"(\d+)\s*:\s*(\d+)", s2):
    print("  倒计时片段: %r" % s2[max(0, m.start() - 90):m.end() + 40])
