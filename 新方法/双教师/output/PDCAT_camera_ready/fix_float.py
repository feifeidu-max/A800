from pathlib import Path

p = Path("C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex")
s = p.read_text(encoding="utf-8")
old = "\\begin{table}[t]"
new = "\\begin{table}[htbp]"
print("count:", s.count(old))
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("after:", s.count(new))
