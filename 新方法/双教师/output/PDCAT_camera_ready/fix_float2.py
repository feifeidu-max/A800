from pathlib import Path

p = Path("C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex")
s = p.read_text(encoding="utf-8")

s2 = s.replace("\\begin{table}[htbp]", "\\begin{table}[t]")
print("tables reverted:", s.count("\\begin{table}[htbp]"))

old_cap = " Boldface denotes the best result among the compared methods. Block~(c) reports the paired per-fold differences on the five shared support splits together with their standard deviation.}"
new_cap = " Boldface denotes the best result among the compared methods.}"
print("caption hits:", s2.count(old_cap))
s2 = s2.replace(old_cap, new_cap)

p.write_text(s2, encoding="utf-8")
print("done")
