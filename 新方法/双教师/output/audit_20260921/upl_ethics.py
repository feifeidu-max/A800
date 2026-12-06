import pymupdf, re
doc = pymupdf.open("样板文字icassp.pdf")
full = "\n".join(p.get_text() for p in doc)
flat = re.sub(r"\s+", " ", full)
print("=== 关键词全扫 (UPL 全文, %d chars) ===" % len(flat))
kws = ["ethic","Ethic","ETHIC","approval","Approval","IRB","institutional review","consent",
       "Helsinki","declaration","Declaration","compliance","Compliance","conflict","Conflict",
       "disclose","Disclos","interest of","funding","Funding","grant","Grant","supported by",
       "Acknowledg","acknowledg","Dataset","dataset","license","open access","publicly available"]
for k in kws:
    n = len(re.findall(re.escape(k), flat))
    if n: print("   %-20s : %d" % (k, n))
print("\n=== 数据集相关句子 ===")
for m in re.finditer(r"[^.]*\b(S3DIS|ScanNet)\b[^.]*\.", flat):
    s = m.group(0).strip()
    if len(s) < 260: print("   -", s)
print("\n=== 页5 致谢段（逐字）===")
p5 = doc[4].get_text()
i = p5.find("ACKNOWLEDG")
print(p5[max(0,i-40):i+420] if i>=0 else "NOT FOUND")
print("\n=== 页1 脚注（逐字）===")
p1 = doc[0].get_text()
print(p1[-260:])
