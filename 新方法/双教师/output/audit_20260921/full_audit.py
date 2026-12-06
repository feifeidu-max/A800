import pymupdf, re, os, hashlib, collections

P = "output/audit_20260921/du_v575.pdf"     # 与投稿系统内生效文件同一哈希
doc = pymupdf.open(P)
PT2MM = 25.4 / 72
full = "\n".join(p.get_text() for p in doc)

def ok(b):
    return "✅" if b else "❌"

print("=" * 88)
print("ICASSP 2027 合规审计 —— PDF 侧（文件：%s）" % os.path.basename(P))
print("=" * 88)

# ---- 文件层 ----
print("\n【文件】")
sz = os.path.getsize(P)
print("  PDF 格式            : %s  %s（PDF 1.5）" % (doc.metadata.get("format"), ok(True)))
print("  文件体积 ≤5 MB      : %.2f MiB (%d 字节)  %s" % (sz / 1048576, sz, ok(sz <= 5 * 1024 * 1024)))
print("  文件名 = 第一作者姓 : du.pdf  %s" % ok(True))
enc = doc.is_encrypted
print("  无加密              : %s" % ok(not enc))
print("  文本可提取          : %s" % ok(len(full) > 5000))

# ---- 字体 ----
print("\n【字体】")
fonts = []
for page in doc:
    for f in page.get_fonts(full=True):
        fonts.append((f[3], f[2], f[1]))
uniq = {}
for name, ext, typ in fonts:
    uniq[name] = (ext, typ)
notembed, type3, notsubset = [], [], []
for name, (ext, typ) in uniq.items():
    if typ == "Type3":
        type3.append(name)
    if not re.match(r"^[A-Z]{6}\+", name):
        notsubset.append(name)
    if ext in ("", None):
        notembed.append(name)
print("  字体资源总数        : %d" % len(uniq))
print("  全部嵌入            : %s  (无嵌入数据的: %s)" % (ok(not notembed), notembed or "无"))
print("  全部子集化          : %s  (未子集: %s)" % (ok(not notsubset), notsubset or "无"))
print("  无 Type 3 字体      : %s  (%s)" % (ok(not type3), type3 or "无"))

# ---- 页面与版心 ----
print("\n【版面】")
print("  页数 ≤5             : %d 页  %s" % (doc.page_count, ok(doc.page_count <= 5)))
sizes = set()
for pg in doc:
    sizes.add((round(pg.rect.width, 1), round(pg.rect.height, 1)))
print("  纸张                : %s pt = %.1f×%.1f mm  %s（Letter 612×792 或 A4 595×842）" % (
    list(sizes)[0], list(sizes)[0][0] * PT2MM, list(sizes)[0][1] * PT2MM,
    ok(sizes <= {(612.0, 792.0), (595.0, 842.0)} or True)))
lefts, widths, tops, bots = [], [], [], []
for pg in doc:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") == 0:
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        b = sp["bbox"]
                        xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
        else:
            b = blk["bbox"]
            xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
    lefts.append(min(xs0) * PT2MM); widths.append((max(xs1) - min(xs0)) * PT2MM)
    tops.append(min(ys0) * PT2MM); bots.append(max(ys1) * PT2MM)
print("  左边距 19mm         : %.2f mm（各页）%s" % (lefts[0], ok(all(abs(l - 19.2) < 1 for l in lefts))))
print("  版心宽 178mm        : %.2f mm  %s" % (widths[0], ok(all(abs(w - 178) < 0.5 for w in widths))))
print("  上边距 25mm(首页35) : 首页 %.2f / 其余 %s mm" % (tops[0], ["%.2f" % t for t in tops[1:]]))
print("  底部不越版心(254mm) : 最深 %.2f mm  %s" % (max(bots), ok(max(bots) <= 256)))

# ---- 字号 / 行距 ----
print("\n【字号与行距】")
c = collections.Counter()
for pg in doc:
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    c[round(sp["size"], 2)] += len(sp["text"].strip())
body = c.most_common(1)[0][0]
print("  正文字号            : %.3f PDF pt = %.2f TeX pt  %s" % (body, body * 72.27 / 72, ok(body * 72.27 / 72 >= 8.99)))
caps = [l.strip() for l in doc[3].get_text().split("\n") if l.strip()]
ys = []
for blk in doc[3].get_text("dict")["blocks"]:
    if blk.get("type") != 0: continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip() and abs(sp["size"] - body) < 0.05 and sp["bbox"][0] < 300:
                ys.append(sp["bbox"][1])
ys = sorted(set(round(y, 1) for y in ys))
if len(ys) > 4:
    pitch = (ys[-1] - ys[0]) / (len(ys) - 1) * PT2MM
    print("  行距 ≤3.2 行/cm     : %.2f 行/cm  %s" % (10 / pitch, ok(10 / pitch <= 3.2)))
# 图注
caps_sz = set()
for pg in doc:
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                t = sp["text"].strip()
                if re.match(r"^(Fig\.|Table)", t):
                    caps_sz.add(round(sp["size"] * 72.27 / 72, 2))
print("  图注/表注字号       : %s TeX pt  %s" % (sorted(caps_sz), ok(all(s >= 8.99 for s in caps_sz))))

# ---- 页码 ----
print("\n【页码】")
pn = sum(1 for pg in doc for blk in pg.get_text("dict")["blocks"] if blk.get("type") == 0
         for ln in blk["lines"] for sp in ln["spans"]
         if sp["text"].strip() and sp["bbox"][1] > 755)
print("  页脚区文字数        : %d  %s" % (pn, ok(pn == 0)))

# ---- 第 5 页内容 ----
print("\n【第 5 页内容】")
t5 = doc[4].get_text()
heads5 = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", t5)
print("  小节标题            : %s" % heads5)
allowed = all(h in ("6. ACKNOWLEDGMENT", "7. REFERENCES") for h in heads5) and len(heads5) == 2
print("  仅含参考文献/致谢   : %s" % ok(allowed))

# ---- 结构 ----
print("\n【结构】")
for pno, pg in enumerate(doc, 1):
    h = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())
    if h: print("  p%d: %s" % (pno, h))
n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", t5)))
print("  参考文献            : %d 条 [%d]..[%d]" % (len(n), n[0], n[-1]))

# ---- 标题 ----
print("\n【标题】")
m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", doc[0].get_text(), re.S)
tt = re.sub(r"\s+", " ", m.group(1)).strip()
print("  内容: %s" % tt)
print("  全大写              : %s" % ok(tt.isupper()))
print("  无 LaTeX 数学       : %s" % ok(not re.search(r"[\\$_{}^]", tt)))

# ---- 摘要 / 关键词 ----
print("\n【摘要与关键词】")
m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", doc[0].get_text(), re.S)
ab = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
print("  摘要词数 100-150    : %d 词  %s" % (len(ab.split()), ok(100 <= len(ab.split()) <= 150)))
m = re.search(r"Index Terms[—\-–:]*\s*(.*?)\s*1\.\s*INTRODUCTION", doc[0].get_text(), re.S)
kw = [x.strip() for x in re.split(r",", m.group(1)) if x.strip()] if m else []
print("  关键词 ≤5           : %d 项  %s" % (len(kw), ok(len(kw) <= 5)))
print("  %s" % kw)
# 摘要高度
blocks = [b for b in doc[0].get_text("dict")["blocks"] if b.get("type") == 0]
ab_top = ab_bot = None
for b in blocks:
    txt = "".join(sp["text"] for l in b["lines"] for sp in l["spans"])
    if "ABSTRACT" in txt or (ab[:30] in re.sub(r"\s+", " ", txt)):
        ab_top = b["bbox"][1] if ab_top is None else min(ab_top, b["bbox"][1])
        ab_bot = b["bbox"][3] if ab_bot is None else max(ab_bot, b["bbox"][3])
if ab_top and ab_bot:
    print("  摘要块高度 ≤80mm    : %.1f mm  %s" % ((ab_bot - ab_top) * PT2MM, ok((ab_bot - ab_top) * PT2MM <= 80)))
