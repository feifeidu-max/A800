# -*- coding: utf-8 -*-
"""Compare the '写进文章' strings in README section 四 against the real \\bibitem entries."""
import re, sys, io

README = r"C:\Ai\a800\新方法\双教师\图1\README_文献核查.md"
BIB = r"C:\Ai\a800\新方法\双教师\refcheck\main_tex_bib.txt"

rd = io.open(README, encoding="utf-8").read().splitlines()
bib = io.open(BIB, encoding="utf-8").read().splitlines()

# --- parse README section 四 ---
sec = None
readme_refs = {}   # n -> (key, written_text, raw_line_no)
cur = None
for i, ln in enumerate(rd, 1):
    if ln.startswith("## 四、"):
        sec = True
        continue
    if sec and ln.startswith("## 五、"):
        break
    if not sec:
        continue
    m = re.match(r"^### \[(\d+)\]\s+([A-Za-z0-9_]+)", ln)
    if m:
        cur = (int(m.group(1)), m.group(2), i)
        continue
    if cur and ln.startswith("- **写进文章**"):
        # content between first ` and last `
        first = ln.find("`")
        last = ln.rfind("`")
        text = ln[first + 1:last] if first != -1 and last > first else ln
        readme_refs[cur[0]] = (cur[1], text, cur[2], i)

# --- parse bib ---
bib_entries = []  # (key, text, line_no)
for i, ln in enumerate(bib, 1):
    m = re.match(r"^\\bibitem\{([^}]+)\}\s*(.*)$", ln)
    if m:
        bib_entries.append((m.group(1), m.group(2), i))

print("README refs parsed:", len(readme_refs), " | bib entries:", len(bib_entries))
print("=" * 110)

bad = 0
for idx, (key, text, sec_line, w_line) in sorted(readme_refs.items()):
    if idx - 1 >= len(bib_entries):
        print("[%d] MISSING bib entry" % idx); bad += 1; continue
    bkey, btext, bline = bib_entries[idx - 1]
    key_ok = (key == bkey)
    txt_ok = (text == btext)
    if key_ok and txt_ok:
        print("[%2d] OK   key=%s" % (idx, key))
    else:
        bad += 1
        print("[%2d] MISMATCH  README_key=%s  BIB_key=%s" % (idx, key, bkey))
        if not txt_ok:
            print("     README(sec line %d / write line %d): %s" % (sec_line, w_line, text))
            print("     BIB   (line %d): %s" % (bline, btext))
            # show first difference
            n = min(len(text), len(btext))
            for j in range(n):
                if text[j] != btext[j]:
                    print("     first diff at char %d: README=%r  BIB=%r" % (j, text[max(0,j-40):j+40], btext[max(0,j-40):j+40]))
                    break
            else:
                print("     length differs: README=%d BIB=%d" % (len(text), len(btext)))
print("=" * 110)
print("TOTAL mismatches:", bad)
