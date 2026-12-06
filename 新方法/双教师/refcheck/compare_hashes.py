# -*- coding: utf-8 -*-
"""Definitive check: does each README section-4 '写进文章' string reproduce the LIVE Overleaf \\bibitem line?
Compares SHA-256 of (a) README text prefixed with '\\bibitem{key} ' and (b) local main.tex transcription,
against the hashes captured in-page from the live Overleaf editor.
"""
import hashlib, io, json

live = json.load(open('live_hashes.json', encoding='utf-8'))          # [{hash,key,len,n}]
bib_lines = [l for l in io.open('main_tex_bib.txt', encoding='utf-8').read().splitlines() if l.strip()]
rd_lines = io.open(r'C:\Ai\a800\新方法\双教师\图1\README_文献核查.md', encoding='utf-8').read().splitlines()

def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

# --- parse README section 四 ---
sec = False
cur = None
readme = {}
for ln in rd_lines:
    if ln.startswith('## 四、'):
        sec = True; continue
    if sec and ln.startswith('## 五、'):
        break
    if not sec:
        continue
    if ln.startswith('### ['):
        num = int(ln.split(']')[0][5:])
        cur = num
    elif cur and ln.startswith('- **写进文章**'):
        a, b = ln.find('`'), ln.rfind('`')
        readme[cur] = ln[a + 1:b]

print('entries: live=%d local=%d readme=%d' % (len(live), len(bib_lines), len(readme)))
assert len(live) == len(bib_lines) == len(readme) == 25

mismatch = 0
for i, rec in enumerate(live, 1):
    key = rec['key']
    rd_text = readme[i]
    recon = '\\bibitem{%s} %s' % (key, rd_text)
    rd_ok = sha(recon) == rec['hash'] and len(recon) == rec['len']
    lo_ok = sha(bib_lines[i - 1]) == rec['hash'] and len(bib_lines[i - 1]) == rec['len']
    if rd_ok and lo_ok:
        print('[%2d] %-18s README==LIVE  LOCAL==LIVE' % (i, key))
    else:
        mismatch += 1
        print('[%2d] %-18s README==LIVE:%s  LOCAL==LIVE:%s' % (i, key, rd_ok, lo_ok))
        if not rd_ok:
            print('     README text : %s' % rd_text)
            print('     README hash : %s' % sha(recon))
            print('     LIVE   hash : %s' % rec['hash'])
print('=' * 70)
print('MISMATCHES:', mismatch)
