import re

ic = open('icassp_src/main.tex', encoding='utf-8', errors='ignore').read()
pd = open('pdcat_src/main.tex', encoding='utf-8', errors='ignore').read()


def abstract_words(s):
    m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', s, re.S)
    if not m:
        return None
    t = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', '', m.group(1))
    t = t.replace('$', ' ').replace('{', '').replace('}', '').replace('~', ' ')
    return len(t.split())


print('abstract_words icassp', abstract_words(ic), 'pdcat', abstract_words(pd))


def tables(s):
    out = []
    for m in re.finditer(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', s, re.S):
        body = m.group(1)
        cap = re.search(r'\\caption\{([^}]*)\}', body)
        rows = re.findall(r'\\\\', body)
        vals = re.findall(r'\d+\.\d+', body)
        out.append({'caption': cap.group(1)[:90] if cap else '', 'rows': len(rows), 'numbers': len(vals)})
    return out


print('\nICASSP tables:')
for t in tables(ic):
    print(' ', t)
print('PDCAT tables:')
for t in tables(pd):
    print(' ', t)

ic_bib = re.search(r'\\begin\{thebibliography\}(.*?)\\end\{thebibliography\}', ic, re.S)
ic_refs = len(re.findall(r'\\bibitem', ic_bib.group(1))) if ic_bib else 0
pd_refs = len(re.findall(r'\\bibitem', pd))
print('\nbibitems icassp', ic_refs, 'pdcat', pd_refs)

# full diff tail
import difflib


def body(s):
    s = re.sub(r'(?m)(?<!\\)%.*$', '', s)
    m = re.search(r'\\begin\{document\}(.*?)(\\end\{document\}|\\input\{references\})', s, re.S)
    s = m.group(1) if m else s
    s = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', '', s, flags=re.S)
    return s


def sents(s):
    s = re.sub(r'\s+', ' ', body(s))
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z(])', s)
    return [x.strip() for x in parts if len(x.strip()) > 25]


a, b = sents(ic), sents(pd)
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
ops = [o for o in sm.get_opcodes() if o[0] != 'equal']
tag, i1, i2, j1, j2 = ops[-1]
print('\n=== last opcode', tag, '===')
for x in a[i1:i2]:
    print('ICASSP-:', x[:500])
for x in b[j1:j2]:
    print('PDCAT +:', x[:500])
