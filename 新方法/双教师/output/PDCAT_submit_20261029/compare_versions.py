import re
import difflib

ic = open('icassp_src/main.tex', encoding='utf-8', errors='ignore').read()
pd = open('pdcat_src/main.tex', encoding='utf-8', errors='ignore').read()
pd_ref = open('pdcat_src/references.tex', encoding='utf-8', errors='ignore').read()


def body(s):
    s = re.sub(r'(?m)(?<!\\)%.*$', '', s)
    m = re.search(r'\\begin\{document\}(.*?)(\\end\{document\}|\\input\{references\})', s, re.S)
    s = m.group(1) if m else s
    s = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', '', s, flags=re.S)
    s = re.sub(r'\\begin\{center\}.*?\\end\{center\}', '', s, flags=re.S)
    s = re.sub(r'\\begin\{(figure|table)\*?\}(\[[^\]]*\])?.*?\\end\{\1\*?\}', '', s, flags=re.S)
    s = re.sub(r'\\(cite|ref|eqref|label)\{[^}]*\}', '[C]', s)
    s = re.sub(r'\\(section|subsection|subsubsection)\*?\{([^}]*)\}', r'\n## \2\n', s)
    s = re.sub(r'\\begin\{abstract\}|\\end\{abstract\}', '\n## ABSTRACT\n', s)
    s = re.sub(r'\\(textbf|emph|textit|texttt|textrm|text)\{([^{}]*)\}', r'\2', s)
    s = re.sub(r'\\noindent|\\par|\\centering|\\small|\\footnotesize|\\normalsize', '', s)
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', '', s)
    s = s.replace('$', '').replace('{', '').replace('}', '').replace('~', ' ')
    s = re.sub(r'[ \t]+', ' ', s)
    s = re.sub(r'\n\s*\n+', '\n', s)
    return s


def sents(s):
    s = re.sub(r'\s+', ' ', body(s))
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z(])', s)
    return [x.strip() for x in parts if len(x.strip()) > 25]


a, b = sents(ic), sents(pd)
print('sentences', len(a), len(b), 'refs icassp', ic.count('\\bibitem'), 'pdcat', pd_ref.count('\\bibitem'))
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
print('similarity', round(sm.ratio(), 4))
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal':
        continue
    print('\n===', tag, '===')
    for x in a[i1:i2][:8]:
        print('ICASSP-:', x[:280])
    for x in b[j1:j2][:8]:
        print('PDCAT +:', x[:280])
