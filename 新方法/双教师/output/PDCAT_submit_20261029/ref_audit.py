import re

s = open('ol_push/main.tex', encoding='utf-8').read()
r = open('ol_push/references.tex', encoding='utf-8').read()

items = re.findall(r'\\bibitem\{([^}]+)\}', r)
print('bibitems:', len(items))

body = s.split('\\begin{document}')[1]
seen = []
for m in re.finditer(r'\\cite\{([^}]+)\}', body):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in seen:
            seen.append(k)

print('first-cite order (first 12):', seen[:12])
print('bibitem order  (first 12):', items[:12])
print('same order:', seen == items)
num = {k: i + 1 for i, k in enumerate(items)}
print('numbers of first 12 cited:', [num[k] for k in seen[:12]])

# entry-level sanity checks
entries = re.split(r'\\bibitem\{', r)[1:]
print('\n--- entries ---')
for e in entries:
    key, text = e.split('}', 1)
    text = ' '.join(text.split())
    flags = []
    if not re.search(r'\(\d{4}\)', text):
        flags.append('NO-YEAR')
    if ' et al.' in text:
        flags.append('ET-AL')
    if not re.search(r'pp\.', text) and 'Art. no.' not in text:
        flags.append('NO-PAGES')
    if 'In:' not in text and 'Trans.' not in text and 'Journal' not in text and 'Proc.' not in text:
        flags.append('FORMAT?')
    print(f'{key:18s} {" ".join(flags):24s} {text[:95]}')
