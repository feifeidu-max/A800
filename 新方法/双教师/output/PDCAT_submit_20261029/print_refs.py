import re

r = open('ol_push/references.tex', encoding='utf-8').read()
parts = re.split(r'\\bibitem\{', r)[1:]
for i, e in enumerate(parts, 1):
    key, text = e.split('}', 1)
    text = text.replace('\\emph{', '').replace('}', '').replace('\\ss', 'ß')
    text = ' '.join(text.split())
    print(f'{i:2d} [{key}] {text}')
