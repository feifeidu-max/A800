"""Make the main table available before the experimental setup crosses a page."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / 'main.tex'
text = path.read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == '0a3c0a7c67a9d24d615ac8a3c891d3f35eb17000ef4da30be451f8aa260cf126'
with (root / 'verification/main-a1.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
start = text.index(r'\begin{table*}')
end = text.index(r'\end{table*}', start) + len(r'\end{table*}')
table = text[start:end]
assert r'\label{tab:main}' in table
text = text[:start] + text[end:]
anchor = '\\section{Experiments}\n'
assert text.count(anchor) == 1
text = text.replace(anchor, anchor + table + '\n\n', 1)
with path.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
