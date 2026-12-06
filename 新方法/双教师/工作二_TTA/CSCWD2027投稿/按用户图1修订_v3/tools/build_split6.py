"""Split the combined payload into two object files plus a small main file."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / 'split5/figdata.tex').read_text(encoding='utf-8')
res_marker = '\\pdfpageresources{'
idx = src.index(res_marker)
objects, resources = src[:idx], src[idx:]
first = objects.index('\\begingroup')
second = objects.index('\\begingroup', first + 1)
fig1, qual = objects[:second], objects[second:]
assert 'FigOne' in fig1 and 'QualScene' in qual

out = ROOT / 'split6'
out.mkdir(exist_ok=False)
(out / 'fig1data.tex').open('x', encoding='utf-8', newline='\n').write(fig1)
(out / 'qualdata.tex').open('x', encoding='utf-8', newline='\n').write(qual)

main = (ROOT / 'split3/main.tex').read_text(encoding='utf-8')
old = '\\input{fig1data}\n\\input{qualdata}'
assert old in main
main = main.replace(old, old + '\n' + resources.rstrip())
(out / 'main.tex').open('x', encoding='utf-8', newline='\n').write(main)

for name in ('main.tex', 'fig1data.tex', 'qualdata.tex'):
    path = out / name
    print(name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print('resources line present:', '\\pdfpageresources{' in main)
