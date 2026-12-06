import re
from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/references.tex')
s = p.read_text(encoding='utf-8')

pattern = re.compile(r'\s*\\doi\{[^}]*\}')
before = len(pattern.findall(s))
s2 = pattern.sub('', s)
after = len(pattern.findall(s2))
p.write_text(s2, encoding='utf-8')
print('removed', before, 'remaining', after)
for line in s2.splitlines():
    if any(k in line for k in ('humanimage', 'mobileunet', 'mixssc')):
        print(line[:200])
