import re
from pathlib import Path

p = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

print('=== SECTION HEADINGS ===')
for m in re.finditer(r'\\(section|subsection)\*?\{([^}]*)\}', s):
    line = s[:m.start()].count('\n') + 1
    print(f'{line:5d}  {m.group(1)[:4]:4s}  {m.group(2)}')

print()
print('=== CAPTIONS ===')
for m in re.finditer(r'\\caption\{', s):
    line = s[:m.start()].count('\n') + 1
    seg = s[m.start():m.start() + 300].replace('\n', ' ')
    print(f'{line:5d}  {seg[:260]}')

print()
print('=== ENVIRONMENTS ===')
for m in re.finditer(r'\\begin\{(table|figure)\*?\}(\{[^}]*\})?', s):
    line = s[:m.start()].count('\n') + 1
    print(f'{line:5d}  {m.group(1)}')
