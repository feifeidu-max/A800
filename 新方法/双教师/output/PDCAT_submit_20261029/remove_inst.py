from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

before = s.count(r'\inst{1}')
s2 = s.replace(r'\inst{1}', '')
after = s2.count(r'\inst{1}')
p.write_text(s2, encoding='utf-8')
print('removed', before - after, 'remaining', after)
for line in s2.splitlines():
    if line.startswith(r'\author') or line.startswith('Yaofo~Chen') or line.startswith(r'\institute'):
        print(line)
