from pathlib import Path

p = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

old = ('\\keywords{few-shot learning \\and 3D point cloud segmentation \\and pseudo-labels '
       '\\and knowledge distillation \\and vision-language models}')
new = ('\\keywords{Few-shot learning \\and 3D point cloud segmentation \\and Pseudo-labels '
       '\\and Knowledge distillation \\and Vision-language models}')

n = s.count(old)
print('hits:', n)
if n != 1:
    raise SystemExit('unexpected')

s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8', newline='\n')
import re
print('now:', re.search(r'\\keywords\{[^}]*\}', s).group(0))
print('chars:', len(s))
