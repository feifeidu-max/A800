from pathlib import Path
import re
p=Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')
s=p.read_text(encoding='utf-8')
s=re.sub(r'\\(?:label|ref|eqref|cite)\{[^}]*\}', '', s)
out=Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/evidence/manuscript_for_acronyms.txt')
out.write_text(s,encoding='utf-8')
print('Saved text input for advisory acronym check')
