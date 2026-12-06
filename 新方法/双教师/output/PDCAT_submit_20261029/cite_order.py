import re
from pathlib import Path

main = Path('output/PDCAT_submit_20261029/audit_src/main.tex').read_text(encoding='utf-8')
refs = Path('output/PDCAT_submit_20261029/audit_src/references.tex').read_text(encoding='utf-8')

items = re.findall(r'\\bibitem\{([^}]+)\}', refs)
order = {k: i + 1 for i, k in enumerate(items)}

bad = []
for m in re.finditer(r'\\cite\{([^}]+)\}', main):
    nums = [order[k.strip()] for k in m.group(1).split(',') if k.strip() in order]
    if nums != sorted(nums):
        bad.append((m.group(1), nums))
print('nonascending_brackets', len(bad), bad[:3])
print('ref_count', len(items))
