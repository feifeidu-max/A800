from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')
old_title = r'\title{Dual-Teacher Consensus Distillation with Reliability-Aware Re-Weighting for Generalized Few-Shot 3D Semantic Segmentation}'
new_title = r'\title{Efficient Dual-Teacher Consensus Distillation with Reliability-Aware Re-Weighting for Generalized Few-Shot 3D Semantic Segmentation}'
old_run = r'\titlerunning{Dual-Teacher Consensus Distillation for 3D Segmentation}'
new_run = r'\titlerunning{Efficient Dual-Teacher Consensus Distillation for 3D Segmentation}'

assert s.count(old_title) == 1, ('title count', s.count(old_title))
assert s.count(old_run) == 1, ('running count', s.count(old_run))
s = s.replace(old_title, new_title).replace(old_run, new_run)
p.write_text(s, encoding='utf-8')
print('updated')
print([l for l in s.splitlines() if l.startswith(r'\title') or l.startswith(r'\titlerunning')])
