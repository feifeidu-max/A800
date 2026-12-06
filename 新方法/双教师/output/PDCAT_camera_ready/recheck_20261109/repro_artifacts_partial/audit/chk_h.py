import json
import sys

sys.path.insert(0, '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
from gfs_class_space_v4 import GFS57_INTERLEAVED, NUM_BASE  # noqa: E402

AUD = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.json'
d = json.load(open(AUD))
classes = d['classes']
print('n_classes_in_audit', len(classes))
print('n_scenes', d['scenes'])

# interleaved index -> name
idx2name = {i: n for i, n in enumerate(GFS57_INTERLEAVED)}
base_ids = set()
# base classes are the 12 that are not novel; GFS57_INTERLEAVED lists all 57, base ids given in manifest
base_ids = {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}
print('num_base', len(base_ids), 'num_total', len(idx2name))

rows = []
for i, name in idx2name.items():
    st = classes.get(name)
    if st is None:
        continue
    rows.append((i, name, st['pred'], st['precision'], i in base_ids))

tot_novel_pred = sum(r[2] for r in rows if not r[4])
print('novel_total_pred', tot_novel_pred)

low = [r for r in rows if (not r[4]) and r[3] < 0.5]
print('novel_prec_lt_0.5', len(low))
hi = [r for r in low if r[2] >= 2e5]
print('novel_prec_lt_0.5_and_mass_ge_2e5', len(hi))
print('selected_ids', sorted(r[0] for r in hi))
print('mass_share_of_novel_pred', round(sum(r[2] for r in hi) / tot_novel_pred * 100, 1), '%')

target = [12, 14, 15, 16, 17, 21, 23, 25, 26, 27, 29, 33, 34, 36, 37, 39, 46, 50, 53, 54, 55, 56]
print('matches_config_ids', sorted(r[0] for r in hi) == target)

for nm in ('office chair', 'chair'):
    st = classes.get(nm)
    if st:
        print(nm, 'pred', st['pred'], 'precision', st['precision'],
              'errors', int(round(st['pred'] * (1 - st['precision']))))

print('--- top 8 by pred ---')
for r in sorted(rows, key=lambda z: -z[2])[:8]:
    print(r[0], r[1], r[2], round(r[3], 3), 'base' if r[4] else 'novel')
