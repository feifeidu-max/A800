import json
import sys
import numpy as np

sys.path.insert(0, '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
from gfs_class_space_v4 import GFS57_INTERLEAVED, BF2BN, NUM_BASE  # noqa: E402

CFG = [12, 14, 15, 16, 17, 21, 23, 25, 26, 27, 29, 33, 34, 36, 37, 39, 46, 50, 53, 54, 55, 56]
AUD = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/audit_train_rerun_20260911.json'
CAL = '/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/calibration_v2/regis1.json'

aud = json.load(open(AUD))['classes']
cal = json.load(open(CAL))['per_class_fit_stats']

# basefirst index -> interleaved index
BF2BN = list(np.asarray(BF2BN).reshape(-1))
print('BF2BN_len', len(BF2BN))
cfg_bn = sorted(BF2BN[b] for b in CFG)
print('cfg_ids_bn      ', cfg_bn)

# audit-based selection
aud_sel, aud_stats = [], {}
for bn, name in enumerate(GFS57_INTERLEAVED):
    st = aud.get(name)
    if st is None:
        continue
    aud_stats[bn] = (st['pred'], st['precision'])
    if bn not in {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40} and st['precision'] < 0.5 and st['pred'] >= 2e5:
        aud_sel.append(bn)
print('audit_sel_bn    ', sorted(aud_sel))
print('cfg==audit', sorted(aud_sel) == cfg_bn)

# support-only purity selection (mass from audit = label-free prediction count)
sup_sel = []
for bn, name in enumerate(GFS57_INTERLEAVED):
    if bn in {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}:
        continue
    st = cal.get(str(bn))
    if st is None or bn not in aud_stats:
        continue
    purity = st.get('oof_purity_at_chosen')
    mass = aud_stats[bn][0]
    if purity is not None and purity < 0.5 and mass >= 2e5:
        sup_sel.append(bn)
print('support_sel_bn  ', sorted(sup_sel))
print('support==audit', sorted(sup_sel) == sorted(aud_sel))
print('support==cfg  ', sorted(sup_sel) == cfg_bn)

print('--- per-class support purity vs audit precision (novel) ---')
for bn, name in enumerate(GFS57_INTERLEAVED):
    if bn in {0, 1, 2, 3, 4, 6, 9, 12, 19, 24, 28, 40}:
        continue
    st = cal.get(str(bn), {})
    p = st.get('oof_purity_at_chosen')
    a = aud_stats.get(bn)
    if a is None:
        continue
    mark = 'H' if bn in cfg_bn else ' '
    print(f'{mark} bn={bn:2d} {name[:22]:22s} sup_purity={str(p):6s} n_pos={str(st.get("n_pos")):6s} audit_prec={a[1]:.3f} mass={a[0]}')
