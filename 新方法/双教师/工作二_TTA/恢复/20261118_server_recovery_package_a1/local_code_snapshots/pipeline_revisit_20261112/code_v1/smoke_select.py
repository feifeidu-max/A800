"""Smoke-check one fold and the deployment selection for all three S arms."""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import s_bank64 as S

bank = S.load_bank(S.SUPPORT_ROOT / 'scpp_k5_r1_support_s20261106_a1' / 'bank.npz')
x = np.asarray(bank['feat'], dtype=np.float64)
y = np.asarray(bank['label'], dtype=np.int64)
group = np.asarray(bank['room']).astype(str)
scene = np.asarray(bank['scene']).astype(str)
pid = np.asarray(bank['point_id'], dtype=np.int64)
coord = np.asarray(bank['coord'], dtype=np.float64)
norms = np.linalg.norm(x, axis=1)
xu = x / norms[:, None]
counts = {c: int((y == c).sum()) for c in range(S.CLASSES)}
rho = {c: min(S.CAP, counts[c]) / float(counts[c]) for c in range(S.CLASSES)}
folds = np.unique(group)
print('bank rows %d groups %d classes %d cap %d'
      % (len(y), len(folds), S.CLASSES, S.CAP))
print('rho range %.3f-%.3f  no-compression classes %d'
      % (min(rho.values()), max(rho.values()),
         sum(1 for c in rho if counts[c] <= S.CAP)))
for arm in ('S_random64', 'S_space64', 'S_joint64'):
    started = time.time()
    one = S.select_rows(arm, group != folds[0], (S.HASH_TAG, 'scpp', 5, 1, arm, str(folds[0])),
                        y, group, scene, pid, coord, xu, rho)
    mid = time.time()
    dep = S.select_rows(arm, np.ones(len(y), dtype=bool), (S.HASH_TAG, 'scpp', 5, 1, arm, 'deploy'),
                        y, group, scene, pid, coord, xu, rho)
    end = time.time()
    per_class = np.bincount(y[dep], minlength=S.CLASSES)
    print('%-11s fold=%4d %.2fs deploy=%4d %.2fs min/max per class %d/%d groups %d'
          % (arm, len(one), mid - started, len(dep), end - mid,
             per_class.min(), per_class.max(), len(np.unique(group[dep]))))
