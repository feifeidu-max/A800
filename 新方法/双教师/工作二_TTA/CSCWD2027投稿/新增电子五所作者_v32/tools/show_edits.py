import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old = (root / 'inbound/v175-cloud/main_tex/main.tex').read_text(encoding='utf-8')
new = (root / 'main.tex').read_text(encoding='utf-8')

pairs = [
    ('摘要',
     'On our reproduction of HOP3D, a model based on hierarchical orthogonal prototypes, SGCA raises HM',
     'On our HOP3D reproduction, SGCA raises HM'),
    ('基准',
     'by class and scan or block. Base labels come from training. Per class, we sample up to eight '
     '0.5-m-radius patches with up to 16 permitted original points each and remove duplicate points.',
     'by class and scan or block; base labels come from training. Per class, we sample up to '
     'eight 0.5-m-radius patches of up to 16 original points and remove duplicates.'),
    ('对比方法',
     r'Published HOP3D scores provide context; we measure gains on our frozen HOP3D reproduction~\cite{du2026}.',
     r'Published HOP3D scores give context; gains use our frozen reproduction~\cite{du2026}.'),
    ('重建权重',
     r'At both shot counts, the HM values for $\beta=0.75$ and $\beta=1$ agree to two decimal places. '
     r'The former retains one quarter of the copied probabilities when nearby anchors contribute; '
     r'the latter uses their weighted estimate alone.',
     r'At both shot counts, $\beta=0.75$ and $\beta=1$ agree to two decimal places; '
     r'$\beta=0.75$ retains one quarter of the copied probabilities.'),
    ('重建诊断',
     'A separate diagnostic on 27 development scans uses a single five-shot support registration. '
     r'Across these scans, probability smoothing, feature smoothing, and grouped fusion change HM by '
     r'$+0.002$, $-0.009$, and $+0.025$ points, respectively. Grouped fusion gives the largest increase in HM.',
     'A separate diagnostic uses 27 development scans in one five-shot registration. '
     r'Across these scans, grouped fusion gives the largest change at $+0.025$ HM points, '
     r'and probability and feature smoothing give $+0.002$ and $-0.009$.'),
    ('消融对照',
     'NLL measures confidence in the true support label even if the predicted class stays the same. '
     r'In the independent query evaluation, which scores the predicted labels, the corresponding '
     r'ScanNet++ one-shot gain is 2.552 HM points (Table~\ref{tab:main}).',
     'NLL measures confidence on support labels, whereas query IoU reflects predicted labels; '
     r'the ScanNet++ one-shot gain is 2.552 HM points (Table~\ref{tab:main}).'),
    ('结论一',
     'Support-Guided Classifier Adaptation (SGCA) reuses training annotations to refine decisions in frozen 3D feature space.',
     'SGCA reuses training annotations to refine decisions in frozen 3D feature space.'),
    ('结论二',
     'without changing the trained encoder or adding annotations.',
     'with the same encoder and annotations.'),
]

print('=== 逐条核验（原句只见于 v175，现句只见于 v182）===')
ok = True
for tag, a, b in pairs:
    in_old, in_new = old.count(a), new.count(b)
    bad = old.count(b) or new.count(a)
    status = 'PASS' if (in_old == 1 and in_new == 1 and bad == 0) else 'CHECK'
    ok &= status == 'PASS'
    print(f'[{status}] {tag}: old={in_old} new={in_new} cross={bad}')
print('ALL PASS' if ok else 'SOME NEED ATTENTION')

print('\n=== 其余正文变化（按段落） ===')
def paras(t):
    body = t.split(r'\section{Introduction}', 1)[1]
    return [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
po, pn = paras(old), paras(new)
print('段落数:', len(po), '->', len(pn))
