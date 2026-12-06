from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

REPL = [
    ("preserves native base annotations during student adaptation.",
     "preserves native base annotations during the student adaptation stage."),
    ("the fully supervised model serves as a reference rather than a ranked competitor.",
     "the fully supervised model serves as a reference rather than a ranked competitor in the comparison reported in this section."),
    ("yielding 45.98 HM IoU and a cumulative gain of $1.42$pt over the reproduced baseline.",
     "yielding 45.98 HM IoU and a cumulative gain of $1.42$pt over the reproduced baseline across the five folds."),
    ("These training anchors differ from the full-set agreement audit.",
     "These training anchors differ from the full-set agreement audit obtained on the annotated training points."),
    ("while the joint precision--mass criterion protects merely rare classes.",
     "while the joint precision--mass criterion protects merely rare classes from being suppressed by the precision criterion."),
    ("supporting re-weighting to strengthen reliable signals rather than pseudo-label quantity alone.",
     "supporting re-weighting to strengthen reliable signals rather than pseudo-label quantity alone in the supervision field of the student model."),
]

for old, new in REPL:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'COUNT {n} for: {old[:70]}')
    s = s.replace(old, new)

p.write_text(s, encoding='utf-8')
print('applied', len(REPL))
