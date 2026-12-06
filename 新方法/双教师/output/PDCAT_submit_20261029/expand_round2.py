from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

REPL = [
    ("and its influence on the subsequent learning of the student model.",
     "and its influence on the subsequent learning of the student model itself."),
    ("without forgetting the knowledge previously acquired on the base classes.",
     "without forgetting the knowledge previously acquired on the base classes before adaptation."),
    ("We therefore re-weight supervision while preserving the native annotations of the base classes during adaptation.",
     "We therefore re-weight supervision while preserving the native annotations of the base classes during the entire adaptation stage."),
    ("We select the class-wise threshold as follows:",
     "We select the class-wise threshold as follows, scanning the grid in increasing order:"),
    ("the high-noise supervision to attenuate during student training.",
     "the high-noise supervision to attenuate during subsequent student training."),
    ("the raw weight assigned to each point is defined as follows:",
     "the raw weight assigned to each point is then defined as follows:"),
    ("without requiring an auxiliary loss term or any additional tunable regularization penalty.",
     "without requiring an auxiliary loss term or any additional tunable regularization penalty during training."),
    ("using the same support-set splits and matched evaluation protocols in every setting.",
     "using the same support-set splits and matched evaluation protocols in every reported setting."),
    ("and a broader arbitration mechanism across multiple heterogeneous teachers.",
     "and a broader arbitration mechanism across multiple heterogeneous teachers with different reliabilities."),
]

for old, new in REPL:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'COUNT {n} for: {old[:70]}')
    s = s.replace(old, new)

p.write_text(s, encoding='utf-8')
print('applied', len(REPL))
