from pathlib import Path

p = Path('output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

REPL = [
    # abstract
    ("and outperforms the strongest baseline in 5-shot and 1-shot ScanNet++ evaluation.",
     "and outperforms the strongest baseline in both the 5-shot and 1-shot ScanNet++ evaluation settings."),
    # intro p3
    ("compounded by class imbalance, hinder fine-grained discrimination.",
     "compounded by class imbalance, hinder fine-grained discrimination among novel classes."),
    # intro p4
    ("rather than external vision-language supervision.",
     "rather than external vision-language supervision from pretrained multimodal models."),
    # intro p5
    ("to expand small-scale training image datasets",
     "to expand small-scale training image datasets in low-data settings"),
    # intro p6
    ("and its influence on subsequent student learning.",
     "and its influence on the subsequent learning of the student model."),
    # intro contributions lead-in
    ("and student optimization:",
     "and student optimization, as summarized by the following three contributions:"),
    # problem p1
    ("without forgetting base knowledge.",
     "without forgetting the knowledge previously acquired on the base classes."),
    # problem p2 (before eq.1)
    ("of points with valid merged training labels,",
     "of points with valid merged training labels across all supervision sources,"),
    # problem p3 (before eq.2)
    ("using the harmonic mean of base and novel IoU, denoted by $B$ and $N$,",
     "using the harmonic mean of the base and novel IoU values, denoted by $B$ and $N$, respectively,"),
    # problem p4
    ("We therefore re-weight supervision while protecting native base annotations.",
     "We therefore re-weight supervision while preserving the native annotations of the base classes during adaptation."),
    # method overview
    ("The same framework applies to the 1-shot setting and to ScanNet++.",
     "The same framework applies to the 1-shot setting as well as to ScanNet++."),
    # 3.2 intro
    ("applies class-wise gating and audit-driven suppression of noisy classes.",
     "applies class-wise gating together with audit-driven suppression of noisy classes across novel categories."),
    # anchor select (before eq.3)
    ("count above calibrated-score threshold $t$. We select",
     "count above calibrated-score threshold $t$. We select the class-wise threshold as follows:"),
    # only if (before eq.4)
    ("Point $p$ is a \\emph{consensus anchor}, $g(p)=1$, only if",
     "Point $p$ is a \\emph{consensus anchor}, $g(p)=1$, only if all of the following conditions hold simultaneously:"),
    # after eq.4
    ("across differently calibrated novel object classes.",
     "across the differently calibrated novel object classes that appear in our experiments."),
    # high-noise (before eq.5)
    ("Novel classes with both low precision and high prediction mass form",
     "Novel classes with both low precision and high prediction mass form the high-noise class set defined below:"),
    # after eq.5
    ("The teacher side thereby identifies anchors to emphasize and high-noise supervision to attenuate.",
     "In this way, the teacher side identifies the anchors to emphasize and the high-noise supervision to attenuate during student training."),
    # weighted delivery (before eq.6)
    ("we replace the uniform point-wise average in Eq.~\\eqref{eq:objective} with",
     "we replace the uniform point-wise average in Eq.~\\eqref{eq:objective} with the following weighted objective:"),
    # raw weight (before eq.7)
    ("the raw weight is",
     "the raw weight assigned to each point is defined as follows:"),
    # after base isolation
    ("without an auxiliary loss or tunable regularization penalty.",
     "without requiring an auxiliary loss term or any additional tunable regularization penalty."),
    # quantitative results end
    ("using shared support-set splits and matched evaluation protocols.",
     "using the same support-set splits and matched evaluation protocols in every setting."),
    # qualitative results end
    ("rather than a dataset-wide average over validation scenes.",
     "rather than a dataset-wide average computed over all validation scenes of the benchmark."),
    # conclusion
    ("Future work will study online calibration and broader multi-teacher arbitration.",
     "Future work will study online calibration and a broader arbitration mechanism across multiple heterogeneous teachers."),
]

for old, new in REPL:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'COUNT {n} for: {old[:70]}')
    s = s.replace(old, new)

p.write_text(s, encoding='utf-8')
print('applied', len(REPL), 'replacements')
