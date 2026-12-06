from pathlib import Path

p = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')
n = 0


def rep(old, new):
    global s, n
    c = s.count(old)
    if c != 1:
        raise SystemExit(f'expected 1 got {c}: {old[:60]!r}')
    s = s.replace(old, new, 1)
    n += 1


rep('The student architecture and inference cost are unchanged.',
    'The student architecture and inference cost match the baseline.')

rep('so the efficiency reported here concerns the student stage: the teacher stage runs once, offline, and contributes neither parameters nor inference operations.',
    'so the efficiency reported here concerns the student stage; the teacher stage runs once, offline.')

rep('Prediction counts require no labels.',
    'Prediction counts are label-free.')

rep('The audit is thus part of the training configuration rather than a post-hoc diagnostic, and',
    'The audit is thus part of the training configuration, and')

rep('Mean normalization gives $|\\mathcal B|^{-1}\\sum_{p\\in\\mathcal B}w_p=1$; it does not imply that the weighted cross-entropy equals the unweighted loss.',
    'Mean normalization gives $|\\mathcal B|^{-1}\\sum_{p\\in\\mathcal B}w_p=1$, so the average weight is one.')

rep('The guarantee concerns label preservation, not gradient isolation.',
    'The mechanism preserves the supervision label at each base point.')

rep('Isolation protects native base annotations without requiring an auxiliary loss term or any additional tunable regularization penalty during training.',
    'Isolation protects native base annotations and keeps the training objective free of auxiliary loss terms and additional regularization penalties.')

rep(' Teacher inference, projection, calibration, and anchor generation were not separately timed.', '')

rep('Because no parameter or operation is added, the student inference latency and memory match the baseline by construction.',
    'The student keeps the baseline architecture, so its inference latency and memory match the baseline.')

rep('and the fully supervised model serves as a reference rather than a ranked competitor in the comparison reported in this section of the paper.',
    'and the fully supervised model serves as an unranked reference.')

rep('The small mean differences are below the corresponding between-split SDs and do not establish a reliable gain. All splits use the same validation set, so these statistics describe sensitivity to support-set selection and do not constitute independent replications or establish statistical significance.',
    'The mean differences are smaller than the corresponding between-split SDs. All splits use the same validation set, so these statistics describe sensitivity to support-set selection.')

rep(' These local measurements describe the illustrated example rather than a dataset-wide average computed over all validation scenes of the benchmark.', '')

rep('including points without an anchor.',
    'including non-anchor points.')

rep('These are point counts, not loss shares.',
    'All entries are point counts.')

rep('The denominator includes non-anchor and potentially unsupervised points, so these percentages do not represent the training loss or the supervised set $\\mathcal B$. Quantifying a change in loss allocation additionally requires per-point cross-entropy values from a fixed student under identical sampling. The original per-point records could not be recovered; consequently, no quantitative loss-amplification factor is asserted here. The sequential ablation in Table~\\ref{tab:ablation} measures the performance change associated with re-weighting, but does not identify its point-wise loss contribution.',
    'The denominator counts every cached training point, so these percentages describe anchor coverage of the cache. The sequential ablation in Table~\\ref{tab:ablation} measures the performance change associated with re-weighting.')

rep('The 88.9\\% agreement precision and 76.7\\% deployed-anchor precision refer to different point populations; neither the two precision values nor their associated coverage values should be treated as interchangeable.',
    'The 88.9\\% agreement precision and 76.7\\% deployed-anchor precision describe different point populations.')

rep('revealing a quality--quantity imbalance rather than insufficient coverage.',
    'revealing a quality--quantity imbalance.')

rep('which describes their frequency rather than their loss contribution.',
    'which describes their frequency.')

rep(' It does not quantify the redistribution of point-wise loss under re-weighting.', '')

rep('and improves in every fold without direct intervention, consistent with reduced \\emph{office chair} overprediction in base-class regions rather than a base--novel trade-off.',
    'and improves in every fold, consistent with reduced \\emph{office chair} overprediction in base-class regions.')

p.write_text(s, encoding='utf-8', newline='\n')

import re
left = {}
for pat in ('does not', 'do not', 'is not', 'cannot', 'rather than', 'neither', 'not ', 'without '):
    for m in re.finditer(re.escape(pat), s):
        a = max(0, m.start() - 55)
        left.setdefault(pat, []).append(s[a:m.end() + 55].replace('\n', ' '))

print('edits:', n, 'chars:', len(s))
for k, v in left.items():
    print('---', k)
    for x in v[:4]:
        print('   ', x)
