"""Add the quick CPU support-side component analysis from sealed selections."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1]
DATA = WORK / '恢复/20261127_support_oof_summary_v1/support_oof_summary.json'
raw = DATA.read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'd61916d23917e24ed0c01bb7958587bf94b7443c5c3f48a7aaf1073a4c558338'
report = json.loads(raw)
assert report['gpu_launched'] is False and report['is_query_hm'] is False
settings = ['sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5']
variants = [
    ('source', 'Frozen source', ['--'] * 4),
    ('uniform_fit', 'Uniform fitting', [r'$\times$', r'$\times$', r'$\checkmark$', r'$\checkmark$']),
    ('class_fit', 'Class-balanced fitting', [r'$\checkmark$', r'$\times$', r'$\checkmark$', r'$\checkmark$']),
    ('no_temperature', 'Without temperature', [r'$\checkmark$', r'$\checkmark$', r'$\times$', r'$\checkmark$']),
    ('no_source_fusion', 'Without source fusion', [r'$\checkmark$', r'$\checkmark$', r'$\checkmark$', r'$\times$']),
    ('full', r'\textbf{Full readout}', [r'$\checkmark$'] * 4),
]
means = {}
for variant, _, _ in variants:
    means[variant] = []
    for setting in settings:
        rows = [report['per_registration'][f'{setting}_r{r}']['rows'][variant] for r in range(1, 6)]
        assert all(v['selected_nll'] >= 0 for v in rows)
        if variant == 'no_temperature':
            assert all(v['temperature'] == 1 for v in rows)
        if variant == 'no_source_fusion':
            assert all(v['alpha'] == 1 for v in rows)
        means[variant].append(statistics.mean(v['selected_nll'] for v in rows))
lines = [
    r'\subsection{CPU Support-Side Component Analysis}',
    r'Table~\ref{tab:ablation} isolates the fitting weights, temperature calibration, and source fusion using the support-side selection objective. Every row uses the same folds and class--scene loss weights, with its regularization and permitted fusion weight selected anew. Entries average five support registrations of the HOP3D source. Temperature calibration makes the support scores usable in the mixture: the full readout lowers NLL in all four settings, whereas the uncalibrated selector retains the source endpoint in all ScanNet200 registrations. In five-shot support, balanced fitting lowers NLL from 0.908 to 0.862 on ScanNet200 and from 1.011 to 0.932 on ScanNet++. Source fusion further reduces the five-shot loss relative to pure readout, from 1.065 to 0.862 and from 0.967 to 0.932. This table reports the selected support objective; Table~\ref{tab:main} reports full-scene query HM.',
    '', r'\begin{table*}[t]', r'\centering\small',
    r'\caption{CPU-only support-side component ablation. Entries are weighted out-of-fold NLL ($\downarrow$), averaged over five registrations. Class and Scene indicate balancing in ridge fitting; validation loss weights remain fixed for every row. Temp. and Fusion indicate temperature calibration and source-probability fusion. One-shot uses within-scene point folds and five-shot uses physical-scene holdouts. The same out-of-fold scores are used to select hyperparameters and report this support objective.}',
    r'\label{tab:ablation}', r'\setlength{\tabcolsep}{4pt}',
    r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccrrrr@{}}', r'\toprule',
    r' & \multicolumn{4}{c}{Components} & \multicolumn{2}{c}{ScanNet200} & \multicolumn{2}{c}{ScanNet++} \\',
    r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
    r'Variant & Class & Scene & Temp. & Fusion & 1-shot & 5-shot & 1-shot & 5-shot \\', r'\midrule',
]
for key, label, toggles in variants:
    prefix = r'\rowcolor{readoutrow}' if key == 'full' else ''
    lines.append(prefix + label + ' & ' + ' & '.join(toggles + [f'{x:.3f}' for x in means[key]]) + r' \\')
lines.extend([r'\bottomrule', r'\end{tabular*}', r'\end{table*}', ''])
section = '\n'.join(lines)
source = (ROOT / 'main.tex').read_text(encoding='utf-8')
assert hashlib.sha256(source.encode()).hexdigest() == '47f06a93a307234d0a780359d9176c0d7d3a5d7a3e64a05b99db6b595cfd3efd'
anchor = r'\subsection{Qualitative Scene Understanding}'
assert source.count(anchor) == 1
merged = source.replace(anchor, section + '\n' + anchor)
for name, content in [('support_ablation_section.tex', section), ('main_cpu_ablation_a1.tex', merged)]:
    with (ROOT / name).open('x', encoding='utf-8', newline='\n') as f:
        f.write(content)
receipt = {'metric': report['metric'], 'source_sha256': hashlib.sha256(raw).hexdigest(),
           'means': means, 'gpu_launched': False, 'query_gt_read': False,
           'new_manuscript_sha256': hashlib.sha256(merged.encode()).hexdigest(),
           'change_scope': 'Add support-side ablation Table II and its paragraph; retain all query results and figures.'}
with (ROOT / 'verification/support_ablation_assembly_a1.json').open('x', encoding='utf-8') as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2)
print(json.dumps(receipt, ensure_ascii=False, indent=2))
