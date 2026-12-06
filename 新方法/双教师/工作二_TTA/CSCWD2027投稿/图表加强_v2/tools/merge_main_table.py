"""Merge both shot settings into one benchmark comparison grid."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'main.tex'
report = json.loads((ROOT / 'result_plot_data.json').read_text(encoding='utf-8'))
rows = {int(k): v for k, v in report['main_table'].items()}
assert [v['method'] for v in rows[1]] == [v['method'] for v in rows[5]]
combined = []
for a, b in zip(rows[1], rows[5]):
    assert len(a['values']) == len(b['values']) == 8
    numeric = a['values'][:4] + b['values'][:4] + a['values'][4:] + b['values'][4:]
    combined.append((a['method'], numeric))
maxima = [max(v[j] for _, v in combined[1:]) for j in range(16)]
lines = [r'\begin{table*}[t]', r'\centering',
         r'\caption{Unified benchmark comparison for both datasets and shot settings. B, N, and A are base, novel, and all-class mean IoU (\%); HM measures joint recognition. Reported benchmark values~\cite{gfsvl,hop3d} appear above our five-registration, two-inference-seed evaluation. Fully supervised results are an unranked reference. Shading denotes the support-guided readout; bold marks column maxima excluding full supervision.}',
         r'\label{tab:main}', r'\fontsize{7.5}{9}\selectfont',
         r'\setlength{\tabcolsep}{1.8pt}', r'\renewcommand{\arraystretch}{1.12}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrrrrrr@{}}',
         r'\toprule',
         r' & \multicolumn{8}{c}{\textbf{ScanNet200}} & \multicolumn{8}{c}{\textbf{ScanNet++}} \\',
         r'\cmidrule(lr){2-9}\cmidrule(lr){10-17}',
         r'Method & \multicolumn{4}{c}{1-shot} & \multicolumn{4}{c}{5-shot} & \multicolumn{4}{c}{1-shot} & \multicolumn{4}{c}{5-shot} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}',
         r' & B & N & A & HM & B & N & A & HM & B & N & A & HM & B & N & A & HM \\',
         r'\midrule']
for idx, (method, metrics) in enumerate(combined):
    if idx == 1:
        lines.append(r'\midrule')
    if idx == 7:
        lines.extend([r'\midrule',r'\multicolumn{17}{l}{\emph{Our paired evaluation}} \\'])
    values = []
    for j, val in enumerate(metrics):
        formatted = f'{val:.2f}'
        if idx and abs(val - maxima[j]) < 1e-9:
            formatted = r'\textbf{' + formatted + '}'
        values.append(formatted)
    prefix = r'\rowcolor{readoutrow}' if '+ readout' in method else ''
    lines.append(prefix + method + ' & ' + ' & '.join(values) + r' \\')
lines.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table*}'])
table = '\n'.join(lines)
current = source.read_text(encoding='utf-8')
match = re.search(r'\\begin\{table\*\}.*?\\label\{tab:main\}.*?\\end\{table\*\}', current, re.S)
assert match and len(re.findall(r'\\label\{tab:main\}', current)) == 1
new = current[:match.start()] + table + current[match.end():]
# The source text, all figures, and every other table stay byte-equivalent.
assert new[:match.start()] == current[:match.start()]
assert new.endswith(current[match.end():])
assert table.count(r'\rowcolor{readoutrow}') == 2
assert table.count('Method &') == 1
assert len(combined) == 11
for filename, content in [('main_results_merged.tex',table+'\n'),('main_table_merged_a1.tex',new)]:
    dest = ROOT / filename
    with dest.open('x',encoding='utf-8',newline='\n') as f:
        f.write(content)
receipt = {
    'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'output_sha256':hashlib.sha256(new.encode()).hexdigest(),
    'change_scope':'Replace only Table I; no changes to narrative, figures, metrics, or layout settings.',
    'rows':len(combined),'metric_columns':16,'method_headers':1,
    'column_order':['ScanNet200 1-shot','ScanNet200 5-shot','ScanNet++ 1-shot','ScanNet++ 5-shot'],
    'metrics_per_setting':['B','N','A','HM'],'numeric_values_preserved':True,
}
with (ROOT/'verification/table_merge_a1.json').open('x',encoding='utf-8') as f:
    json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
