"""Build citation-aware result tables and full-precision paired-gain plots."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = a.work / '实验记录'
    dual_path = report / '20261109_raw_four_settings/summary_four_settings_attempt1.json'
    old_path = report / '20261108_five_registrations/summary_attempt1/summary.json'
    hop_path = report / '20261123_hop3d_transfer/final_results_a1/reports/final_summary_a1/summary.json'
    pair_path = report / '20261123_hop3d_transfer/双源模型配对结果_20261125.json'
    dual, old, hop, pairs = map(load, [dual_path, old_path, hop_path, pair_path])
    settings = ['sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5']
    values, stats = {}, {}
    for key in settings:
        hr = next(v for v in hop['settings'] if v['setting'] == key)
        h = np.array([float(v['delta']['hm']['rng_mean']) for v in hr['registrations']])
        if key == 'sc200_k5':
            d = np.array([old['per_registration_means'][str(r)]['linear']['hm'] -
                          old['per_registration_means'][str(r)]['source']['hm'] for r in range(1, 6)])
        else:
            d = np.array([dual['settings'][key]['rows'][str(r)]['delta']['hm'] for r in range(1, 6)])
        row = next(r for r in pairs['rows'] if r['setting'] == key)
        assert len(h) == len(d) == 5
        assert abs(h.mean() - row['hop3d']['delta']['hm']) < 1e-10
        assert abs(d.mean() - row['dualteacher']['delta']['hm']) < 1e-10
        values[key] = {'HOP3D': h, 'Dual teacher': d}
        stats[key] = {k: {'values': v.tolist(), 'mean': float(v.mean()),
                         'sample_sd': float(v.std(ddof=1)), 'positive': int((v > 0).sum())}
                      for k, v in values[key].items()}

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7,
                         'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.labelsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 6.5})
    fig, axes = plt.subplots(1, 2, figsize=(7, 1.87), sharey=True)
    fig.subplots_adjust(left=.072, right=.986, top=.79, bottom=.26, wspace=.13)
    colors = {'Dual teacher': '#427AA1', 'HOP3D': '#13877B'}
    offsets = np.array([-.055, -.025, .005, .035, .065])
    for ax, ds, title in zip(axes, ['sc200', 'scpp'], ['(a) ScanNet200', '(b) ScanNet++']):
        for shot, center in [(1, 0), (5, 1)]:
            for model, dx in [('Dual teacher', -.14), ('HOP3D', .14)]:
                v = values[f'{ds}_k{shot}'][model]
                x = center + dx
                ax.scatter(x + offsets, v, s=12, marker='o', color=colors[model],
                           alpha=.60, edgecolors='white', linewidths=.3, zorder=3)
                ax.plot([x - .095, x + .095], [v.mean()] * 2,
                        color=colors[model], lw=1.8, zorder=4)
                y = max(float(v.max()), float(v.mean())) + .26
                ax.text(x, y, f'+{v.mean():.3f}', ha='center', va='bottom',
                        fontsize=6.5, color=colors[model], fontweight='bold')
        ax.axhline(0, color='#545B62', lw=.6, ls=(0, (3, 2)))
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(-.8, 6.45)
        ax.set_xticks([0, 1], ['1-shot', '5-shot'])
        ax.set_yticks([0, 2, 4, 6])
        ax.grid(axis='y', color='#E6E9EA', lw=.4, zorder=0)
        ax.set_title(title, loc='left', fontsize=7.5, fontweight='bold', pad=5)
        ax.spines[['top', 'right', 'bottom']].set_visible(False)
        ax.spines['left'].set_color('#B3BAC0')
        ax.tick_params(axis='both', length=0, pad=3)
    axes[0].set_ylabel('Paired gain in HM (pp)', labelpad=4)
    handles = [plt.Line2D([], [], color=colors[k], marker='o', markersize=3,
                          lw=1.3, label=k) for k in colors]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.57, 1.02),
               ncols=2, frameon=False, fontsize=6.8, handlelength=1.6, columnspacing=1.7)
    fig.savefig(a.out / 'paired_gains.pdf', metadata={'Title': 'Paired readout gains across support registrations'})
    fig.savefig(a.out / 'paired_gains.png', dpi=300)
    fig.savefig(a.out / 'paired_gains.svg')
    plt.close(fig)

    # A native TikZ rendering uses the same coordinates and unrounded observations.
    t = [r'\begin{tikzpicture}[x=1pt,y=1pt, every node/.style={font=\sffamily\fontsize{7}{8}\selectfont}]',
         r'\path[use as bounding box] (0,0) rectangle (504,135);',
         r'\definecolor{gainDT}{HTML}{427AA1}\definecolor{gainHOP}{HTML}{13877B}',
         r'\node[anchor=west,font=\sffamily\fontsize{7}{8}\selectfont] at (186,130) {\textcolor{gainDT}{\rule{10pt}{1.5pt}} Dual teacher\quad\textcolor{gainHOP}{\rule{10pt}{1.5pt}} HOP3D};',
         r'\node[rotate=90,font=\sffamily\fontsize{7}{8}\selectfont] at (8,73) {Paired gain in HM (pp)};']
    xpanels = [36, 279]
    for x0, ds, title in zip(xpanels, ['sc200', 'scpp'], ['(a) ScanNet200', '(b) ScanNet++']):
        width, y0, height = 211, 25, 86
        ys = lambda v: y0 + (v + .8) / 7.25 * height
        t.append(f'\\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{7.5}}{{9}}\\selectfont] at ({x0},119) {{{title}}};')
        for val in [0, 2, 4, 6]:
            y = ys(val)
            t.append(f'\\draw[gray!18,line width=.35pt] ({x0},{y:.4f}) -- ({x0+width},{y:.4f});')
            if ds == 'sc200':
                t.append(f'\\node[anchor=east,font=\\sffamily\\fontsize{{6.5}}{{8}}\\selectfont] at ({x0-5},{y:.4f}) {{{val}}};')
        t.append(f'\\draw[gray!65,dashed,line width=.5pt] ({x0},{ys(0):.4f}) -- ({x0+width},{ys(0):.4f});')
        for shot, group in [(1, 0), (5, 1)]:
            cx = x0 + width * (.25 if group == 0 else .75)
            t.append(f'\\node[anchor=north] at ({cx},16) {{{shot}-shot}};')
            for model, dx, name in [('Dual teacher', -17, 'gainDT'), ('HOP3D', 17, 'gainHOP')]:
                v = values[f'{ds}_k{shot}'][model]
                x = cx + dx
                for j, value in enumerate(v):
                    xx = x + (j - 2) * 2.5
                    t.append(f'\\fill[{name}!70] ({xx:.4f},{ys(float(value)):.4f}) circle[radius=1.65pt];')
                t.append(f'\\draw[{name},line width=1.6pt] ({x-8},{ys(float(v.mean())):.4f}) -- ({x+8},{ys(float(v.mean())):.4f});')
                t.append(f'\\node[anchor=south,text={name},font=\\sffamily\\bfseries\\fontsize{{6.5}}{{8}}\\selectfont] at ({x},{ys(float(v.max()))+3:.4f}) {{+{v.mean():.3f}}};')
    t.append(r'\end{tikzpicture}')
    (a.out / 'paired_gains.tikz').write_text('\n'.join(t) + '\n', encoding='utf-8')

    # Published comparison rows are transcribed from the supplied prior paper and
    # checked against HOP3D's public benchmark table. No missing entry is inferred.
    pub = {
        5: [
            ('Fully supervised', [68.70,39.32,45.51,50.02,65.45,37.24,48.53,47.47]),
            (r'PIFS~\cite{pifs}', [28.78,3.82,9.07,6.71,39.98,5.74,19.44,10.03]),
            (r'AttMPTI~\cite{attmpti}', [37.13,4.99,11.76,8.79,55.89,4.19,24.87,7.78]),
            (r'COSeg~\cite{coseg}', [57.67,5.21,16.25,9.54,59.34,6.96,27.91,12.45]),
            (r'GW~\cite{gw}', [59.28,8.30,19.03,14.55,51.35,11.03,27.16,18.15]),
            (r'GFS-VL~\cite{gfsvl}', [67.57,31.67,39.23,43.12,60.05,21.66,37.02,31.82]),
            (r'HOP3D~\cite{hop3d}', [67.36,34.38,41.32,45.52,62.40,23.70,39.18,34.34])],
        1: [
            ('Fully supervised', [68.70,39.32,45.51,50.02,65.45,37.24,48.53,47.47]),
            (r'PIFS~\cite{pifs}', [17.84,2.87,6.02,4.88,36.66,4.95,17.63,8.71]),
            (r'AttMPTI~\cite{attmpti}', [54.84,3.28,14.14,6.17,53.16,3.55,23.40,6.66]),
            (r'COSeg~\cite{coseg}', [47.03,4.03,13.09,7.42,58.49,6.24,27.14,11.26]),
            (r'GW~\cite{gw}', [55.23,6.47,16.74,11.56,46.71,6.63,22.66,11.59]),
            (r'GFS-VL~\cite{gfsvl}', [68.48,29.18,37.45,40.92,61.39,19.42,36.21,29.47]),
            (r'HOP3D~\cite{hop3d}', [68.45,31.80,39.52,43.42,61.72,19.23,36.23,29.32])]
    }
    lines = [r'\begin{table*}[t]', r'\centering\small',
             r'\caption{Comparison on the generalized few-shot benchmarks. B, N, and A are base, novel, and all-class mean IoU (\%); HM is the joint metric. The upper block of each panel contains reported benchmark values~\cite{gfsvl,hop3d}; fully supervised results are an unranked reference. The lower block is our five-registration, two-inference-seed evaluation. Shading denotes the support-guided readout, and bold marks column maxima excluding full supervision.}',
             r'\label{tab:main}', r'\setlength{\tabcolsep}{6pt}',
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}', r'\toprule']
    table_data = {}
    for panel, shot in [('a', 5), ('b', 1)]:
        rows = pub[shot][:]
        for label, source_name, branch in [('HOP3D (reeval.)', 'hop3d', 'source'),
                                            ('HOP3D + readout', 'hop3d', 'readout'),
                                            ('Dual teacher (reeval.)', 'dualteacher', 'source'),
                                            ('Dual teacher + readout', 'dualteacher', 'raw')]:
            numeric = []
            for ds in ['sc200', 'scpp']:
                setting = next(r for r in pairs['rows'] if r['setting'] == f'{ds}_k{shot}')
                m = setting[source_name][branch]
                numeric.extend(m[k] for k in ['base_iou', 'novel_iou', 'miou', 'hm'])
            rows.append((label, numeric))
        maximum = np.asarray([v for _, v in rows[1:]]).max(axis=0)
        lines.extend([f'\\multicolumn{{9}}{{c}}{{\\textbf{{({panel}) {shot}-shot}}}} \\\\',
                      r'\midrule',
                      r'Method & \multicolumn{4}{c}{ScanNet200} & \multicolumn{4}{c}{ScanNet++} \\',
                      r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
                      r' & B & N & A & HM & B & N & A & HM \\', r'\midrule'])
        for idx, (label, numbers) in enumerate(rows):
            if idx == 1:
                lines.append(r'\midrule')
            if idx == len(pub[shot]):
                lines.extend([r'\midrule',r'\multicolumn{9}{l}{\emph{Our paired evaluation}} \\'])
            prefix = r'\rowcolor{readoutrow}' if '+ readout' in label else ''
            formatted = []
            for j, val in enumerate(numbers):
                vv = f'{val:.2f}'
                if idx != 0 and abs(val - maximum[j]) < 1e-9:
                    vv = r'\textbf{' + vv + '}'
                formatted.append(vv)
            lines.append(prefix + label + ' & ' + ' & '.join(formatted) + r' \\')
        lines.append(r'\midrule' if shot == 5 else r'\bottomrule')
        table_data[str(shot)] = [{'method': k, 'values': v} for k, v in rows]
    lines.extend([r'\end{tabular*}',
                  r'\end{table*}'])
    (a.out / 'main_results.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    receipt = {'schema': 1, 'statistics': stats, 'main_table': table_data,
               'sources': [{'path': str(q.resolve()), 'sha256': hashlib.sha256(q.read_bytes()).hexdigest()}
                           for q in [dual_path, old_path, hop_path, pair_path]],
               'plot_note': 'Dots are registration-level deltas after averaging both RNGs. Lines are means; no inferential interval is drawn.'}
    (a.out / 'result_plot_data.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'statistics': stats, 'files': ['paired_gains.pdf','paired_gains.png','paired_gains.tikz','main_results.tex']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
