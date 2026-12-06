"""Run with system Python; optional positional argument: archived result_plot_data.json.
Outputs are created beside this file. Existing outputs are never replaced.
"""
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

OUT = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parents[2] / '图表加强_v2' / 'result_plot_data.json'
rows = ['sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5']
sources = ['HOP3D', 'Dual teacher']
with src.open(encoding='utf-8-sig') as f:
    prefix = ''.join(next(f) for _ in range(108)).rstrip().removesuffix(',')
    data = json.loads(prefix + '}')['statistics']
assert list(data) == rows
for row in rows:
    for source in sources:
        r = data[row][source]
        assert len(r['values']) == 5 and math.isclose(statistics.mean(r['values']), r['mean'], abs_tol=1e-12)
        assert all(-1 <= v <= 6 for v in r['values'])

with tempfile.TemporaryDirectory(dir=OUT) as cache:
    os.environ['MPLCONFIGDIR'] = cache
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'font.family': 'Arial'})
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    ink, gray, teal = '#253541', '#54636C', '#146D66'
    W, H = 505, 128
    fig = plt.figure(figsize=(W/72, H/72), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    def text(x, y, s, size=8, align='left', bold=False, color=ink):
        fp = FontProperties(fname=str(fonts / ('arialbd.ttf' if bold else 'arial.ttf')), size=size)
        ax.text(x, y, s, ha=align, va='center', color=color, fontproperties=fp)
    def line(x1,y1,x2,y2,c,w):
        ax.plot([x1,x2],[y1,y2],color=c,lw=w,solid_capstyle='butt',zorder=0)
    centers = [30, 47, 70, 87]
    text(3, 9, 'Dataset', bold=True)
    text(61, 9, 'Setting', bold=True)
    text(3, 38.5, 'ScanNet200')
    text(3, 78.5, 'ScanNet++')
    for i, y in enumerate(centers):
        text(61, y, ('1-shot','5-shot')[i%2], color=gray)
    line(3,18,501,18,'#A3ACB0',0.45)
    line(3,58.5,501,58.5,'#D6DCDD',0.4)
    for source, start, end, mean_x in zip(sources,[100,306],[250,456],[288,501]):
        def pos(v): return start + (v+1)*(end-start)/7
        text((start+end)/2, 9, source, size=9, align='center', bold=True)
        text(mean_x, 9, 'Mean', align='right', bold=True)
        line(pos(0),21,pos(0),99,'#ABB5B8',0.5)
        for row,y in zip(rows,centers):
            record = data[row][source]
            xs = sorted(pos(v) for v in record['values'])
            line(xs[0], y, xs[-1], y, '#A9BABB', 0.45)
            placed = []
            # Displace vertically only when circles would otherwise touch.
            for x in xs:
                choices = [0] + [s*j/4 for j in range(1,32) for s in (-1,1)]
                dy = next(d for d in choices if all(math.hypot(x-a,d-b)>=4.5 for a,b in placed))
                placed.append((x,dy))
                ax.plot(x,y+dy,'o',ms=3.6,mec=teal,mew=0,mfc=teal)
            text(mean_x, y, f"{record['mean']:+.3f}", align='right')
        line(start,99,end,99,'#839095',0.5)
        for tick in [-1,0,2,4,6]:
            x = pos(tick)
            line(x,99,x,102,'#839095',0.5)
            text(x,108,str(tick).replace('-',chr(8722)),7.5,'center',color=gray)
    text(278,121,'Paired HM gain (percentage points)',8,'center')
    for fmt in ('pdf','png'):
        with (OUT / ('registration_gains.'+fmt)).open('xb') as target:
            fig.savefig(target,format=fmt,dpi=240,facecolor='white')
    plt.close(fig)
