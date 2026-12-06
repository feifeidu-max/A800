"""Compose Fig. 3 from the twelve archived, post-evaluation point-cloud views."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image, ImageChops


W, H = 505, 237
INK = '#253541'
MUTED = '#526571'
ACCENT = '#146D66'
RULE = '#CAD2D5'
LIGHT = '#DFE4E5'
mpl.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'pdf.compression': 9,
                     'svg.fonttype': 'none', 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def build(archive, out):
    record = json.loads((archive / 'case_selection.json').read_text(encoding='utf-8'))
    rows = record['cases']
    assert [c['target_class'] for c in rows] == ['whiteboard', 'sink', 'office chair']
    assert all((c['shot'], c['registration'], c['query_seed']) == (5, 1, 20261106) for c in rows)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / ('qualitative_comparison.' + ext) for ext in ('pdf', 'png')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Use a new output location')
    fig = plt.figure(figsize=(W / 72, H / 72))
    tx = fig.transFigure

    def txt(x, y, value, size, *, color=INK, weight='normal', ha='left'):
        fig.text(x / W, 1 - y / H, value, ha=ha, va='center', fontsize=size, color=color,
                 fontweight=weight, zorder=4, transform=tx)

    def line(x1, x2, y, color=RULE, width=.48):
        fig.add_artist(Line2D([x1 / W, x2 / W], [1-y/H]*2, transform=tx,
                              color=color, linewidth=width, solid_capstyle='butt', zorder=3))

    def swatch(x, y, size, color):
        fig.add_artist(Rectangle((x/W, 1-(y+size/2)/H), size/W, size/H, transform=tx,
                                 facecolor=color, edgecolor='none', zorder=4))

    left, right = 70, W - 2
    span = (right - left) / 4
    centers = [left + span*(j+.5) for j in range(4)]
    txt(2, 8, 'Case / labels', 8.3, weight='bold')
    for x, name in zip(centers, ['RGB input', 'Ground truth', 'HOP3D source', 'HOP3D + readout']):
        ours = name.endswith('readout')
        txt(x, 8, name, 8.5, color=ACCENT if ours else INK, weight='bold', ha='center')
    line(2, left + 3*span - 2, 16)
    line(left + 3*span + 2, right, 16, color=ACCENT, width=.9)

    for i, c in enumerate(rows):
        rid = c['panel_id']
        ytop = 18 + i * 69.1
        if i:
            line(2, right, ytop - 1, color=LIGHT, width=.4)
        ds = {'scpp': 'ScanNet++', 'sc200': 'ScanNet200'}[c['dataset']]
        target, comparison = c['displayed_classes']
        txt(2, ytop+11.0, f'({rid})  {ds}', 7.25, color=MUTED)
        swatch(2, ytop+28, 5.9, c['class_colors'][target])
        txt(11, ytop+28, target.capitalize(), 8.4, weight='bold')
        swatch(2, ytop+41, 5.9, c['class_colors'][comparison])
        txt(11, ytop+41, comparison.capitalize(), 7.4)

        images = []
        for suffix in ('rgb', 'gt', 'source', 'raw'):
            fname = f"{rid}_{c['scene']}_{suffix}.png"
            with Image.open(archive / 'panels' / fname) as im:
                images.append(im.convert('RGB'))
        assert len(set(im.size for im in images)) == 1
        # The shared display trim removes only outer pure white pixels; all views retain the same scale.
        boxes = [ImageChops.difference(im, Image.new('RGB', im.size, 'white')).getbbox() for im in images]
        iw, ih = images[0].size
        x0 = max(0, min(b[0] for b in boxes) - 5)
        x1 = min(iw, max(b[2] for b in boxes) + 5)
        crop = (x0, 0, x1, ih)
        scale = min((span-4)/(x1-x0), 57.5/ih)
        ww, hh = (x1-x0)*scale, ih*scale
        ymid = ytop+29.5
        for cx, im in zip(centers, images):
            ax = fig.add_axes([(cx-ww/2)/W, 1-(ymid+hh/2)/H, ww/W, hh/H], zorder=1)
            ax.imshow(im.crop(crop), interpolation='none', aspect='equal')
            ax.set_axis_off()

        counts = c['roi_counts_full_raw_points']
        for j, name in ((2, 'target_source'), (3, 'target_raw')):
            txt(centers[j], ytop+62.8, f"{100*counts[name]['iou']:.2f}", 8.2,
                color=ACCENT if j == 3 else INK, weight='bold' if j==3 else 'normal', ha='center')

    line(2, right, 225, color=RULE)
    swatch(2, 232, 5.9, record['other_and_ignored'])
    txt(11, 232, 'Other / ignored', 7.0, color=MUTED)
    txt(right, 232, 'Values beneath predictions: target-class IoU in the crop (%)', 7.0,
        color=MUTED, ha='right')
    fig.savefig(paths[0], format='pdf', metadata={'Title':'Point-cloud segmentation on three indoor crops',
                'Subject':'Matched five-shot HOP3D source and support-guided readout predictions'})
    fig.savefig(paths[1], format='png', dpi=228)
    plt.close(fig)
    for path in paths:
        print(f'{path.name}: {path.stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build(args.archive, args.out)
