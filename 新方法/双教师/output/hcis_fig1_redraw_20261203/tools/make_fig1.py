"""Draw the HCIS overview as editable SVG and emit its FigGenie spec."""
import json
from html import escape
from pathlib import Path
from random import Random

OUT = Path(__file__).resolve().parents[1]
W, H = 392, 222
INK, SUB, LINE = '#183047', '#42576B', '#7E93A7'
BLUE, WARM, MINT = '#EFF5FA', '#FCF6ED', '#EEF7F3'
WHITE, PAPER = '#FFFFFF', '#FDFEFF'
ACCENT, ACCENT_PALE = '#A94F28', '#FAEADB'
TEAL, TEAL_PALE = '#235F55', '#DEEDE8'
GRID, GRID_INK, GRID_LIGHT = '#AFCFE7', '#577C99', '#EAF3F9'
CLOUD_POINTS = {'Wall': '#387FAD', 'Floor': '#8174AE', 'Table': '#BE702C', 'Chair': '#2D876D'}
BODY, HEADING, TITLE = 6.2, 7.0, 8.3

parts = []
containers, nodes, edges, steps = [], [], [], []


def fmt(value):
    if isinstance(value, (float, int)):
        return f'{value:.3f}'.rstrip('0').rstrip('.')
    return escape(str(value), quote=True)


def attrs(**kw):
    return ' '.join(f'{key.replace("_", "-")}="{fmt(value)}"' for key, value in kw.items()
                    if value is not None)


def tag(name, **kw):
    parts.append(f'<{name} {attrs(**kw)}/>')


def group(**kw):
    parts.append(f'<g {attrs(**kw)}>')


def end():
    parts.append('</g>')


def rect(x, y, w, h, fill, stroke=None, sw=.55, r=0):
    tag('rect', x=x, y=y, width=w, height=h, fill=fill, stroke=stroke,
        stroke_width=sw if stroke else None, rx=r or None)


def dot(x, y, r, fill, stroke=None, sw=.50):
    tag('circle', cx=x, cy=y, r=r, fill=fill, stroke=stroke,
        stroke_width=sw if stroke else None)


def path(d, stroke=INK, sw=.55, head=None, dash=None, fill='none'):
    tag('path', d=d, stroke=stroke, stroke_width=sw if stroke else None, fill=fill,
        stroke_linejoin='round', stroke_linecap='round', stroke_dasharray=dash,
        marker_end=f'url(#{head})' if head else None)


def text(x, y, value, size=BODY, bold=False, fill=INK, anchor='start', italic=False):
    props = attrs(x=x, y=y, font_size=size, font_weight=700 if bold else None,
                  font_style='italic' if italic else None, fill=fill, text_anchor=anchor)
    parts.append(f'<text {props}>{escape(value)}</text>')


def center(x, y, value, size=BODY, bold=False, fill=INK):
    text(x, y, value, size, bold, fill, 'middle')


def math_label(x, y, source):
    tag('g', data_symbol='tex', data_tex=source, data_x=x, data_y=y,
        data_size=BODY, data_anchor='middle', data_fill=INK)


def edge(eid, src, dst, d, *, step=None, label=None, at=None, sub=False, dashed=False,
         start_side='auto', end_side='auto'):
    kind = 'feedback' if dashed else 'data'
    info = {'id': eid, 'from': src, 'to': dst, 'kind': kind,
            'style': 'dashed' if dashed else 'solid', 'weight': 'normal' if sub else 'main',
            'from_side': start_side, 'to_side': end_side}
    if label:
        info['label'] = label
    if step:
        info['step'] = step
    edges.append(info)
    group(id=f'e:{eid}', data_kind='edge', data_from=src, data_to=dst,
          data_edge_kind=kind, data_step=step)
    path(d, LINE if sub else INK, .62 if sub else .96, 'secondary' if sub else 'arrow',
         dash='3.0 2.1' if dashed else None)
    if label and at:
        text(*at, label, bold=dashed, fill=SUB if sub else INK)
    end()


def badge(n, edge_id, x, y, note):
    steps.append({'n': n, 'attached_to': edge_id, 'text': note})
    group(id=f's:{n}', data_kind='step', data_attached_to=edge_id, data_symbol='badge')
    dot(x, y, 4.55, INK, WHITE, .55)
    center(x, y + 2.18, str(n), bold=True, fill=WHITE)
    end()


def lane(id_, x, w, label, sub, fill, role, mark):
    containers.append({'id': id_, 'label': label, 'role': role, 'kind': 'solid',
                       'title_position': 'top-left', 'order': len(containers)})
    group(id=f'c:{id_}', data_kind='container', data_role=role)
    rect(x, 3, w, 204, fill, LINE, .65, 5)
    text(x + 6, 12.65, label, TITLE, True)
    text(x + 6, 21.2, sub, fill=mark)
    if id_ == 'edge':
        group(data_symbol='site-replicas')
        rect(126, 26, 115, 172, '#F4E8D8', '#BAAA96', .55, 4)
        rect(123, 29, 115, 172, '#F8EEE0', '#BAAA96', .55, 4)
        rect(120, 32, 115, 171, '#FFFBF6', '#9D8C7A', .6, 4)
        text(125, 41.05, 'Site k  (k = 1, …, M)', HEADING, True)
        rect(197, 35.1, 32.4, 8.5, '#EBF1F8', '#B7C9D8', .45, 2)
        center(213.2, 41.48, '×M sites', bold=True)
        end()
    end()


def card(id_, parent, box, title, role='novel', kind='module', band=None, tint=None,
         split=False, note=None):
    x, y, w, h = box
    spec = {'id': id_, 'parent': parent, 'label': title, 'role': role, 'kind': kind,
            'order': len(nodes)}
    if note:
        spec['note'] = note
    if band == 'accent':
        spec['emphasis'] = 'accent'
    nodes.append(spec)
    group(id=f'n:{id_}', data_kind='node', data_role=role, data_parent=parent,
          data_emphasis='accent' if band == 'accent' else None)
    border = ACCENT if band == 'accent' else (TEAL if band == 'teal' else LINE)
    rect(x, y, w, h, tint or PAPER, border, .64 if band else .56, 3)
    if band:
        bar = ACCENT if band == 'accent' else TEAL_PALE
        path(f'M{x} {y+11.8} V{y+3} Q{x} {y} {x+3} {y} H{x+w-3} Q{x+w} {y} {x+w} {y+3} V{y+11.8} Z',
             stroke=None, fill=bar)
    color = WHITE if band == 'accent' else (TEAL if band == 'teal' else INK)
    if split:
        text(x + 4.2, y + 8.45, title, HEADING, True, color)
    else:
        center(x + w / 2, y + 8.45, title, HEADING, True, color)


def matrix(x, y, w, h, c, r, *, style='dense', thin=False):
    dx, dy = w / c, h / r
    group(data_symbol=f'matrix-{style}')
    rect(x, y, w, h, GRID_LIGHT)
    for j in range(r):
        for i in range(c):
            fill = GRID_LIGHT
            if style == 'upper':
                if i >= j:
                    fill = ['#DDECF6', '#B4D4EA', '#8DBAD9'][(2*i+j) % 3]
            elif style == 'flat':
                fill = ['#D8EAF6', '#DDEDF8', '#C2DBED'][(2*i+j) % 3]
            else:
                fill = ['#DAEAF5', '#BBDAED', '#9FC7E3', '#D4E7F3'][(3*i+2*j+j*i) % 4]
            if fill != GRID_LIGHT:
                rect(x + i*dx, y + j*dy, dx, dy, fill)
    weight = .33 if thin else .4
    for i in range(1, c):
        path(f'M{fmt(x + i*dx)} {y} v{h}', GRID_INK, weight)
    for j in range(1, r):
        path(f'M{x} {fmt(y + j*dy)} h{w}', GRID_INK, weight)
    rect(x, y, w, h, 'none', GRID_INK, .46)
    end()


def network(cx, cy, fill):
    group(data_symbol='teacher-net')
    columns = [[(cx-9, cy-3.7), (cx-9, cy+3.7)],
               [(cx, cy-5.3), (cx, cy), (cx, cy+5.3)],
               [(cx+9, cy-3.7), (cx+9, cy+3.7)]]
    for source, target in zip(columns, columns[1:]):
        for (x0, y0) in source:
            for (x1, y1) in target:
                path(f'M{x0} {y0} L{x1} {y1}', '#71889E', .43)
    for col in columns:
        for x, y in col:
            dot(x, y, 1.48, fill, INK, .45)
    end()


def lock(x, y):
    group(data_symbol='frozen-lock')
    path(f'M{x+2} {y+6.5} V{y+4} a2.8 2.8 0 0 1 5.6 0 V{y+6.5}', INK, .8)
    rect(x, y+5.5, 9.6, 7.5, '#DCEAF6', INK, .7, 1.5)
    dot(x+4.8, y+8.9, .83, INK)
    path(f'M{x+4.8} {y+9.2} v1.6', INK, .6)
    end()


def bundle(x, y):
    group(data_symbol='cold-bundle')
    rect(x, y, 23, 14, '#F8E3C6', '#8C694A', .66, 1.5)
    path(f'M{x} {y+4} H{x+23}', '#8C694A', .55)
    rect(x+8.5, y, 6, 4, '#EAC797', '#8C694A', .4)
    rect(x+9, y+6.7, 5, 4.4, PAPER, '#8C694A', .55, .5)
    for dy in (7.8, 9.9):
        path(f'M{x+7.5} {y+dy} h1.5 M{x+14} {y+dy} h1.5', '#8C694A', .52)
    end()


def room_cloud(x, y, w, h):
    """Deterministic axonometric point samples; no raster or benchmark data."""
    rng = Random(441)
    a_max, b_max, z_max = 6.3, 4.7, 2.86
    view = (1.06, 1.0, .6125)
    objects = []

    def solid(label, lo, hi):
        objects.append((label, lo, hi))

    solid('Table', (1.15, 2.05, 1.01), (3.85, 3.61, 1.15))
    for a in (1.29, 3.55):
        for b in (2.15, 3.32):
            solid('Table', (a, b, .025), (a+.17, b+.17, 1.02))
    solid('Chair', (4.20, .91, .60), (5.26, 1.98, .75))
    solid('Chair', (4.20, .91, .74), (5.26, 1.055, 1.59))
    for a in (4.26, 5.04):
        for b in (.97, 1.77):
            solid('Chair', (a, b, .025), (a+.15, b+.15, .60))

    def proj(p):
        a, b, z = p
        return a - 1.06*b, .30*a + .27*b - .96*z

    def occluded(p, ignored=None):
        for i, (_, lo, hi) in enumerate(objects):
            if i == ignored:
                continue
            near = max((a-q)/d for a, q, d in zip(lo, p, view))
            far = min((b-q)/d for b, q, d in zip(hi, p, view))
            if far > max(.009, near):
                return True
        return False

    corners = [proj((a, b, z)) for a in (0, a_max) for b in (0, b_max)
               for z in (0, z_max)]
    x0, x1 = min(a for a, _ in corners), max(a for a, _ in corners)
    y0, y1 = min(b for _, b in corners), max(b for _, b in corners)
    scale = min(w/(x1-x0), h/(y1-y0))
    tx = x + (w - scale*(x1-x0))/2 - x0*scale
    ty = y + (h - scale*(y1-y0))/2 - y0*scale
    samples = []

    def point(label, p, ignored=None, tone=0, size=1):
        if not occluded(p, ignored):
            sx, sy = proj(p)
            samples.append((sum(p), label, sx*scale+tx, sy*scale+ty, tone, size))

    def positions(lo, hi, delta):
        n = max(1, round((hi-lo)/delta))
        return [lo + (hi-lo)*(i+.5+rng.uniform(-.16, .16))/n for i in range(n)]

    for a in positions(0, a_max, .224):
        for b in positions(0, b_max, .224):
            point('Floor', (a, b, 0), size=.95)
    for b in positions(0, b_max, .200):
        for z in positions(0, z_max, .206):
            if not (1.35 < b < 2.90 and 1.12 < z < 2.19):
                point('Wall', (0, b, z))
    for a in positions(0, a_max, .204):
        for z in positions(0, z_max, .207):
            if not (4.35 < a < 5.51 and z < 1.95):
                point('Wall', (a, 0, z), tone=1)
    for i, (label, lo, hi) in enumerate(objects):
        for axis in (0, 1, 2):
            u, v = [axis_ for axis_ in range(3) if axis_ != axis]
            for pu in positions(lo[u], hi[u], .153):
                for pv in positions(lo[v], hi[v], .152):
                    p = [0.] * 3
                    p[axis], p[u], p[v] = hi[axis], pu, pv
                    point(label, p, i, size=1.05)
    group(data_symbol='indoor-scene-points')
    for _, label, sx, sy, tone, size in sorted(samples):
        fill = '#639DBD' if tone else CLOUD_POINTS[label]
        dot(sx, sy, rng.uniform(.31, .45)*size, fill)
    end()


def spectrum(x, y, heights, negative=False):
    group(data_symbol='gram-spectrum')
    for i, val in enumerate(heights):
        rect(x + 3.4 + i*4.45, y-max(0, val), 3.05, abs(val),
             '#5897BD' if val >= 0 else '#A6C9DB')
    path(f'M{x} {y+5.4 if negative else y+1.1} V{y-12.5} M{x} {y} h35.8',
         '#506C80', .47)
    end()


parts += ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 392 222" width="392pt" height="222pt"
  font-family="'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif" font-size="6.2"
  data-spec="fedfold3d-fig1-redraw" data-spec-version="1" role="img" aria-labelledby="figure-title figure-desc">
<title id="figure-title">FedFold-3D: cloud, edge and federated coordination</title>
<desc id="figure-desc">Six-step architecture with an offline cold-start bundle, chunked on-GPU dual-head inference, one-shot support statistics, exact aggregation and unlearning, spectral damping and safe auditing, and folded-head broadcast. The room and the spectra are schematic.</desc>
<defs>
  <marker id="arrow" viewBox="0 0 6 6" markerUnits="userSpaceOnUse" markerWidth="4.3" markerHeight="4.3" refX="5.85" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6 Z" fill="#183047"/></marker>
  <marker id="secondary" viewBox="0 0 6 6" markerUnits="userSpaceOnUse" markerWidth="3.25" markerHeight="3.25" refX="5.85" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6 Z" fill="#7E93A7"/></marker>
  <marker id="micro" viewBox="0 0 6 6" markerUnits="userSpaceOnUse" markerWidth="2.45" markerHeight="2.45" refX="5.85" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6 Z" fill="#183047"/></marker>
</defs>''']
rect(0, 0, W, H, WHITE)
lane('cloud', 3, 99, 'Cloud Pre-Training', 'Offline plane', BLUE, 'existing', SUB)
lane('edge', 115, 130, 'Multi-Site Edge Runtime', 'Local data stay on site', WARM, 'novel', '#74563B')
lane('coord', 259, 130, 'Federated Coordinator', 'Trustworthy adaptation', MINT, 'novel', TEAL)

edge('distill', 'teachers', 'backbone', 'M52.5 75 V81', sub=True,
     start_side='bottom', end_side='top')
edge('fold', 'backbone', 'prototype', 'M52.5 119 V125', sub=True,
     start_side='bottom', end_side='top')
edge('pack', 'prototype', 'bundle', 'M52.5 167 V172', sub=True,
     start_side='bottom', end_side='top')
edge('deploy', 'bundle', 'stream', 'M98 190 H108.5 V123.5 H124', step=1,
     start_side='right', end_side='left')
edge('slice', 'point-cloud', 'stream', 'M176 94 V108', step=2,
     label='Chunk slicing', at=(182, 103.2), start_side='bottom', end_side='top')
edge('extract', 'stream', 'stats', 'M175 161 V170', sub=True,
     label='Support features', at=(181, 168.18), start_side='bottom', end_side='top')
edge('upload', 'stats', 'aggregate', 'M233 187 H252 V48 H263', step=3,
     start_side='right', end_side='left')
edge('privatize', 'aggregate', 'spectral', 'M324 62 V73', step=4,
     start_side='bottom', end_side='top')
edge('audit', 'spectral', 'gate', 'M324 112 V123', step=5,
     start_side='bottom', end_side='top')
edge('emit', 'gate', 'head', 'M324 163 V172', sub=True,
     start_side='bottom', end_side='top')
edge('broadcast', 'head', 'stream', 'M343 203 V215.9 Q343 219.2 339.7 219.2 H133.3 Q130 219.2 130 215.9 V161',
     step=6, dashed=True, label='123 KB folded head broadcast', start_side='bottom', end_side='bottom')

card('teachers', 'cloud', (7, 26, 91, 49), 'Dual-Teacher Consensus', role='existing')
network(29, 46.1, '#9FC8EB')
network(75, 46.1, '#C0B9E3')
center(29, 58, 'VLM teacher')
center(75, 58, '3D instance')
path('M29 60 V62.2 H52.5 M75 60 V62.2 H52.5', '#577187', .55)
path('M52.5 62.2 V65', '#577187', .55, 'micro')
rect(30.9, 65, 43.2, 8, '#DFEDF8', '#87A8C4', .5, 2)
center(52.5, 71.1, 'Consensus', bold=True)
end()

card('backbone', 'cloud', (7, 81, 91, 38), 'Frozen PTv3 Backbone', role='existing')
center(52.5, 98.2, '60.4M parameters', fill=SUB)
lock(14.4, 100.9)
for j in range(3):
    rect(30, 102.5+j*4.8, 35.4, 3.4, ['#C5DEF0', '#E7F0F8', '#C5DEF0'][j], '#7997B0', .45, .9)
path('M67.5 103 H69.5 V115 H67.5', '#7892A7', .5)
text(72.7, 111.2, 'Layers', fill=SUB)
end()

card('prototype', 'cloud', (7, 125, 91, 42), 'Prototype Folding')
matrix(19.5, 139.3, 24, 13.4, 5, 3, style='flat', thin=True)
matrix(17, 141.5, 24, 13.4, 5, 3, style='flat', thin=True)
matrix(14.5, 143.7, 24, 13.4, 5, 3, style='flat')
path('M44 149.45 H59.7', '#597F9C', .7, 'arrow')
matrix(65.4, 141.6, 24, 14.8, 5, 4)
center(28.1, 163.85, 'N × C × D')
center(77.4, 163.85, 'D × C')
end()

card('bundle', 'cloud', (7, 172, 91, 31), 'Cold-Start Bundle', kind='store')
bundle(14, 185)
text(43.2, 191, '241.0 MB', HEADING, True)
text(43.2, 198.5, 'Offline bit-exact', fill=SUB)
end()

card('point-cloud', 'edge', (124, 46, 109, 48), 'Indoor 3D Point Cloud', role='external',
     split=True, note='Analytically drawn schematic of an indoor scan, not a dataset example.')
text(228.5, 54.45, 'N pts', fill=SUB, anchor='end')
room_cloud(126.6, 57.6, 73.9, 33.9)
group(id='legend', data_kind='legend')
for j, (label, fill) in enumerate(CLOUD_POINTS.items()):
    ty = 64.1 + j*7.25
    group(id='legend:' + label.lower(), data_kind='legend-item')
    dot(204.0, ty-1.95, 1.6, fill)
    text(207.6, ty, label, fill=SUB)
    end()
end()
end()

card('stream', 'edge', (124, 108, 109, 53), 'Folded GPU In-Flight Stream',
     kind='compute', band='accent', tint='#FFFCF8')
text(128.2, 127.45, 'Chunks', fill=SUB)
for j in range(5):
    rect(130.3, 130.0 + j*3.58, 12, 3.58, ['#BBD8ED', '#DDEBF5'][j % 2], GRID_INK, .43, .55)
path('M142.3 138.9 H146.1 V129 H150 M146.1 138.9 V144 H150', INK, .58, 'micro')
# The two GEMMs share the input feature chunks; fusion precedes argmax.
rect(150, 123.6, 37, 10.7, '#E3EFF8', '#769DBB', .52, 2)
rect(150, 138.65, 37, 10.7, '#E4F0EB', '#6F9D93', .52, 2)
center(168.5, 131.2, 'Folded Src', bold=True)
center(168.5, 146.18, 'Fed. Head', bold=True)
path('M187 129 H196.5 V132.9 M187 144 H196.5 V140.45', INK, .58)
dot(196.5, 136.7, 3.75, WHITE, INK, .62)
path('M194.75 136.7 h3.5 M196.5 134.95 v3.5', INK, .62)
path('M200.25 136.7 H205.2', INK, .58, 'micro')
rect(205.2, 131.95, 23.8, 9.5, WHITE, LINE, .55, 2)
center(217.1, 138.88, 'argmax', bold=True)
text(229, 126.6, 'Logit fusion', fill=SUB, anchor='end')
text(229, 147.7, 'uint8 labels', fill=SUB, anchor='end')
rect(127.9, 151.2, 101.2, 8, ACCENT_PALE, r=1.9)
center(178.5, 157.37, '1.67 GiB VRAM  |  0 GB Host I/O', bold=True, fill='#743D22')
end()

card('stats', 'edge', (139, 170, 94, 30), 'Local Support Stats', kind='store')
matrix(143.7, 181.7, 17.8, 10.1, 5, 4, style='upper')
matrix(167.4, 181.7, 9.4, 10.1, 3, 4)
math_label(152.6, 197.4, 'G_k')
math_label(172.1, 197.4, 'R_k')
text(229.1, 187.85, '≈95 KB FP16', bold=True, anchor='end')
text(229.1, 196.02, '>100,000× less', fill=SUB, anchor='end')
end()

card('aggregate', 'coord', (263, 26, 122, 36), 'One-Shot Exact Aggregator',
     band='accent', tint='#FFFCF8')
for label, x in [('Site 1', 269), ('Site 2', 293.5), ('Site M', 327)]:
    matrix(x, 40.75, 12.2, 10.6, 4, 4, style='upper', thin=True)
    matrix(x+13.6, 40.75, 4.4, 10.6, 2, 4, thin=True)
    center(x+9, 58.55, label)
center(290.25, 48.6, '+', HEADING, True)
center(319.3, 48.6, '+…+', HEADING, True)
center(349.3, 48.6, '−', HEADING, True)
rect(354, 40.1, 26, 16.7, ACCENT_PALE, '#DDB595', .48, 2)
center(367, 47.0, 'Revoked', bold=True, fill='#743D22')
center(367, 54.4, 'site', fill='#743D22')
end()

card('spectral', 'coord', (263, 73, 122, 39), 'Spectral-Damped DP', band='teal',
     note='Unscaled eigenvalue cartoons of the noisy and damped Gram matrix; no measured values.')
spectrum(270.8, 98.3, [10.5, 8.2, 5.7, 3.2, -1.1, -3.22, -5.0], negative=True)
spectrum(341.5, 98.3, [11.7, 9.4, 6.9, 4.4, 1.2, 1.2, 1.2])
center(286.8, 109.05, 'Before damping', fill=SUB)
center(357.5, 109.05, 'After damping', fill=SUB)
center(324.2, 93.2, 'PSD clamp', fill=TEAL)
path('M313.7 97.6 H334.7', TEAL, .64, 'arrow')
center(324.2, 105.65, '+ shift', fill=TEAL)
end()

card('gate', 'coord', (263, 123, 122, 40), 'LOSO Audit & OOF Safe Gate', band='teal')
for j, name in enumerate(['Site 1', 'Site k', 'Site M']):
    y = 137 + j*7.7
    flag = j == 1
    color = '#A5433E' if flag else TEAL
    rect(268.2, y, 49, 7.4, '#FAE9E7' if flag else '#EAF4EF', r=1.3)
    rect(271.5, y+2, 3.4, 2.7, 'none', color, .48, .4)
    path(f'M273.2 {y+4.7} v.7', color, .48)
    text(277.3, y+5.84, name, bold=flag)
    if flag:
        text(314.7, y+5.84, '↓ trust', fill=color, anchor='end')
path('M317.2 140.7 H321.2 V156.1 H317.2 M317.2 148.4 H321.2', INK, .59)
path('M321.2 148.4 H333.4', INK, .59, 'micro')
rect(333.4, 138, 46.4, 20.7, '#F2F7FC', '#698AA5', .54, 2.2)
center(356.6, 146.55, 'OOF gate', bold=True)
center(356.6, 154.38, 'Source fallback', fill=SUB)
end()

card('head', 'coord', (263, 172, 122, 31), 'Folded Head Update', kind='store', tint='#F5FAF7')
matrix(272, 185, 25.3, 13.4, 7, 4)
text(303, 190.08, '123 KB FP64', HEADING, True, TEAL)
text(303, 198.32, 'Folded coefficients', fill=SUB)
end()

badge(1, 'deploy', 108.5, 114.45, 'Deploy the cold bundle once')
badge(2, 'slice', 165.8, 100.95, 'Slice and stream local points on device')
badge(3, 'upload', 252, 177.8, 'Upload only sufficient statistics, not the scans')
badge(4, 'privatize', 334.1, 67.5, 'Apply spectral-damped differential privacy')
badge(5, 'audit', 334.1, 117.5, 'Audit sites and gate the update')
badge(6, 'broadcast', 155.8, 213.25, 'Broadcast folded head with no edge retraining')
text(163.4, 215.43, '123 KB folded head broadcast  ·  No edge retraining', bold=True)
parts.append('</svg>')

spec = {
    'meta': {
        'id': 'fedfold3d-fig1-redraw', 'title': 'FedFold-3D end-to-end architecture',
        'system': {'name': 'FedFold-3D', 'one_liner': 'Folded on-device streaming with one-shot federated adaptation'},
        'family': 'systems', 'kind': 'architecture', 'figure_kind': 'whole-system',
        'column': 'single', 'width_pt': W, 'max_height_pt': H, 'template': 'multi-tier',
        'direction': 'left-right', 'panels': 1, 'palette': 'pastel-regions', 'font': 'helvetica',
        'step_markers': 'circled-numbers', 'language': 'en', 'version': 1,
        'caption_draft': 'FedFold-3D architecture across cloud pre-training, multi-site edge streaming, and federated coordination: (1) one-time 241.0 MB cold-start bundle; (2) chunked dual-head GPU streaming; (3) one-round FP16 sufficient-statistic upload; (4–5) exact aggregation and unlearning, spectral-damped differential privacy, and safe auditing and fallback; (6) broadcast of a 123 KB FP64 folded head update.',
        'notes': 'Full print width is 392 pt under the HCIS layout, not a systems-conference column band. Reference: user-supplied drawing and the HCIS architectural overview and equations. The unscaled spectra, board and point cloud are schematic. The three pale planes, labelled point colors, and downweighted row each have a separate purpose. Dashed means only the return broadcast.'
    },
    'containers': containers, 'nodes': nodes, 'edges': edges, 'steps': steps,
    'legend': {'mode': 'explicit', 'placement': 'inside',
               'items': [{'id': name.lower(), 'label': name} for name in CLOUD_POINTS]},
}
(OUT / 'fig1.svg').write_text('\n'.join(parts) + '\n', encoding='utf-8')
(OUT / 'spec.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
