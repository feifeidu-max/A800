"""Render the two-panel HCIS Fig. 2 and its FigGenie spec at print size."""
import json
from html import escape
from pathlib import Path

W, H = 392, 220.5
OUT = Path(__file__).resolve().parents[1]
INK, TEXT, WHITE = '#183047', '#42576B', '#FFFFFF'
STEEL, GRID_EDGE, GRID = '#2B5B84', '#6D91AE', '#C3DAED'
BLUE, BLUE_EDGE = '#EFF5FA', '#8DA8BE'
TOP, TOP_EDGE = '#F7F7F8', '#AAB3BD'
GPU_BG, HOST_BG = '#EEF2F5', '#F0F0F1'
ROSE, ROSE_EDGE, ALERT = '#F3E8E6', '#AE8882', '#855650'
ORANGE, WARM = '#A94F28', '#FFFBF5'
TEAL, MINT = '#235F55', '#EDF6F2'
BODY, HEAD, TITLE = 6.4, 7.1, 8.5

svg, nodes, edges, containers, annotations = [], [], [], [], []


def attr(**values):
    def fmt(value):
        if isinstance(value, (float, int)):
            return f'{value:.3f}'.rstrip('0').rstrip('.')
        return escape(str(value), quote=True)
    return ' '.join(f'{k.replace("_", "-")}="{fmt(v)}"' for k, v in values.items() if v is not None)


def tag(name, **values):
    svg.append(f'<{name} {attr(**values)}/>')


def group(**values):
    svg.append(f'<g {attr(**values)}>')


def end():
    svg.append('</g>')


def rect(x, y, w, h, fill, stroke=None, radius=0, width=.55):
    tag('rect', x=x, y=y, width=w, height=h, fill=fill, stroke=stroke,
        stroke_width=width if stroke else None, rx=radius or None)


def path(d, stroke=INK, width=.55, tip=None, dash=None, fill='none'):
    tag('path', d=d, fill=fill, stroke=stroke, stroke_width=width if stroke else None,
        stroke_linecap='round', stroke_linejoin='round', stroke_dasharray=dash,
        marker_end=f'url(#{tip})' if tip else None)


def line(x0, y0, x1, y1, stroke=INK, width=.55, tip=None):
    path(f'M{x0:.3f} {y0:.3f} L{x1:.3f} {y1:.3f}', stroke, width, tip)


def text(x, y, value, size=BODY, *, bold=False, fill=INK, anchor='middle'):
    props = attr(x=x, y=y, text_anchor=anchor, font_size=size,
                 font_weight=700 if bold else None, fill=fill)
    svg.append(f'<text {props}>{escape(value)}</text>')


def math(x, y, source, *, fill=INK):
    tag('g', data_symbol='tex', data_tex=source, data_x=x, data_y=y, data_size=BODY,
        data_fill=fill, data_anchor='middle')


def circle(x, y, r, fill, stroke=None):
    tag('circle', cx=x, cy=y, r=r, fill=fill, stroke=stroke,
        stroke_width=.55 if stroke else None)


def panel(pid, y, h, letter, title, hint, fill, border, label_fill):
    container(pid, title, (3, y, 386, h), fill, border,
              'existing' if letter == 'a' else 'novel', radius=5)
    group(data_symbol='panel-heading')
    rect(9, y+4.2, 12.2, 10.2, label_fill, radius=2.15)
    text(15.1, y+11.55, f'({letter})', bold=True, fill=INK)
    text(25, y+11.85, title, TITLE, bold=True, anchor='start')
    text(381.8, y+11.7, hint, fill=TEXT, anchor='end')
    end()
    end()


def container(cid, label, box, fill, border, role, parent=None, radius=3.1):
    item = {'id': cid, 'label': label, 'role': role, 'kind': 'solid',
            'order': len(containers), 'title_position': 'top-left'}
    if parent:
        item['parent'] = parent
    containers.append(item)
    group(id=f'c:{cid}', data_kind='container', data_role=role, data_parent=parent)
    rect(*box, fill, border, radius)


def card(nid, parent, box, title, *, role='existing', kind='module', band=None,
         fill=WHITE, border=TOP_EDGE, headfill=INK):
    x, y, w, h = box
    entry = {'id': nid, 'parent': parent, 'label': title, 'role': role,
             'kind': kind, 'order': len(nodes)}
    if band == ORANGE:
        entry['emphasis'] = 'accent'
    nodes.append(entry)
    group(id=f'n:{nid}', data_kind='node', data_role=role, data_parent=parent,
          data_emphasis='accent' if band == ORANGE else None)
    rect(x, y, w, h, fill, border, 3)
    if band:
        path(f'M{x} {y+11.8} V{y+3} Q{x} {y} {x+3} {y} H{x+w-3} Q{x+w} {y} {x+w} {y+3} V{y+11.8} Z',
             stroke=None, fill=band)
    text(x+w/2, y+8.4, title, HEAD, bold=True, fill=headfill)


def edge(eid, source, target, d, label='', at=None, *, color=INK, width=.85,
         tip='arrow', source_side='right', target_side='left'):
    edges.append({'id': eid, 'from': source, 'to': target, 'label': label, 'kind': 'data',
                  'weight': 'main' if width >= .85 else 'normal',
                  'from_side': source_side, 'to_side': target_side})
    group(id=f'e:{eid}', data_kind='edge', data_from=source, data_to=target, data_edge_kind='data')
    path(d, color, width, tip)
    if at:
        text(*at, label, fill=color)
    end()


def grid(x, y, w, h, cols, rows, *, fill=GRID, stroke=GRID_EDGE, selected=None):
    group(data_symbol='matrix-grid')
    rect(x, y, w, h, fill, stroke, width=.52)
    dy, dx = h/rows, w/cols
    for j in range(rows):
        for i in range(cols):
            if j == selected or (i+2*j) % 5 == 0:
                rect(x+i*dx, y+j*dy, dx, dy, '#9CBCD7' if j == selected else '#E4EDF4')
    # Draw the grid as one set of lines rather than doubled pixel edges.
    for i in range(1, cols):
        line(x+i*dx, y, x+i*dx, y+h, stroke, .42)
    for j in range(1, rows):
        line(x, y+j*dy, x+w, y+j*dy, stroke, .42)
    rect(x, y, w, h, 'none', stroke, width=.52)
    end()


def tensor(x, y, w, h, depth, *, color=ROSE_EDGE, face=ROSE):
    group(data_symbol='tensor-planes')
    for k in (1, .52, 0):
        dx, dy = depth*k, -depth*k
        rect(x+dx, y+dy, w, h, face, color, width=.55)
    grid(x, y, w, h, 4, 4, fill=face, stroke=color)
    for xx, yy in ((x, y), (x+w, y), (x+w, y+h)):
        line(xx, yy, xx+depth, yy-depth, color, .55)
    end()


def dram(x, y):
    group(data_symbol='host-buffer')
    rect(x, y+13.5, 49, 9, '#E1E5E9', '#82919D', 1.5)
    for col in range(4):
        for row in range(3):
            rect(x+3+11*col+row*.45, y+1.1+row*3.8, 8.5, 3.7,
                 '#F1E7E6' if row < 2 else '#E7D8D6', ROSE_EDGE, .45, .45)
        rect(x+3+11*col, y+15.2, 8.8, 4.15, '#F0F3F6', '#8697A3', .45, .45)
    for n in range(13):
        line(x+3+n*3.55, y+22.6, x+3+n*3.55, y+24.0, '#82919D', .55)
    end()


def hourglass(x, y):
    group(data_symbol='second-pass')
    path(f'M{x} {y} h17 v2 c0 4 -4.2 6.0 -7.2 8.35 c3 2.14 7.2 4.1 7.2 8.1 v2 h-17 v-2 c0 -4 4.2 -5.96 7.2 -8.1 c-3 -2.35 -7.2 -4.35 -7.2 -8.35 Z',
         '#737D86', .68, fill='#FAF8F4')
    path(f'M{x+2.4} {y+4} h12.2 l-6.1 5.6 Z M{x+2.4} {y+18.6} h12.2 l-6.1 -5 Z',
         stroke=None, fill='#DBCAAE')
    line(x-1.7, y, x+18.7, y, '#737D86', .86)
    line(x-1.7, y+20.45, x+18.7, y+20.45, '#737D86', .86)
    end()


def status(x, y, fail=False):
    group(data_symbol='bottleneck' if fail else 'success')
    color = ALERT if fail else TEAL
    circle(x, y, 3.8, ROSE if fail else MINT, color)
    shape = (f'M{x-1.36} {y-1.36} l2.72 2.72 M{x+1.36} {y-1.36} l-2.72 2.72'
             if fail else f'M{x-1.8} {y+.05} l1.1 1.2 l2.48 -2.4')
    path(shape, color, .8)
    end()


def boundary(x, top, bottom):
    group(data_symbol='pcie-boundary')
    path(f'M{x} {top} V{bottom}', '#8C9BAB', .55, dash='2.25 2.25')
    end()


svg.append('''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 392 220.5" width="392pt" height="220.5pt"
  font-family="'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif" font-size="6.4"
  data-spec="hcis-fig2-redraw" data-spec-version="1" role="img" aria-labelledby="t d">
<title id="t">Native prototype and SGCA versus FedFold-3D streaming</title>
<desc id="d">Two hardware paths. The conventional GPU allocates an expanded tensor and separately reads back point features to host RAM. FedFold-3D streams GPU chunks through pre-folded scoring, dual GEMM, logit fusion and argmax. Only one-byte class labels cross PCIe in the second path.</desc>
<defs>
  <marker id="arrow" viewBox="0 0 6 6" refX="5.9" refY="3" markerWidth="4" markerHeight="4" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#183047"/></marker>
  <marker id="warn" viewBox="0 0 6 6" refX="5.9" refY="3" markerWidth="4.8" markerHeight="4.8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#855650"/></marker>
  <marker id="steel" viewBox="0 0 6 6" refX="5.9" refY="3" markerWidth="3.4" markerHeight="3.4" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#2B5B84"/></marker>
  <marker id="micro" viewBox="0 0 6 6" refX="5.9" refY="3" markerWidth="2.45" markerHeight="2.45" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#183047"/></marker>
</defs>''')
rect(0, 0, W, H, WHITE)

group(id='p:native', data_kind='panel')
panel('baseline', 3, 93.2, 'a', 'Native Prototype + SGCA', 'Memory and PCIe bottlenecks', TOP, TOP_EDGE, '#E6EAEE')
container('baseline-gpu', 'GPU VRAM', (8, 21, 170, 71.8), GPU_BG, TOP_EDGE, 'existing', 'baseline')
text(93, 29.3, 'GPU VRAM', HEAD, bold=True, fill=TEXT)
end()
container('baseline-host', 'Host CPU RAM', (211, 21, 173, 71.8), HOST_BG, TOP_EDGE, 'existing', 'baseline')
text(297.5, 29.3, 'Host CPU RAM', HEAD, bold=True, fill=TEXT)
end()
text(196, 29.3, 'PCIe', HEAD, bold=True, fill=TEXT)
boundary(196, 32.2, 46.5)
boundary(196, 62.7, 92.3)
# The bridge highlights the expensive transfer without coloring the whole row.
rect(183.55, 58.25, 34.4, 2.7, '#E5D5D2', radius=.5)
edge('expand', 'a-features', 'a-tensor', 'M82 59.6 H102', 'expand', (92, 55.55))
edge('readback', 'a-features', 'a-readback', 'M46 87.8 V90.45 H184 V59.6 H218',
     'D2H features', color=ALERT, width=1.05, tip='warn', source_side='bottom')
text(196, 53.9, 'D2H features', fill=ALERT)
edge('offline', 'a-readback', 'a-sgca', 'M288 59.6 H312', 'pass 2', (300, 55.55))

card('a-features', 'baseline-gpu', (10, 34, 72, 53.8), 'Backbone Features')
grid(34.2, 46.7, 23.6, 23.8, 5, 6)
math(46, 78.5, r'H\in\mathbb{R}^{N\times D}')
text(46, 85.6, '256-D point features', fill=TEXT)
end()

card('a-tensor', 'baseline-gpu', (102, 34, 74, 53.8), '3D Prototype Tensor',
     kind='compute', fill='#FCFAFA', border=ROSE_EDGE)
tensor(111.8, 53, 18.3, 17.7, 5.5)
text(155, 53.95, 'VRAM', fill=TEXT)
rect(143.2, 56.3, 23.2, 5.35, '#F8F3F2', ROSE_EDGE, 1.25)
for n in range(6):
    rect(144.35+n*3.52, 57.4, 2.98, 3.15, '#C5A19B' if n<5 else ALERT, radius=.22)
text(155, 69.0, 'OOM', bold=True, fill=ALERT)
math(139, 78.5, r'O(N\!\cdot\!C\!\cdot\!D)')
text(139, 85.6, '19.61 GiB peak', HEAD, bold=True, fill=ALERT)
end()

card('a-readback', 'baseline-host', (218, 34, 70, 53.8), 'PCIe Readback', kind='store')
dram(228.5, 46.9)
text(253, 78.4, '256-D feature dump', fill=TEXT)
text(253, 85.6, '336.3 GB (SC++)', HEAD, bold=True, fill=ALERT)
end()

card('a-sgca', 'baseline-host', (312, 34, 68, 53.8), 'Offline SGCA Head')
hourglass(333.7, 48.5)
status(360.8, 58.8, fail=True)
text(346, 78.45, '99.20 s (10 rooms)', fill=TEXT)
text(346, 85.6, '0/312 @ 4 GiB', HEAD, bold=True, fill=ALERT)
end()
end()

group(id='p:streaming', data_kind='panel')
panel('folded', 100.8, 94.8, 'b', 'FedFold-3D: Prototype Folding and GPU Streaming',
      'No feature readback', BLUE, BLUE_EDGE, '#DFEAF5')
container('folded-device', 'On-GPU in-flight path', (8, 118, 350.5, 74.75),
          '#F5F9FD', None, 'novel', 'folded')
path('M358.5 118 H11 Q8 118 8 121 V189.75 Q8 192.75 11 192.75 H358.5', BLUE_EDGE, .55)
text(180, 125.25, 'On-GPU in-flight path', HEAD, bold=True, fill=STEEL)
end()
text(367.5, 125.25, 'PCIe', HEAD, bold=True, fill=STEEL)
boundary(358.5, 127.25, 192.75)

# Inputs travel on separate paths: features are sliced; folding prepares weights once.
edge('stream', 'b-features', 'b-gemm', 'M46 187.5 V190.55 H184.6 V159 H196',
     'stream', (91.8, 187.75), source_side='bottom', color=STEEL, width=.82, tip='steel')
edge('weights', 'b-fold', 'b-gemm', 'M176 150.25 H196', '2D', (186, 146.5),
     color=STEEL, width=.82, tip='steel')
edge('logits', 'b-gemm', 'b-fusion', 'M270 159.8 H292', 'logits', (281, 155.9))
edge('labels', 'b-fusion', 'b-labels', 'M352 159.8 H363', 'One byte per point',
     color=STEEL, width=.58, tip='steel')

card('b-features', 'folded-device', (10, 129.2, 72, 58.3), 'Backbone Features',
     band='#E4EFF8', border=BLUE_EDGE)
for j in range(4):
    grid(34.2, 144.4+j*6.05, 23.6, 4.35, 5, 1, selected=0 if j==1 else None)
line(30.4, 150.45, 30.4, 154.8, STEEL, .8)
math(46, 175.35, r'H\in\mathbb{R}^{N\times D}')
math(46, 183.95, r'B_{\mathrm{chunk}}=16{,}384')
end()

card('b-fold', 'folded-device', (102, 129.2, 74, 58.3), 'Algebraic Folding',
     role='novel', band=ORANGE, border=ORANGE, fill=WARM, headfill=WHITE)
text(139, 148.35, 'Positive homogeneity', fill=TEXT)
tensor(110.5, 155.7, 14.2, 11.4, 3.45, color='#A88366', face='#EDDED0')
line(129.3, 160.05, 139.05, 160.05, INK, .64, 'micro')
grid(142.5, 154.0, 23.25, 13.1, 5, 3)
math(139, 175.45, r'\widetilde{W}_{\mathrm{fold}}\in\mathbb{R}^{D\times C}')
math(139, 183.65, r'\Delta\mathrm{HM}=-5.1\times 10^{-6}\,\mathrm{pp}')
end()

card('b-gemm', 'folded-device', (196, 129.2, 74, 58.3), 'Dual 2D GEMM',
     role='novel', kind='compute', band=ORANGE, border=ORANGE, fill=WARM, headfill=WHITE)
grid(199.6, 156.45, 11.2, 5.1, 3, 1)
path('M210.8 159 H215.2 V150.25 H219.6 M215.2 159 V162.2 H219.6', INK, .56, 'micro')
for y, label in ((145.65, 'Folded Src'), (157.6, 'Fed. Head')):
    rect(219.6, y, 32.8, 9.2, '#E5EFF7', BLUE_EDGE, 1.7)
    text(236, y+6.65, label, fill=STEEL)
    line(252.4, y+4.6, 255.6, y+4.6, STEEL, .55, 'micro')
    grid(256.7, y+2.2, 9.5, 4.8, 3, 1)
math(233, 175.65, r'O(B_{\mathrm{chunk}}\!\cdot\!C)')
text(233, 183.9, '1.67 GiB peak', HEAD, bold=True, fill=ORANGE)
end()

card('b-fusion', 'folded-device', (292, 129.2, 60, 58.3), 'In-Flight Fusion',
     role='novel', band='#DCEAF6', border=BLUE_EDGE, headfill=STEEL)
text(315.7, 148.4, 'Weighted logits', fill=TEXT)
path('M296.2 154.8 H302 L305 156.35 M296.2 164.8 H302 L305 163.25', INK, .56)
circle(307.5, 159.8, 3.95, WHITE, STEEL)
path('M305.6 159.8 h3.8 M307.5 157.9 v3.8', STEEL, .56)
line(311.6, 159.8, 317.5, 159.8, INK, .58, 'micro')
rect(317.5, 155.15, 27.3, 9.3, '#F1F7FB', BLUE_EDGE, 1.6)
text(331.15, 161.95, 'argmax', bold=True, fill=STEEL)
line(344.8, 159.8, 352, 159.8, STEEL, .58)
text(322, 175.55, '41.59 s (−58.1%)', HEAD, bold=True, fill=TEAL)
text(322, 183.9, '312/312 @ 4 GiB', HEAD, bold=True, fill=TEAL)
end()

nodes.append({'id':'b-labels', 'parent':'folded', 'label':'uint8', 'role':'novel', 'kind':'port', 'order':len(nodes)})
group(id='n:b-labels', data_kind='node', data_role='novel', data_parent='folded')
rect(363, 145.8, 21, 31.35, WHITE, '#A0B6C6', 2.1)
for x, color in ((368.6, '#7298B5'), (373.5, '#BE966F'), (378.4, '#83A89C')):
    circle(x, 153, 1.56, color)
text(373.5, 165.7, 'uint8', bold=True, fill=STEEL)
text(373.5, 173.05, '1 B', fill=TEXT)
end()
status(345.25, 147.5)
end()

annotations.append({'id':'benchmarks', 'text':'Peak memory, feature I/O, streaming throughput and label fidelity', 'kind':'label'})
group(id='a:benchmarks', data_kind='annotation')
rect(3, 199.8, 386, 17.8, MINT, '#88ABA0', 4.2)
summary = [
    ('Peak VRAM · ScanNet200', '19.61 → 1.67 GiB (11.7×)'),
    ('Feature I/O · ScanNet++', '336.3 → 0 GB'),
    ('Streaming · ScanNet++', '1.54× speedup'),
    ('Label flips · ScanNet200', '2 / 49.54M points'),
]
for j, (label, value) in enumerate(summary):
    x = 3 + 96.5*j
    if j:
        line(x, 203, x, 214.45, '#AAC1B8', .55)
    text(x+48.25, 206.75, label, fill=TEAL)
    text(x+48.25, 214.47, value, HEAD, bold=True, fill=TEAL)
end()
svg.append('</svg>')

spec = {
    'meta': {
        'id':'hcis-fig2-redraw', 'title':'Prototype folding versus native expansion',
        'system':{'name':'FedFold-3D', 'one_liner':'Folds prototype scoring and streams dual heads without host feature readback.'},
        'family':'systems', 'kind':'mechanism', 'figure_kind':'comparison',
        'template':'mechanism', 'mechanism':{'group':'comparison', 'base':'flowchart', 'arrangement':'panels-column'},
        'column':'single', 'width_pt':W, 'max_height_pt':H, 'panels':2, 'direction':'left-right',
        'palette':'pastel-regions', 'font':'helvetica', 'step_markers':'none', 'language':'en', 'version':1,
        'caption_draft':'Compared with native prototype expansion and offline SGCA, FedFold-3D streams fixed chunks through two folded GPU readouts and fuses logits before emitting labels. Peak VRAM, latency and label flips refer to ScanNet200; feature I/O and full-stream throughput refer to ScanNet++.',
        'notes':'Actual HCIS print width is 392 pt. Dashed dividers denote PCIe only. Tensor and buffer pictograms are not drawn to physical scale. The old GPU-to-host arrow is rerouted from the original H matrix, not the expanded tensor. Folding prepares weights once. The unlabeled prompt point-count maximum is replaced by the verified 256 feature dimensions.'
    },
    'containers':containers, 'nodes':nodes, 'edges':edges, 'annotations':annotations,
    'panels':[
        {'id':'native', 'label':'Native Prototype + SGCA', 'panel_label':'(a)', 'axis':'alternatives', 'order':0},
        {'id':'streaming', 'label':'FedFold-3D: Prototype Folding and GPU Streaming', 'panel_label':'(b)', 'axis':'alternatives', 'order':1},
    ],
}
for item in nodes + edges:
    item['panel'] = 'native' if item.get('from', item['id']).startswith('a-') else 'streaming'
(OUT/'fig2.svg').write_text('\n'.join(svg)+'\n', encoding='utf-8')
(OUT/'spec.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
