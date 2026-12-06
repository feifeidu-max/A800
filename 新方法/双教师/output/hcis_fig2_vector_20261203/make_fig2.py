"""Build the editable two-panel HCIS figure and its linter spec."""
import json
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
W, H = 392, 220.5
INK, MUTED, WHITE = '#334155', '#46586B', '#FFFFFF'
STEEL, BLUE, BLUE_LINE = '#2B5B84', '#EEF6FD', '#86ADC8'
CORAL, RED_INK, BLUSH, RED_LINE = '#D94848', '#A52E36', '#FFF4F4', '#D99597'
ORANGE, ORANGE_INK, WARM = '#D96B27', '#98471F', '#FFF5ED'
TEAL, TEAL_INK, MINT = '#2A8C82', '#15594F', '#EDF8F4'
LABEL, HEAD, TITLE = 6.5, 7.0, 8.6
svg, containers, nodes, edges = [], [], [], []


def attr(**data):
    def value(v):
        if isinstance(v, (float, int)):
            return f'{v:.3f}'.rstrip('0').rstrip('.')
        return escape(str(v), quote=True)
    return ' '.join(f'{key.replace("_", "-")}="{value(v)}"' for key, v in data.items() if v is not None)


def tag(name, **data):
    svg.append(f'<{name} {attr(**data)}/>')


def group(**data):
    svg.append(f'<g {attr(**data)}>')


def end():
    svg.append('</g>')


def box(x, y, w, h, fill, stroke=None, r=0, sw=.58):
    tag('rect', x=x, y=y, width=w, height=h, rx=r or None, fill=fill, stroke=stroke,
        stroke_width=sw if stroke else None)


def path(d, stroke=INK, sw=.57, *, tip=None, fill='none', dash=None):
    tag('path', d=d, fill=fill, stroke=stroke, stroke_width=sw if stroke else None,
        stroke_linecap='round', stroke_linejoin='round', stroke_dasharray=dash,
        marker_end=f'url(#{tip})' if tip else None)


def line(x, y, x2, y2, stroke=INK, sw=.57, **kwargs):
    path(f'M{x:.3f} {y:.3f} L{x2:.3f} {y2:.3f}', stroke, sw, **kwargs)


def text(x, y, s, size=LABEL, *, bold=False, fill=INK, anchor='middle'):
    props = attr(x=x, y=y, font_size=size, font_weight=700 if bold else None,
                 fill=fill, text_anchor=anchor)
    svg.append(f'<text {props}>{escape(s)}</text>')


def tex(x, y, source):
    tag('g', data_symbol='tex', data_tex=source, data_x=x, data_y=y,
        data_anchor='middle', data_size=LABEL, data_fill=INK)


def dot(x, y, r, fill, stroke=None):
    tag('circle', cx=x, cy=y, r=r, fill=fill, stroke=stroke, stroke_width=.55 if stroke else None)


def container(cid, label, bounds, fill, stroke, *, parent=None, novel=False, r=3.2):
    role = 'novel' if novel else 'existing'
    entry = dict(id=cid, label=label, role=role, kind='solid', order=len(containers),
                 title_position='top-left')
    if parent:
        entry['parent'] = parent
    containers.append(entry)
    group(id=f'c:{cid}', data_kind='container', data_role=role, data_parent=parent)
    box(*bounds, fill, stroke, r)


def panel(pid, y, h, letter, title, callout, fill, stroke, color):
    container(pid, title, (3, y, 386, h), fill, stroke, novel=letter=='b', r=5)
    group(data_symbol='panel-heading')
    box(8.7, y+4, 12.5, 10.5, WHITE, stroke, 2.15)
    text(14.95, y+11.6, f'({letter})', HEAD, bold=True, fill=color)
    text(25.3, y+11.85, title, TITLE, bold=True, anchor='start')
    text(382, y+11.6, callout, bold=True, fill=color, anchor='end')
    end()
    end()


def card(nid, parent, x, y, w, h, title, *, stroke, fill, band, title_color,
         novel=False, kind='module', accent=False):
    role = 'novel' if novel else 'existing'
    entry = dict(id=nid, parent=parent, label=title, role=role, kind=kind, order=len(nodes),
                 panel='native' if nid.startswith('a-') else 'folded')
    if accent:
        entry['emphasis'] = 'accent'
    nodes.append(entry)
    group(id=f'n:{nid}', data_kind='node', data_role=role, data_parent=parent,
          data_emphasis='accent' if accent else None)
    box(x, y, w, h, fill, stroke, 2.85)
    path(f'M{x} {y+11.7} V{y+2.85} Q{x} {y} {x+2.85} {y} H{x+w-2.85} '
         f'Q{x+w} {y} {x+w} {y+2.85} V{y+11.7} Z', stroke=None, fill=band)
    line(x, y+11.7, x+w, y+11.7, stroke, .45)
    text(x+w/2, y+8.3, title, HEAD, bold=True, fill=title_color)


def edge(eid, a, b, routes, label, at=None, *, color=INK, sw=.82, tip='arrow', side='right'):
    edges.append(dict(id=eid, **{'from': a, 'to': b}, label=label, kind='data',
                      weight='main' if sw >= .82 else 'normal', from_side=side,
                      to_side='left', panel='native' if a.startswith('a-') else 'folded'))
    group(id=f'e:{eid}', data_kind='edge', data_from=a, data_to=b, data_edge_kind='data')
    for d in routes:
        path(d, color, sw, tip=tip)
    if at:
        text(*at, label, fill=color)
    end()


def grid(x, y, w, h, nx, ny, *, fill='#E3F0FA', stroke=BLUE_LINE, active=False):
    group(data_symbol='matrix-grid')
    box(x, y, w, h, '#BCD9EF' if active else fill, stroke, sw=.53)
    for i in range(1, nx):
        line(x+w*i/nx, y, x+w*i/nx, y+h, stroke, .4)
    for i in range(1, ny):
        line(x, y+h*i/ny, x+w, y+h*i/ny, stroke, .4)
    end()


def tensor(x, y, w, h, dx, dy):
    group(data_symbol='tensor-wireframe')
    path(f'M{x} {y} l{dx} {dy} h{w} l{-dx} {-dy} Z', RED_INK, .63, fill='#FCE8EA')
    path(f'M{x+w} {y} l{dx} {dy} v{h} l{-dx} {-dy} Z', RED_INK, .63, fill='#F4C4C8')
    grid(x, y, w, h, 4, 4, fill='#F9D8DD', stroke=RED_INK)
    for j in range(1, 4):
        x0, y0 = x+w*j/4, y+h*j/4
        line(x0, y, x0+dx, y+dy, RED_INK, .43)
        line(x+w, y0, x+w+dx, y0+dy, RED_INK, .43)
    for i in (1/3, 2/3):
        line(x+dx*i, y+dy*i, x+w+dx*i, y+dy*i, RED_INK, .43)
        line(x+w+dx*i, y+dy*i, x+w+dx*i, y+h+dy*i, RED_INK, .43)
    end()


def ram(x, y):
    group(data_symbol='host-ram')
    box(x, y+12.0, 49, 8.7, '#DCEBE6', '#4D8277', 1.2)
    for col in range(4):
        for row in range(3):
            box(x+3.4+col*11.3, y+row*4-((col+1)%3)*.65, 8.5, 3.45,
                '#F9D8DD' if row else '#FCECEE', RED_LINE, .4, .48)
        box(x+3.4+col*11.3, y+14.05, 8.5, 3.3, '#FCFFFF', '#4D8277', .42, .48)
    for i in range(13):
        line(x+3.2+i*3.55, y+19.15, x+3.2+i*3.55, y+21.5, '#8B7650', .59)
    end()


def hourglass(x, y):
    group(data_symbol='hourglass')
    path(f'M{x} {y} h16 v2 c0 3.5 -3.7 5.7 -6.5 8 c2.8 2.2 6.5 4.2 6.5 7.7 v2 h-16 v-2 '
         'c0 -3.5 3.7 -5.5 6.5 -7.7 c-2.8 -2.3 -6.5 -4.5 -6.5 -8 Z', INK, .67, fill='#FFF8F0')
    path(f'M{x+2.3} {y+3.4} h11.4 l-5.7 5.35 Z M{x+2.3} {y+17.9} h11.4 l-5.7 -4.75 Z',
         stroke=None, fill='#E6AF7C')
    line(x-1.15, y, x+17.15, y, INK, .88)
    line(x-1.15, y+19.7, x+17.15, y+19.7, INK, .88)
    end()


def verdict(x, y, fail=False):
    color = RED_INK if fail else TEAL_INK
    dot(x, y, 3.6, BLUSH if fail else MINT, color)
    d = (f'M{x-1.35} {y-1.35} l2.7 2.7 M{x+1.35} {y-1.35} l-2.7 2.7'
         if fail else f'M{x-1.75} {y} l1.05 1.15 l2.42 -2.3')
    path(d, color, .84)


svg.append('''<svg xmlns="http://www.w3.org/2000/svg" width="392pt" height="220.5pt" viewBox="0 0 392 220.5"
  font-family="'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif" font-size="6.5"
  data-spec="hcis-fig2-vector" data-spec-version="1" role="img" aria-labelledby="title description">
<title id="title">Native prototype and SGCA versus FedFold-3D streaming</title>
<desc id="description">Native scoring expands point features while a separate PCIe readback transfers original features for offline adaptation. FedFold-3D folds weights once and runs chunked dual GEMM, fusion, and argmax on the GPU. Only uint8 labels cross the PCIe boundary.</desc>
<defs>''')
for name, color, size in (('arrow', INK, 3.8), ('transfer', CORAL, 5.3), ('blue', STEEL, 3.45),
                          ('orange', ORANGE_INK, 3.45), ('micro', INK, 2.6), ('weight', ORANGE_INK, 2.5)):
    svg.append(f'<marker id="{name}" viewBox="0 0 6 6" refX="5.9" refY="3" markerWidth="{size}" '
               f'markerHeight="{size}" markerUnits="userSpaceOnUse" orient="auto">'
               f'<path d="M0 0L6 3L0 6Z" fill="{color}"/></marker>')
svg.append('</defs>')
box(0, 0, W, H, WHITE)

# Native GPU expansion and host feature readback originate from the same H.
group(id='p:native', data_kind='panel')
panel('native-panel', 3, 93, 'a', 'Native Prototype + Offline SGCA', 'Memory & PCIe bottlenecks',
      BLUSH, RED_LINE, RED_INK)
container('gpu-vram', 'GPU VRAM', (9, 21, 172, 70.5), '#F0F6FB', BLUE_LINE, parent='native-panel')
text(95, 29.8, 'GPU VRAM', HEAD, bold=True, fill=STEEL)
end()
container('host-ram', 'Host CPU RAM', (214, 21, 169, 70.5), '#FFF0F1', RED_LINE, parent='native-panel')
text(298.5, 29.8, 'Host CPU RAM', HEAD, bold=True, fill=RED_INK)
end()
text(197.5, 29.8, 'PCIe Bus', HEAD, bold=True, fill=RED_INK)
path('M197.5 33 V46 M197.5 63 V91.5', '#B78489', .58, dash='2.1 2.1')
edge('expand', 'a-features', 'a-tensor', ['M84 58.8 H104'], 'expand', (94, 53.9))
group(data_symbol='pcie-bus')
box(184, 56.9, 35, 3.8, '#F4CBD0', r=1.0)
end()
edge('readback', 'a-features', 'a-readback', ['M48 85.4 V88.45 H184 V58.8 H219'], 'D2H dump',
     color=CORAL, sw=1.55, tip='transfer', side='bottom')
text(197.5, 52.4, 'D2H dump', bold=True, fill=RED_INK)
edge('offline', 'a-readback', 'a-sgca', ['M292 58.8 H312'], 'pass 2', (302, 53.9))

card('a-features', 'gpu-vram', 12, 34.2, 72, 51.2, 'Backbone Features',
     stroke=BLUE_LINE, fill=WHITE, band='#DDEDF9', title_color=STEEL)
grid(35.6, 49.05, 24.8, 18.6, 5, 6)
tex(48, 75.1, r'H\in\mathbb{R}^{N\times D}')
text(48, 81.8, '256-D point features', fill=MUTED)
end()

card('a-tensor', 'gpu-vram', 104, 34.2, 75, 51.2, '3D Prototype Tensor', kind='compute',
     stroke=RED_LINE, fill='#FFFDFD', band='#F9DCDE', title_color=RED_INK)
tensor(113.5, 54.2, 17.9, 13.8, 6.7, -5.1)
text(157.9, 52.7, 'VRAM', fill=RED_INK)
box(147.1, 55.0, 21.6, 5.05, BLUSH, RED_LINE, .95)
for i in range(6):
    box(148.05+i*3.34, 56.0, 2.93, 3.05, '#ED9FA3' if i<5 else CORAL, r=.19)
text(157.9, 67.1, 'OOM', bold=True, fill=RED_INK)
tex(141.5, 75.0, r'O(N\!\cdot\!C\!\cdot\!D)')
text(141.5, 82.0, '19.61 GiB peak', HEAD, bold=True, fill=RED_INK)
end()

card('a-readback', 'host-ram', 219, 34.2, 73, 51.2, 'PCIe Readback', kind='store',
     stroke=RED_LINE, fill='#FFFDFD', band='#F9DCDE', title_color=RED_INK)
ram(231, 47.75)
text(255.5, 75.0, '256-D feature dump', fill=MUTED)
text(255.5, 82.0, '336.3 GB (SC++)', HEAD, bold=True, fill=RED_INK)
end()

card('a-sgca', 'host-ram', 312, 34.2, 68, 51.2, 'Offline SGCA Head',
     stroke=RED_LINE, fill='#FFFDFD', band='#F9DCDE', title_color=RED_INK)
hourglass(334.4, 48.6)
verdict(360.4, 58.5, fail=True)
text(346, 75.0, '99.20 s (10 rooms)', fill=MUTED)
text(346, 82.0, '0/312 @ 4 GiB', HEAD, bold=True, fill=RED_INK)
end()
end()

# Folding supplies only the source weights. The feature stream bypasses it.
group(id='p:folded', data_kind='panel')
panel('folded-panel', 100, 96, 'b', 'FedFold-3D: Algebraic Folding and GPU Streaming', '0 GB feature I/O',
      BLUE, BLUE_LINE, STEEL)
container('in-flight', 'On-GPU in-flight pipeline', (9, 117, 347, 76.1), '#F6FAFD', None,
          parent='folded-panel', novel=True)
path('M356 117 H12.2 Q9 117 9 120.2 V189.9 Q9 193.1 12.2 193.1 H356', BLUE_LINE, .58)
text(182.5, 125.7, 'On-GPU in-flight pipeline', HEAD, bold=True, fill=STEEL)
end()
text(369.3, 125.7, 'PCIe', HEAD, bold=True, fill=STEEL)
path('M356 127.5 V156.5 M356 166.7 V193.1', BLUE_LINE, .59, dash='2.1 2.1')
edge('stream', 'b-features', 'b-gemm', ['M48 188.25 V190.55 H185 V161.8 H196'], 'stream', (94, 184.35),
     color=STEEL, sw=.82, tip='blue', side='bottom')
edge('weights', 'b-fold', 'b-gemm', ['M176 147.9 H196'], 'once', (186, 143.65),
     color=ORANGE_INK, sw=.75, tip='orange')
edge('logits', 'b-gemm', 'b-fusion', ['M271 155.9 H289', 'M271 166.65 H289'], 'logits', (280, 164.1))
edge('labels', 'b-fusion', 'b-labels', ['M352 161.9 H362'], '1 B per point', color=STEEL, sw=.61, tip='blue')

card('b-features', 'in-flight', 12, 131, 72, 57.25, 'Backbone Features',
     stroke=BLUE_LINE, fill=WHITE, band='#DDEDF9', title_color=STEEL)
for i in range(4):
    grid(35.6, 146.4+i*5.95, 24.8, 4.3, 5, 1, active=i==1)
line(32.1, 152.35, 32.1, 156.65, STEEL, .98)
tex(48, 175.4, r'H\in\mathbb{R}^{N\times D}')
tex(48, 183.85, r'B_{\mathrm{chunk}}=16{,}384')
end()

card('b-fold', 'in-flight', 104, 131, 72, 57.25, 'Algebraic Folding', novel=True, accent=True,
     stroke='#DB9872', fill='#FFFCF9', band='#FCE5D5', title_color=ORANGE_INK)
text(140, 149.55, 'Positive homogeneity', fill=MUTED)
for i in (2, 1, 0):
    grid(112+i*2.15, 158-i*2.0, 14.9, 9.95, 4, 3, fill=WARM, stroke='#BF7954')
line(132.25, 160.95, 141.45, 160.95, ORANGE_INK, .7, tip='weight')
grid(144.6, 153.75, 22.2, 13.9, 5, 3)
tex(140, 175.55, r'\widetilde{W}_{\mathrm{fold}}\in\mathbb{R}^{D\times C}')
tex(140, 183.75, r'\Delta\mathrm{HM}=-5.1\times 10^{-6}\,\mathrm{pp}')
end()

card('b-gemm', 'in-flight', 196, 131, 75, 57.25, 'In-Flight Dual GEMM', novel=True, kind='compute', accent=True,
     stroke='#DB9872', fill='#FFFCF9', band='#FCE5D5', title_color=ORANGE_INK)
path('M196 147.9 H235.4 V151', ORANGE_INK, .56, tip='weight')
line(196, 161.8, 200, 161.8, STEEL, .76)
grid(200, 159.4, 10.45, 4.8, 3, 1, active=True)
path('M210.45 161.8 H214.35 V155.9 H219.5', INK, .57, tip='micro')
path('M214.35 161.8 V166.65 H219.5', INK, .57, tip='micro')
for yc, label in ((157.25, 'Folded Src'), (166.65, 'Fed. Head')):
    box(219.5, yc-4.9, 33.6, 9.8, '#E4F0F9', BLUE_LINE, 1.5)
    text(236.3, yc+2.22, label, fill=STEEL)
    line(253.1, yc, 257.5, yc, STEEL, .54, tip='micro')
    grid(258.1, yc-2.3, 9.4, 4.6, 3, 1)
    line(267.5, yc, 271, yc, STEEL, .54)
tex(233.5, 177.2, r'O(B_{\mathrm{chunk}}\!\cdot\!C)')
text(233.5, 185.0, '1.67 GiB peak', HEAD, bold=True, fill=ORANGE_INK)
end()

card('b-fusion', 'in-flight', 289, 131, 63, 57.25, 'In-Flight Fusion', novel=True,
     stroke=BLUE_LINE, fill=WHITE, band='#DDEDF9', title_color=STEEL)
text(315.7, 149.55, 'Weighted logits', fill=MUTED)
verdict(345.7, 147.9)
path('M289 155.9 H299.8 L304.5 159.45', INK, .56)
path('M289 166.65 H299.8 L304.5 164.35', INK, .56)
dot(308.1, 161.9, 4.25, BLUE, STEEL)
text(308.1, 164.12, '\u03a3', bold=True, fill=STEEL)
line(312.5, 161.9, 317.9, 161.9, INK, .64, tip='micro')
path('M317.9 156.65 H341.7 L344.7 161.9 L341.7 167.15 H317.9 Z', BLUE_LINE, .58, fill=BLUE)
text(330.75, 164.05, 'argmax', bold=True, fill=STEEL)
line(344.7, 161.9, 352, 161.9, STEEL, .61)
text(320.5, 176.3, '41.59 s (\u221258.1%)', HEAD, bold=True, fill=TEAL_INK)
text(320.5, 184.4, '312/312 @ 4 GiB', HEAD, bold=True, fill=TEAL_INK)
end()

nodes.append(dict(id='b-labels', parent='folded-panel', label='uint8', role='novel', kind='port',
                  order=len(nodes), panel='folded'))
group(id='n:b-labels', data_kind='node', data_role='novel', data_parent='folded-panel')
box(362, 147.2, 23, 29.4, WHITE, BLUE_LINE, 2.0)
for x, fill, stroke in ((368.5, '#BCD9EF', STEEL), (373.5, '#FCE5D5', ORANGE), (378.5, MINT, TEAL)):
    dot(x, 154.4, 1.52, fill, stroke)
text(373.5, 165.2, 'uint8', bold=True, fill=STEEL)
text(373.5, 172.6, '1 B', fill=MUTED)
end()
end()

summary = [
    ('Peak VRAM \u00b7 ScanNet200', '19.61 \u2192 1.67 GiB (11.7\u00d7)'),
    ('Feature I/O \u00b7 ScanNet++', '336.3 \u2192 0 GB'),
    ('Streaming \u00b7 ScanNet++', '1.54\u00d7 speedup'),
    ('Label flips \u00b7 ScanNet200', '2 / 49.54M points'),
]
group(id='a:benchmarks', data_kind='annotation')
box(3, 200.0, 386, 17.7, MINT, '#78AB9F', 4.1)
for i, (label, value) in enumerate(summary):
    x = 3+96.5*i
    if i:
        line(x, 203.4, x, 214.4, '#9BBDB3', .58)
    text(x+48.25, 206.9, label, fill=TEAL_INK)
    text(x+48.25, 214.55, value, HEAD, bold=True, fill=TEAL_INK)
end()
svg.append('</svg>')

spec = {
    'meta': {
        'id': 'hcis-fig2-vector', 'title': 'Native prototype and SGCA versus FedFold-3D streaming',
        'system': {'name': 'FedFold-3D', 'one_liner': 'On-GPU folding, scoring, and fusion without host feature readback.'},
        'family': 'systems', 'kind': 'mechanism', 'figure_kind': 'comparison', 'template': 'mechanism',
        'mechanism': {'group': 'comparison', 'base': 'flowchart', 'arrangement': 'panels-column'},
        'column': 'single', 'width_pt': W, 'max_height_pt': H, 'panels': 2, 'direction': 'left-right',
        'palette': 'pastel-regions', 'font': 'helvetica', 'step_markers': 'none', 'language': 'en', 'version': 1,
        'notes': 'Full-width HCIS canvas is 392 pt. Dashed lines mark PCIe only. Pictograms are schematic.',
    },
    'panels': [dict(id='native', label='Native Prototype + Offline SGCA', panel_label='(a)', axis='alternatives', order=0),
               dict(id='folded', label='FedFold-3D', panel_label='(b)', axis='alternatives', order=1)],
    'containers': containers, 'nodes': nodes, 'edges': edges,
    'annotations': [dict(id='benchmarks', text='Four metrics grouped by dataset', kind='label')],
}
(OUT/'fig2.svg').write_text('\n'.join(svg)+'\n', encoding='utf-8')
(OUT/'spec.json').write_text(json.dumps(spec, indent=2)+'\n', encoding='utf-8')
