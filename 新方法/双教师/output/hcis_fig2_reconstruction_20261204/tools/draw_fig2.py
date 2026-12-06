"""Draw the reference-matched HCIS Fig. 2, including its editable vectored icons."""

import json
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 392, 220.5
SMALL, HEAD, TITLE = 6, 6.5, 8.1
WHITE, INK, DARK = '#FFFFFF', '#334155', '#192B40'
STEEL, BLUE, BLUE_STROKE = '#2B5B84', '#ECF7FE', '#5185AA'
ICE, GRID_BLUE = '#DFF1FC', '#BADDF3'
RED, RED_DARK, RED_BAND = '#D94848', '#9C2636', '#B73544'
BLUSH, PINK = '#FCE2E8', '#FDEEF1'
ORANGE, ORANGE_DARK, ORANGE_BAND = '#D96B27', '#A34018', '#AF481F'
WARM, TEAL, TEAL_DARK = '#FDF0E6', '#2A8C82', '#08584D'
MINT, GREEN = '#DCF5EE', '#147D53'
FONT = "'TeX Gyre Heros', 'Helvetica Neue', Helvetica, Arimo, Arial, sans-serif"
image, containers, nodes, edges = [], [], [], []


def attrs(**values):
    def fmt(value):
        return f'{value:.3f}'.rstrip('0').rstrip('.') if isinstance(value, (int, float)) else escape(value, quote=True)
    return ' '.join(f'{key.replace("_", "-")}="{fmt(value)}"' for key, value in values.items() if value is not None)


def tag(name, **values):
    image.append(f'<{name} {attrs(**values)}/>')


def group(**values):
    image.append(f'<g {attrs(**values)}>')


def end():
    image.append('</g>')


def tile(x, y, w, h, fill, stroke=None, sw=.62, r=None):
    tag('rect', x=x, y=y, width=w, height=h, rx=r, fill=fill, stroke=stroke,
        stroke_width=sw if stroke else None)


def shape(d, color=INK, sw=.66, *, fill='none', head=None, dash=None):
    tag('path', d=d, fill=fill, stroke=color, stroke_width=sw if color else None,
        stroke_linecap='round', stroke_linejoin='round', stroke_dasharray=dash,
        marker_end=f'url(#{head})' if head else None)


def line(x, y, u, v, color=INK, sw=.66, **kwargs):
    shape(f'M {x:.3f} {y:.3f} L {u:.3f} {v:.3f}', color, sw, **kwargs)


def text(x, y, value, size=SMALL, *, bold=False, color=DARK, anchor='middle'):
    style = attrs(x=x, y=y, font_size=size, fill=color, text_anchor=anchor,
                  font_weight='700' if bold else None)
    image.append(f'<text {style}>{escape(value)}</text>')


def math(x, y, source, color=DARK):
    tag('g', data_symbol='tex', data_tex=source, data_x=x, data_y=y, data_size=SMALL,
        data_anchor='middle', data_fill=color)


def disc(x, y, r, fill, stroke=None, sw=.48):
    tag('circle', cx=x, cy=y, r=r, fill=fill, stroke=stroke, stroke_width=sw if stroke else None)


def container(cid, title, box, fill, stroke, sw=.67, r=4.2, *, parent=None, role='existing'):
    spec = dict(id=cid, label=title, kind='solid', role=role, order=len(containers), title_position='top-left')
    if parent:
        spec['parent'] = parent
    containers.append(spec)
    group(id=f'c:{cid}', data_kind='container', data_role=role, data_parent=parent)
    tile(*box, fill, stroke, sw, r)


def panel(cid, title, y, h, fill, stroke, ink, *, role='existing'):
    container(cid, title, (2.4, y, 387.2, h), fill, stroke, 1.22, 6.4, role=role)
    text(8.1, y+10.6, title, TITLE, bold=True, color=ink, anchor='start')
    end()


def tab(x, y, width, title):
    group(data_symbol='domain-tab')
    tile(x-width/2, y, width, 8.5, STEEL, WHITE, .44, 3.2)
    text(x, y+6.38, title, HEAD, bold=True, color=WHITE)
    end()


def card(nid, parent, box, title, band, fill, stroke, *, role='existing', kind='module'):
    x, y, w, _ = box
    panel_id = 'native' if nid.startswith('a-') else 'folded'
    nodes.append(dict(id=nid, parent=parent, label=title, role=role, kind=kind, order=len(nodes), panel=panel_id))
    delta = {'b-fold': 'folding-delta', 'b-gemm': 'readback-delta', 'b-fusion': 'fusion-delta'}.get(nid)
    group(id=f'n:{nid}', data_kind='node', data_parent=parent, data_role=role, data_delta=delta)
    tile(*box, fill, stroke, .7, 3.7)
    shape(f'M {x} {y+9.3} V {y+3.7} Q {x} {y} {x+3.7} {y} H {x+w-3.7} '
          f'Q {x+w} {y} {x+w} {y+3.7} V {y+9.3} Z', None, fill=band)
    text(x+w/2, y+7.06, title, HEAD, bold=True, color=WHITE)


def edge(eid, src, dst, label, *, weight='main', from_side='right', to_side='left'):
    panel_id = 'native' if src.startswith('a-') else 'folded'
    edges.append(dict(id=eid, **{'from': src, 'to': dst}, label=label, kind='data', weight=weight,
                      from_side=from_side, to_side=to_side, panel=panel_id))
    group(id=f'e:{eid}', data_kind='edge', data_from=src, data_to=dst, data_edge_kind='data')


def grid(x, y, w, h, cols, rows, *, fill=GRID_BLUE, stroke=STEEL, accent='#DCF0FE'):
    group(data_symbol='matrix-grid')
    cw, rh = w/cols, h/rows
    tile(x, y, w, h, fill)
    for r in range(rows):
        for c in range(cols):
            if (3*r+2*c) % 5 < 2:
                tile(x+c*cw, y+r*rh, cw, rh, accent)
    for c in range(1, cols):
        line(x+c*cw, y, x+c*cw, y+h, stroke, .41)
    for r in range(1, rows):
        line(x, y+r*rh, x+w, y+r*rh, stroke, .41)
    tile(x, y, w, h, 'none', stroke, .61)
    end()


def tensor(x, y, w, h, depth_x, depth_y, n, layers):
    """Use a flat oblique mesh, not a measured volume."""
    group(data_symbol='tensor-wireframe')
    slope = w*.085

    def p(c, r, d):
        return (round(x+c*w+d*depth_x, 3), round(y+r*h+c*slope-d*depth_y, 3))

    def polygon(points, fill):
        tag('polygon', points=' '.join(f'{u},{v}' for u, v in points), fill=fill,
            stroke=RED_DARK, stroke_width=.74, stroke_linejoin='round')

    polygon([p(0,0,0), p(0,0,1), p(1,0,1), p(1,0,0)], '#FEE2E6')
    polygon([p(1,0,0), p(1,0,1), p(1,1,1), p(1,1,0)], '#F7B5BE')
    polygon([p(0,0,0), p(1,0,0), p(1,1,0), p(0,1,0)], '#FBCDD3')
    for i in range(1, n):
        a = i/n
        line(*p(a,0,0), *p(a,1,0), RED_DARK, .43)
        line(*p(0,a,0), *p(1,a,0), RED_DARK, .43)
        line(*p(a,0,0), *p(a,0,1), RED_DARK, .43)
        line(*p(1,a,0), *p(1,a,1), RED_DARK, .43)
    for j in range(1, layers):
        b = j/layers
        line(*p(0,0,b), *p(1,0,b), RED_DARK, .43)
        line(*p(1,0,b), *p(1,1,b), RED_DARK, .43)
    end()


def gauge():
    group(data_symbol='vram-gauge')
    shape('M 143.5 49.1 L 146 43.2 L 148.1 44.5 Z M 145 51.4 L 151.5 46.2 L 153.2 48.6 Z '
          'M 145.4 53.7 L 153.9 52.2 L 154 54.9 Z', None, fill=RED)
    text(156.8, 65.2, 'VRAM', bold=True)
    tile(144.2, 67.15, 24.9, 7.3, WHITE, INK, .85, .95)
    for i in range(10):
        tile(145.45+i*2.26, 68.4, 1.96, 4.8, RED if i < 9 else RED_DARK)
    end()


def dram():
    group(data_symbol='overflowing-dram')
    shape('M 225.5 76.1 V 70.7 H 227 V 67.5 H 225.5 V 61.4 Q 225.5 60 227 60 H 286 '
          'Q 287.5 60 287.5 61.4 V 67.5 H 286 V 70.7 H 287.5 V 76.1 Z', '#20613E', .91,
          fill='#65A975')
    tile(228.3, 72.9, 56.3, 3.2, '#276442')
    for start, count in [(229, 9), (255.8, 10)]:
        for i in range(count):
            tile(start+i*2.82, 73.1, 1.93, 2.82, '#F2C867')
    for x in (230.5, 242.7, 254.9, 275.5):
        group(data_symbol='feature-block-stack')
        y, w, dx, dy, h = 50.1, 8.4, 3.8, 3.3, 17.7
        shape(f'M {x} {y} l {dx} {-dy} h {w} l {-dx} {dy} Z', '#623F4A', .58, fill='#F8E4EA')
        shape(f'M {x+w} {y} l {dx} {-dy} v {h} l {-dx} {dy} Z', '#623F4A', .58, fill='#F2B8C8')
        tile(x, y, w, h, '#F9D9E3', '#623F4A', .58)
        for i in range(1, 6):
            yy = y+i*h/6
            shape(f'M {x} {yy} h {w} l {dx} {-dy}', '#623F4A', .39)
        end()
    for x in (268.6, 270.4, 272.2):
        disc(x, 56.7, .53, DARK)
    end()


def hourglass():
    group(data_symbol='hourglass')
    shape('M 336.6 48.2 H 355.4 V 50.1 C 355.4 55.2 350.8 57.6 347.6 60.1 '
          'C 345.85 61.4 345.85 62.65 347.6 63.95 C 350.8 66.55 355.4 69.2 355.4 74.3 '
          'V 75.2 H 336.6 V 74.3 C 336.6 69.2 341.2 66.55 344.4 63.95 '
          'C 346.15 62.65 346.15 61.4 344.4 60.1 C 341.2 57.6 336.6 55.2 336.6 50.1 Z',
          DARK, .9, fill='#FFF8F3')
    shape('M 339.5 54.1 H 352.5 C 351.5 57.2 348.0 58.6 346.4 60.5 V 67.5 L 352.9 72.8 '
          'H 339.1 L 345.6 67.5 V 60.5 C 344.0 58.6 340.5 57.2 339.5 54.1 Z', None, fill='#EDB36C')
    tile(334.9, 45.7, 22.2, 3.35, '#9DB4C8', DARK, .82, 1.55)
    tile(334.9, 73.7, 22.2, 3.35, '#9DB4C8', DARK, .82, 1.55)
    end()


def verdict(x, y, fail):
    group(data_symbol='failure' if fail else 'success')
    color = RED_BAND if fail else GREEN
    disc(x, y, 5.15 if fail else 4.6, color, WHITE, .52)
    d = (f'M {x-2.05} {y-2.05} l 4.1 4.1 M {x+2.05} {y-2.05} l -4.1 4.1' if fail
         else f'M {x-2.15} {y} l 1.58 1.62 l 2.9 -3.15')
    shape(d, WHITE, 1.23)
    end()


image.append(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}pt" height="{HEIGHT}pt" viewBox="0 0 {WIDTH} {HEIGHT}"
  font-family="{FONT}" font-size="{SMALL}" role="img" aria-labelledby="fig-title fig-desc" data-spec="hcis-fig2" data-spec-version="1">
<title id="fig-title">Native prototype and offline SGCA versus in-flight FedFold-3D</title>
<desc id="fig-desc">The conventional pipeline materializes a 3D tensor on GPU and separately sends original point features over PCIe for a second host pass. FedFold-3D folds prototype weights once and runs both chunked GEMMs, weighted fusion, and argmax on GPU. Only one-byte labels leave the GPU. The bottom strip compares memory, feature transfers, streaming speed, and prediction flips.</desc>
<defs>''')
for name, color, width, height in [('flow', INK, 3.8, 4.5), ('micro', INK, 2.35, 2.9),
                                    ('weights', ORANGE_DARK, 2.7, 3.3), ('stream', STEEL, 3.5, 3.8),
                                    ('pcie', '#185D97', 3.7, 4.9), ('dump', RED, 5.8, 10.3)]:
    image.append(f'<marker id="{name}" viewBox="0 0 6 6" refX="5.94" refY="3" markerWidth="{width}" '
                 f'markerHeight="{height}" markerUnits="userSpaceOnUse" orient="auto" preserveAspectRatio="none">'
                 f'<path d="M 0 0 L 6 3 L 0 6 Z" fill="{color}"/></marker>')
image.append('</defs>')
tile(0, 0, WIDTH, HEIGHT, WHITE)

native_title = '(a) Conventional Native Prototype + SGCA Pipeline (Memory & PCIe Cliff)'
folded_title = '(b) FedFold-3D: Algebraic Prototype Folding & In-Flight GPU Streaming (Ours)'

group(id='p:native', data_kind='panel')
panel('native-panel', native_title, 4.8, 100.4, BLUSH, '#C8354B', '#611D2D')
container('gpu-vram', 'GPU VRAM', (6.7, 24.8, 170.4, 77.0), '#DFEFFA', BLUE_STROKE, parent='native-panel')
tab(106, 20.2, 48, 'GPU VRAM')
end()
container('host-ram', 'Host CPU RAM', (212.25, 24.8, 173.2, 77.0), '#FCE8EC', '#C8677B', parent='native-panel')
tab(290, 20.2, 56, 'Host CPU RAM')
end()
group(id='a:native-pcie', data_kind='annotation', data_symbol='pcie-boundary')
line(195.6, 21.0, 195.6, 48.7, INK, .83, dash='2.4 2.4')
line(195.6, 72.3, 195.6, 102.8, INK, .83, dash='2.4 2.4')
end()

card('a-features', 'gpu-vram', (11, 32.7, 67, 64.3), 'Backbone Features', STEEL, BLUE, BLUE_STROKE)
grid(31.8, 44.8, 25.4, 34.5, 5, 7)
math(44.5, 85.8, r'H\in\mathbb{R}^{N\times D}')
text(44.5, 92.8, 'e.g., 3.4M pts (SC++)')
end()
card('a-tensor', 'gpu-vram', (99.1, 32.7, 72.4, 64.3), '3D Prototype Tensor', RED_BAND, PINK, RED, kind='compute')
tensor(103.7, 54, 25, 26.1, 12.9, 10.7, 5, 4)
gauge()
math(135.3, 86.85, r'O(N\cdot C\cdot D)\text{ alloc}')
text(135.3, 94.0, '19.61 GiB / OOM', HEAD, bold=True, color=RED_DARK)
end()
card('a-readback', 'host-ram', (220, 32.7, 72.2, 64.3), 'Host PCIe Readback', RED_BAND, PINK, RED, kind='store')
dram()
text(256.1, 85.8, '256-D feature dump')
text(256.1, 94.0, '336.3 GB (SC++)', HEAD, bold=True, color=RED_DARK)
end()
card('a-sgca', 'host-ram', (318, 32.7, 63.7, 64.3), 'Offline SGCA Head', RED_BAND, PINK, RED)
hourglass()
verdict(365.6, 63.5, True)
text(349.85, 85.8, '99.20 s (10 rooms)')
text(349.85, 94.0, '0/312 @ 4 GiB', HEAD, bold=True, color=RED_DARK)
end()

edge('native-expand', 'a-features', 'a-tensor', 'expand')
line(78.35, 65.15, 98.65, 65.15, INK, 1.32, head='flow')
text(88.5, 60.45, 'expand', bold=True)
end()
edge('native-dump', 'a-features', 'a-readback', 'D2H Dump / PCIe Bus', from_side='bottom')
# The pipe starts at a branch of H, not at the materialized tensor.
tile(208.9, 62, 7.35, 6.2, RED)
shape('M 44.5 97.25 V 99.45 H 174.4 V 65.1 H 219.8', RED, 1.05, head='dump')
tile(177.75, 59.6, 35.2, 11.0, '#CD3F45', RED_DARK, .87, 3.15)
tag('ellipse', cx=177.75, cy=65.1, rx=2.25, ry=5.5, fill='#EE6A70', stroke=RED_DARK, stroke_width=.87)
text(196.1, 67.5, 'PCIe Bus', HEAD, bold=True, color=WHITE)
text(195.6, 55, 'D2H Dump', HEAD, bold=True, color=RED_DARK)
end()
edge('native-pass', 'a-readback', 'a-sgca', '2nd pass')
line(292.7, 65.15, 317.55, 65.15, INK, 1.32, head='flow')
text(305.15, 60.45, '2nd pass', bold=True)
end()
end()

group(id='p:folded', data_kind='panel')
panel('folded-panel', folded_title, 109.65, 90.3, ICE, STEEL, DARK, role='novel')
container('in-flight', 'On-GPU In-Flight Boundary', (6.7, 129.8, 356.05, 67.7), '#EDF7FC', STEEL,
          parent='folded-panel', role='novel')
# The dashed right side is the only exit from the GPU.
tile(361.8, 131.85, 2.02, 63.55, ICE)
line(362.75, 132, 362.75, 195.2, STEEL, .83, dash='2.4 2.4')
tab(152.25, 125.5, 95, 'On-GPU In-Flight Boundary')
text(385.6, 127.9, 'PCIe (0 GB Feature I/O)', bold=True, anchor='end')
end()

card('b-features', 'in-flight', (11, 136.15, 67, 55.65), 'Backbone Features', STEEL, BLUE, BLUE_STROKE)
group(data_symbol='chunked-feature-slab')
for i in range(4):
    grid(31.6, 147.05+i*6.8, 25.8, 5.85, 5, 1,
         fill='#A9D2ED' if i == 1 else GRID_BLUE, accent='#C3E2F6' if i == 1 else '#DCF0FE')
    if i < 3:
        line(26.55, 153.34+i*6.8, 62.45, 153.34+i*6.8, STEEL, .42, dash='1.15 1.0')
end()
math(44.5, 181.4, r'H\in\mathbb{R}^{N\times D}')
math(44.5, 188.35, r'\text{Chunk }B_{\mathrm{chunk}}=16{,}384')
end()

card('b-fold', 'in-flight', (98.5, 136.15, 67.5, 55.65), 'Algebraic Folding', ORANGE_BAND, WARM, ORANGE,
     role='novel', kind='compute')
tensor(101.8, 156, 15.2, 17.1, 7.0, 5.45, 4, 3)
line(124.8, 163.35, 130.75, 163.35, INK, .92, head='micro')
math(145, 152.6, r'\widetilde{\mathbf W}_{\mathrm{fold}}\,(D\times C)')
grid(131.35, 156.25, 27.3, 14.15, 5, 3)
text(132.6, 181.4, 'Positive homogeneity')
math(132.6, 188.7, r'\Delta\mathrm{HM}=-5.1\times10^{-6}\,\text{pp}')
end()

card('b-gemm', 'in-flight', (189.5, 136.15, 81.1, 55.65), 'In-Flight Dual GEMM', ORANGE_BAND, WARM,
     ORANGE, role='novel', kind='compute')
group(data_symbol='dual-gemm')
line(189.9, 161.35, 192.1, 161.35, STEEL, .7)
grid(192.2, 159.5, 13.4, 3.7, 4, 1)
shape('M 205.8 161.35 H 208.9 V 154.25 H 213.6', INK, .64, head='micro')
shape('M 208.9 161.35 V 168.6 H 213.6', INK, .64, head='micro')
for cy, name in [(154.25, 'Folded Src'), (168.6, 'Fed Head')]:
    tile(214.1, cy-5.85, 33.8, 11.7, '#FFF9F4', DARK, .66, 1.8)
    text(231.0, cy-1, name, bold=True)
    text(231.0, cy+4.5, 'GEMM', bold=True)
    line(248.35, cy, 252.0, cy, INK, .66, head='micro')
    grid(252.45, cy-2, 13.4, 4, 4, 1)
    line(266.0, cy, 270.25, cy, INK, .66)
end()
math(230.05, 181.4, r'O(B_{\mathrm{chunk}}\cdot C)\text{ on GPU}')
text(230.05, 188.8, '1.67 GiB | 0 GB features', HEAD, bold=True, color=ORANGE_DARK)
end()

card('b-fusion', 'in-flight', (295, 136.15, 64.1, 55.65), 'In-Flight Fusion', STEEL, BLUE, BLUE_STROKE,
     role='novel', kind='compute')
group(data_symbol='weighted-adder-and-argmax')
shape('M 295.4 154.25 H 306.3 L 314.4 158.9', INK, .69, head='micro')
shape('M 295.4 168.6 H 306.3 L 314.4 163.65', INK, .69, head='micro')
math(313.0, 152.15, r'(1-\alpha)/T_{\rm src}')
math(309.25, 174.85, r'\alpha/T_{\rm fed}')
disc(319.1, 161.35, 5.2, '#F3F9FC', DARK, .78)
text(319.1, 164.1, '\u03a3', TITLE, bold=True)
line(324.35, 161.35, 330.2, 161.35, INK, .74, head='micro')
shape('M 330.45 156.0 H 349.45 L 352.45 161.35 L 349.45 166.7 H 330.45 Z', DARK, .69, fill='#E0ECF5')
text(340.5, 163.35, 'argmax', bold=True)
end()
verdict(352.8, 151.0, False)
text(327.05, 181.7, '41.59 s (\u221258.1%)', HEAD, bold=True, color=TEAL_DARK)
text(327.05, 188.8, '312/312 @ 4 GiB', HEAD, bold=True, color=TEAL_DARK)
end()

group(id='n:b-labels', data_kind='node', data_parent='folded-panel', data_role='existing')
tile(367.2, 152.1, 19.8, 29.6, '#EBF7FD', '#ABC9DB', .45, 2.1)
for x, fill, stroke in [(371.65, '#65B3DF', '#22699A'), (377.1, '#F2AD61', '#AB5622'),
                        (382.55, '#59C19D', '#1C7D67')]:
    disc(x, 161.35, 1.62, fill, stroke, .49)
text(377.1, 169.85, 'uint8', bold=True)
text(377.1, 176.5, '(1 B)')
end()
nodes.append(dict(id='b-labels', parent='folded-panel', label='uint8', role='existing', kind='port',
                  order=len(nodes), panel='folded'))

edge('folded-stream', 'b-features', 'b-gemm', 'stream')
shape('M 78.35 161.35 H 88.25 V 194.6 H 187.85 V 161.35 H 189.35', STEEL, .98, head='stream')
text(88.25, 157.75, 'stream', bold=True)
end()
edge('folded-weights', 'b-fold', 'b-gemm', '2D GEMM', weight='normal')
shape('M 166.4 154.85 H 178.8 V 146.95 H 231 V 148.17', ORANGE_DARK, .58, head='weights')
text(176.45, 164.2, '2D', bold=True, color=ORANGE_DARK)
text(176.45, 170.5, 'GEMM', bold=True, color=ORANGE_DARK)
end()
edge('folded-fuse', 'b-gemm', 'b-fusion', 'fuse + argmax')
line(270.95, 154.25, 294.6, 154.25, INK, .88, head='flow')
line(270.95, 168.6, 294.6, 168.6, INK, .88, head='flow')
text(282.75, 159.7, 'fuse +', bold=True)
text(282.75, 166.0, 'argmax', bold=True)
end()
edge('folded-output', 'b-fusion', 'b-labels', 'uint8 labels')
line(352.75, 161.35, 366.95, 161.35, '#185D97', .67, head='pcie')
end()
end()

group(id='a:summary', data_kind='annotation', data_symbol='metric-banner')
tile(3.25, 204.4, 385.5, 13.75, MINT, TEAL, .92, 4.25)
for x in (130.55, 215.5, 308.1):
    line(x, 207.3, x, 215.25, TEAL_DARK, .62)
for x, metric in [(66.9, 'Peak VRAM: 19.61 \u2192 1.67 GiB (11.7\u00d7)'),
                  (173.0, 'Feature I/O: 336.3 \u2192 0 GB'),
                  (261.8, 'SC++ Stream: 1.54\u00d7 faster'),
                  (348.25, 'Flips: 2 / 49.54M pts')]:
    text(x, 213.2, metric, HEAD, bold=True, color=TEAL_DARK)
end()
image.append('</svg>')

spec = {
    'meta': {
        'id': 'hcis-fig2', 'title': 'Native prototype and offline SGCA versus in-flight FedFold-3D',
        'system': {'name': 'FedFold-3D', 'one_liner': 'Fold weights once, stream features on GPU, and export labels only.'},
        'family': 'systems', 'kind': 'mechanism', 'figure_kind': 'comparison', 'template': 'mechanism',
        'mechanism': {'group': 'comparison', 'base': 'flowchart', 'arrangement': 'panels-column'},
        'column': 'single', 'width_pt': WIDTH, 'max_height_pt': HEIGHT, 'panels': 2, 'direction': 'left-right',
        'palette': 'pastel-regions', 'font': 'helvetica', 'step_markers': 'none', 'language': 'en', 'version': 1,
        'notes': 'The supplied 16:9 reference determines layout and palette. The cube is an oblique grid, not 3D rendering. Dashed dividers distinguish PCIe domains; fine dashes within the feature icon indicate chunk cuts. Folded weights and input chunks take separate paths. Pictograms are not to scale.'
    },
    'panels': [
        {'id': 'native', 'label': native_title, 'panel_label': '(a)', 'axis': 'alternatives', 'order': 0},
        {'id': 'folded', 'label': folded_title, 'panel_label': '(b)', 'axis': 'alternatives', 'order': 1},
    ],
    'containers': containers,
    'nodes': nodes,
    'edges': edges,
    'deltas': [
        {'id': 'folding-delta', 'panel': 'folded', 'target': 'b-fold', 'change': 'added',
         'note': 'Avoids materializing the broadcast prototype tensor.'},
        {'id': 'readback-delta', 'panel': 'folded', 'target': 'b-gemm', 'change': 'added',
         'note': 'Scores both heads on the device rather than reading back features.'},
        {'id': 'fusion-delta', 'panel': 'folded', 'target': 'b-fusion', 'change': 'added',
         'note': 'Fuses logits and takes argmax on GPU rather than adapting off-device.'},
    ],
}

(OUT / 'fig2.svg').write_text('\n'.join(image) + '\n', encoding='utf-8')
(OUT / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
