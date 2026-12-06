#!/usr/bin/env python3
"""Generate the editable SVG and matching TikZ from one coordinate list."""
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 504, 210
COLORS = {
    "ink": "#22343b", "muted": "#536870", "divider": "#cbd8da",
    "source": "#5d7d91", "sourcebg": "#eef3f6", "sourceborder": "#9cafbb",
    "teal": "#137c73", "tealbg": "#e9f5f1", "tealborder": "#85bbad",
    "amber": "#936325", "amberbg": "#fff7e9", "amberborder": "#d3b580",
    "white": "#ffffff", "dotgray": "#83969b",
}
SVG = []
TEX = []


def num(n):
    return f"{n:g}"


def c(name):
    return COLORS[name]


def group_begin(identifier, kind, **attrs):
    attributes = " ".join(f'data-{key.replace("_", "-")}="{escape(str(value), quote=True)}"' for key, value in attrs.items())
    SVG.append(f'<g id="{identifier}" data-kind="{kind}" {attributes}>')


def group_end():
    SVG.append('</g>')


def rect(x, y, width, height, fill, stroke=None, sw=0.6, radius=1.8):
    border = f' stroke="{c(stroke)}" stroke-width="{num(sw)}"' if stroke else ''
    SVG.append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(width)}" height="{num(height)}" rx="{num(radius)}" fill="{c(fill)}"{border}/>')
    opts = [f'fill=sg{fill}', f'rounded corners={num(radius)}pt']
    opts += [f'draw=sg{stroke}', f'line width={num(sw)}pt'] if stroke else ['draw=none']
    TEX.append(f'\\path[{",".join(opts)}] ({num(x)},{num(y)}) rectangle ({num(x+width)},{num(y+height)});')


def line(points, color, sw=0.7, arrow=False):
    d = ' '.join(('M' if i == 0 else 'L') + f'{num(x)} {num(y)}' for i, (x, y) in enumerate(points))
    marker = f' marker-end="url(#arrow-{color})"' if arrow else ''
    SVG.append(f'<path d="{d}" fill="none" stroke="{c(color)}" stroke-width="{num(sw)}" stroke-linecap="round" stroke-linejoin="round"{marker}/>')
    coords = ' -- '.join(f'({num(x)},{num(y)})' for x, y in points)
    a = ',->,>=latex' if arrow else ''
    TEX.append(f'\\draw[draw=sg{color},line width={num(sw)}pt{a}] {coords};')


def edge(identifier, source, target, points, color='source', sw=0.75):
    group_begin('e:' + identifier, 'edge', **{'from': source, 'to': target, 'edge_kind': 'data'})
    line(points, color, sw, True)
    group_end()


def circle(x, y, radius, fill, stroke=None, sw=0.45):
    border = f' stroke="{c(stroke)}" stroke-width="{num(sw)}"' if stroke else ''
    SVG.append(f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(radius)}" fill="{c(fill)}"{border}/>')
    s = f',draw=sg{stroke},line width={num(sw)}pt' if stroke else ',draw=none'
    TEX.append(f'\\path[fill=sg{fill}{s}] ({num(x)},{num(y)}) circle[radius={num(radius)}pt];')


def tex_escape(value):
    values = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}'}
    return ''.join(values.get(ch, ch) for ch in value)


def text(x, y, value, size=7, color='ink', anchor='start', bold=False, svg_inner=None, tex_inner=None):
    weight = ' font-weight="bold"' if bold else ''
    inside = escape(value) if svg_inner is None else svg_inner
    SVG.append(f'<text x="{num(x)}" y="{num(y)}" font-size="{num(size)}" fill="{c(color)}" text-anchor="{anchor}"{weight}>{inside}</text>')
    tanchor = {'start': 'base west', 'middle': 'base', 'end': 'base east'}[anchor]
    content = tex_escape(value) if tex_inner is None else tex_inner
    font = f'\\sffamily\\fontfamily{{phv}}\\selectfont\\fontsize{{{num(size)}pt}}{{{num(size*1.2)}pt}}\\selectfont'
    if bold:
        font += r'\bfseries'
    TEX.append(f'\\node[anchor={tanchor},inner sep=0pt,outer sep=0pt,text=sg{color},font={{{font}}}] at ({num(x)},{num(y)}) {{{content}}};')


def annotation(identifier, draw):
    group_begin('a:' + identifier, 'annotation')
    draw()
    group_end()


def scene_cards():
    group_begin('n:support', 'node', role='external', label='outside')
    text(7, 29, 'Human-labeled', bold=True)
    text(7, 38, 'support', bold=True)
    rect(21, 46, 37, 24, 'white', 'sourceborder', 0.55, 1.5)
    for x, y, color in [(30,58,'dotgray'), (36,61,'teal'), (42,56,'dotgray'), (48,62,'source'), (53,56,'dotgray'), (32,65,'dotgray')]:
        circle(x, y, 1.05, color)
    rect(12, 58, 37, 24, 'white', 'sourceborder', 0.55, 1.5)
    for x, y, color in [(20,71,'dotgray'), (25,76,'teal'), (30,69,'dotgray'), (35,75,'source'), (41,70,'teal'), (44,77,'dotgray'), (33,79,'dotgray')]:
        circle(x, y, 1.05, color)
    text(8, 94, 'base + novel', color='muted')
    group_end()


def sample_query():
    group_begin('n:query', 'node', role='external', label='outside')
    text(7, 150, 'Query scene', bold=True)
    rect(11, 157, 45, 35, 'white', 'sourceborder', 0.55, 1.5)
    for x, y in [(17,164),(22,160),(25,168),(30,164),(36,160),(43,164),(49,160),
                 (16,172),(21,178),(27,173),(33,169),(38,176),(44,171),(50,178),
                 (18,186),(25,182),(31,187),(37,183),(45,187),(50,183)]:
        circle(x, y, 1.05, 'dotgray')
    group_end()


def output_scene():
    group_begin('n:output', 'node', role='novel', label='outside')
    text(449, 150, 'Base + novel', bold=True)
    rect(454, 157, 43, 35, 'white', 'sourceborder', 0.55, 1.5)
    pts = [(459,164,'source'),(465,160,'source'),(468,168,'teal'),(474,164,'teal'),(480,160,'source'),(487,164,'source'),(492,160,'dotgray'),
           (459,172,'source'),(464,178,'source'),(470,173,'teal'),(476,169,'teal'),(481,176,'teal'),(487,171,'source'),(492,178,'source'),
           (461,186,'dotgray'),(468,182,'source'),(474,187,'teal'),(480,183,'teal'),(488,187,'source'),(492,183,'dotgray')]
    for x, y, color in pts:
        circle(x, y, 1.05, color)
    group_end()


def model(identifier, x, y, label):
    group_begin('n:' + identifier, 'node', role='existing')
    rect(x, y, 80, 18, 'sourcebg', 'sourceborder')
    text(x+40, y+11.55, label, color='ink', anchor='middle')
    group_end()


def generate():
    SVG.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" font-family="\'TeX Gyre Heros\', \'Helvetica Neue\', Helvetica, Arimo, Arial, sans-serif" font-size="7" data-spec="cscwd-support-readout-overview" data-spec-version="1">')
    SVG.append('<title>Support-guided readout for frozen indoor 3D perception</title>')
    SVG.append('<desc>Schematic support setup and query inference with a frozen source model, balanced ridge readout, support-side out-of-fold calibration and joint prediction.</desc>')
    SVG.append('<defs>')
    for name in ('source', 'teal', 'amber'):
        SVG.append(f'<marker id="arrow-{name}" markerWidth="4.5" markerHeight="4.5" refX="4" refY="2.25" orient="auto" markerUnits="userSpaceOnUse"><path d="M 0 0 L 4.5 2.25 L 0 4.5 z" fill="{c(name)}"/></marker>')
    SVG.append('</defs>')
    TEX.extend(['% Generated from the same coordinate list as fig.svg.', '% Requires only the standard tikz package (no additional TikZ libraries).', r'\begingroup'])
    for name, value in COLORS.items():
        TEX.append(f'\\definecolor{{sg{name}}}{{HTML}}{{{value[1:].upper()}}}')
    TEX.extend([r'\begin{tikzpicture}[x=1pt,y=-1pt,line cap=round,line join=round]', r'\path[use as bounding box] (0,0) rectangle (504,210);'])

    # The connector list is the single geometry source for SVG and TikZ.
    edge('support-to-encoder','support','support-encoder',[(58,53),(76,53)])
    edge('support-to-balance','support','balance',[(58,49),(70,49),(70,22),(190,22),(190,42)],'teal')
    edge('support-encoder-to-head','support-encoder','support-head',[(116,62),(116,75)])
    edge('support-features','support-encoder','balance',[(156,53),(184,53)])
    edge('balanced-folds','balance','folds',[(273,67),(288,67)],'teal',0.85)
    edge('support-source-probs','support-head','folds',[(156,84),(169,84),(169,105),(284,105),(284,87),(288,87)])
    edge('selection','folds','select-refit',[(389,67),(402,67)],'amber',0.85)
    edge('full-support-refit','balance','select-refit',[(267,42),(267,25),(396,25),(396,77),(402,77)],'teal')
    edge('selected-readout','select-refit','readout',[(430,96),(430,122),(233,122),(233,155)],'teal')
    edge('selected-mixture','select-refit','fusion',[(480,96),(480,140),(407,140),(407,150)],'amber')
    edge('query-to-encoder','query','query-encoder',[(56,164),(76,164)])
    edge('query-encoder-to-head','query-encoder','query-head',[(116,173),(116,184)])
    edge('query-features','query-encoder','readout',[(156,164),(184,164)])
    edge('query-source-probs','query-head','fusion',[(156,193),(363,193),(363,176),(369,176)])
    edge('readout-probs','readout','fusion',[(281,165),(369,165)],'teal',0.85)
    edge('joint-output','fusion','output',[(443,169),(454,169)],'teal',0.85)

    scene_cards()
    model('support-encoder',76,44,'Encoder (frozen)')
    model('support-head',76,75,'Source head (frozen)')

    group_begin('n:balance','node',role='novel')
    rect(184,42,89,54,'tealbg','tealborder')
    text(193,55,'Class')
    text(224,55,'1/C',svg_inner='1/<tspan font-style="italic">C</tspan>',tex_inner=r'$1/C$')
    text(193,68,'Scene')
    text(224,68,'1/(C R_c)',svg_inner='1/(<tspan font-style="italic">C R</tspan><tspan dy="1.4" font-size="6">c</tspan><tspan dy="-1.4">)</tspan>',tex_inner=r'$1/(C R_c)$')
    text(193,81,'Point')
    text(224,81,'1/(C R_c n_c,g)',svg_inner='1/(<tspan font-style="italic">C R</tspan><tspan dy="1.4" font-size="6">c</tspan><tspan dy="-1.4" font-style="italic"> n</tspan><tspan dy="1.4" font-size="6">c,g</tspan><tspan dy="-1.4">)</tspan>',tex_inner=r'$1/(C R_c n_{c,g})$')
    text(193,92,'weighted evidence',color='teal')
    group_end()

    group_begin('n:folds','node',role='novel')
    rect(288,42,101,54,'amberbg','amberborder')
    text(293,55,'Weighted ridge fits')
    text(293,68,'5-shot: physical-scene LOO')
    text(293,81,'1-shot: 2-fold points per class')
    text(293,92,'out-of-fold scores',color='amber')
    group_end()

    group_begin('n:select-refit','node',role='novel')
    rect(402,42,97,54,'amberbg','amberborder')
    text(407,55,'select gamma, T, alpha',svg_inner='select &#947;*, <tspan font-style="italic">T</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan><tspan dy="-1.4">, &#945;*</tspan>',tex_inner=r'select $\gamma^*, T_{\gamma^*}, \alpha^*$')
    text(407,68,'refit W on all supports',svg_inner='refit <tspan font-style="italic">W</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan><tspan dy="-1.4"> on all supports</tspan>',tex_inner=r'refit $W_{\gamma^*}$ on all supports')
    text(407,81,'only if alpha > 0',svg_inner='only if &#945;* &gt; 0',tex_inner=r'only if $\alpha^*>0$')
    text(407,92,'else use source only',color='amber')
    group_end()

    sample_query()
    model('query-encoder',76,155,'Encoder (frozen)')
    model('query-head',76,184,'Source head (frozen)')

    group_begin('n:readout','node',role='novel')
    rect(184,155,97,27,'tealbg','tealborder')
    text(233,164,'Calibrated readout',bold=True,anchor='middle')
    text(233,174,'softmax(x W / T)',anchor='middle',svg_inner='softmax(<tspan font-style="italic">x W</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan><tspan dy="-1.4"> / </tspan><tspan font-style="italic">T</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan><tspan dy="-1.4">)</tspan>',tex_inner=r'$\mathrm{softmax}(x W_{\gamma^*}/T_{\gamma^*})$')
    group_end()

    group_begin('n:fusion','node',role='novel')
    rect(369,150,74,37,'tealbg','tealborder')
    text(406,159,'Probability fusion',anchor='middle',bold=True)
    text(406,170,'source: 1 - alpha',anchor='middle',svg_inner='source: 1 - &#945;*',tex_inner=r'source: $1-\alpha^*$')
    text(406,181,'readout: alpha',anchor='middle',svg_inner='readout: &#945;*',tex_inner=r'readout: $\alpha^*$')
    group_end()
    output_scene()

    annotation('support-phase',lambda: (text(7,10,'SUPPORT SETUP',size=8,bold=True),text(89,10,'once per registration',color='muted')))
    annotation('query-phase',lambda: (text(7,136,'QUERY INFERENCE',size=8,bold=True),text(98,136,'shared across scenes',color='muted')))
    annotation('source-support-title',lambda: text(76,38,'Frozen source model',color='source',bold=True))
    annotation('source-query-title',lambda: text(76,150,'Same frozen model',color='source',bold=True))
    annotation('stage-one',lambda: text(199,38,'1  Balance',color='teal',bold=True))
    annotation('stage-two',lambda: text(288,38,'2  Support-side holdouts',color='amber',bold=True))
    annotation('stage-three',lambda: text(402,38,'3  Select + refit',color='amber',bold=True))
    annotation('support-labels',lambda: text(80,19,'labels + physical scene IDs',color='teal'))
    annotation('full-support',lambda: text(302,22,'all supports',color='teal'))
    annotation('support-source',lambda: text(187,102,'source probabilities',color='source'))
    annotation('query-source',lambda: text(197,189,'source probabilities',color='source'))
    annotation('readout-prob',lambda: text(289,160,'readout probabilities',color='teal'))
    annotation('selected-params',lambda: text(287,116,'W, T selected',color='teal',svg_inner='<tspan font-style="italic">W</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan><tspan dy="-1.4">, </tspan><tspan font-style="italic">T</tspan><tspan dy="1.4" font-size="6">&#947;*</tspan>',tex_inner=r'$W_{\gamma^*}, T_{\gamma^*}$'))
    annotation('selected-alpha',lambda: text(449,136,'alpha',color='amber',svg_inner='&#945;*',tex_inner=r'$\alpha^*$'))
    annotation('schematic',lambda: text(8,206,'Scene cards and points are schematic.',color='muted'))

    SVG.append('</svg>')
    TEX.extend([r'\end{tikzpicture}', r'\endgroup', ''])
    (HERE/'fig.svg').write_text('\n'.join(SVG)+'\n', encoding='utf-8')
    (HERE/'overview.tikz').write_text('\n'.join(TEX), encoding='utf-8')
    print('Wrote fig.svg and overview.tikz from one coordinate list.')


if __name__ == '__main__':
    generate()
