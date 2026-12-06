"""Repaint HCIS Fig. 2 in the Fig. 1 palette without moving any objects."""

import json
from pathlib import Path

from lxml import etree

OUT = Path(__file__).resolve().parents[1]
BASE = OUT.parent / 'hcis_fig2_reconstruction_20261204'
SVG = '{http://www.w3.org/2000/svg}'
PAINT = {'fill', 'stroke', 'data-fill'}
PALETTE = {
    # Fig. 1 ink, blue-gray scaffolding, and matrix palette.
    '#192B40': '#183047', '#334155': '#183047', '#611D2D': '#183047',
    '#2B5B84': '#577C99', '#5185AA': '#7E93A7', '#185D97': '#387FAD',
    '#DFEFFA': '#EFF5FA', '#DFF1FC': '#EFF5FA', '#EDF7FC': '#F5F9FC',
    '#ECF7FE': '#FDFEFF', '#EBF7FD': '#F2F7FC', '#ABC9DB': '#B7C9D8',
    '#BADDF3': '#AFCFE7', '#DCF0FE': '#EAF3F9', '#A9D2ED': '#8DBAD9',
    '#C3E2F6': '#B4D4EA', '#E0ECF5': '#E3EFF8', '#F3F9FC': '#F2F7FC',
    '#9DB4C8': '#C5DEF0', '#65B3DF': '#387FAD', '#22699A': '#577C99',
    # Fig. 1 trust warning and its pale red family.
    '#D94848': '#A36660', '#9C2636': '#A5433E', '#B73544': '#A5433E',
    '#C8354B': '#B59B98', '#C8677B': '#C7AAA5', '#CD3F45': '#965C56',
    '#EE6A70': '#BC9691', '#623F4A': '#896760', '#FCE2E8': '#FBF7F6',
    '#FCE8EC': '#FAEFED', '#FDEEF1': '#FFFAF8', '#FEE2E6': '#FAE9E7',
    '#F7B5BE': '#E5C3BD', '#FBCDD3': '#F1DAD6', '#F8E4EA': '#FAECE8',
    '#F2B8C8': '#E5C3BD', '#F9D9E3': '#F2DCD7',
    # Fig. 1 rust-orange compute accent and muted green for results.
    '#AF481F': '#A94F28', '#A34018': '#743D22', '#D96B27': '#A94F28',
    '#FDF0E6': '#FFFCF8', '#FFF9F4': '#FCF6ED', '#FFF8F3': '#FFFBF6',
    '#EDB36C': '#EAC797', '#F2AD61': '#BE702C', '#AB5622': '#8C694A',
    '#08584D': '#235F55', '#2A8C82': '#6F9D93', '#147D53': '#235F55',
    '#DCF5EE': '#EEF7F3', '#59C19D': '#2D876D', '#1C7D67': '#235F55',
    '#65A975': '#8EAF9D', '#20613E': '#557C6C', '#276442': '#527562',
    '#F2C867': '#DBC18F',
}


def structure(tree):
    return [(e.tag, e.text, e.tail, {k: v for k, v in e.attrib.items() if k not in PAINT})
            for e in tree.iter()]


tree = etree.parse(str(BASE / 'fig2.svg'), etree.XMLParser(resolve_entities=False, no_network=True))
geometry = structure(tree)
changed = 0
for element in tree.iter():
    parent = element.getparent()
    parent_id = parent.get('id', '') if parent is not None else ''
    is_tab = parent is not None and parent.get('data-symbol') == 'domain-tab'
    warning_card = parent_id in {'n:a-tensor', 'n:a-readback', 'n:a-sgca'}
    blue_card = parent_id in {'n:a-features', 'n:b-features', 'n:b-fusion'}
    for key, value in list(element.attrib.items()):
        if key not in PAINT:
            continue
        repaint = PALETTE.get(value, value)
        if element.tag == SVG + 'path' and key == 'fill':
            if warning_card and value == '#B73544':
                repaint = '#FAE9E7'
            if blue_card and value == '#2B5B84':
                repaint = '#DCEAF6'
        if element.tag == SVG + 'text' and key == 'fill' and value == '#FFFFFF':
            if warning_card:
                repaint = '#843E39'
            elif blue_card or is_tab:
                repaint = '#183047'
        if is_tab and element.tag == SVG + 'rect':
            if key == 'fill':
                repaint = '#E3EFF8'
            elif key == 'stroke':
                repaint = '#7E93A7'
        if key == 'stroke':
            if value == '#9C2636':
                repaint = '#98635E'
            elif parent_id in {'c:folded-panel', 'c:in-flight'} and value == '#2B5B84':
                repaint = '#7E93A7'
        if repaint != value:
            element.set(key, repaint)
            changed += 1

assert changed > 250 and structure(tree) == geometry
(OUT / 'fig2.svg').write_bytes(etree.tostring(tree, encoding='UTF-8') + b'\n')
spec = json.loads((BASE / 'spec.json').read_text(encoding='utf-8'))
spec['meta']['notes'] += (' Palette aligned to the HCIS Fig. 1 publication artwork; only paint attributes changed. '
                         'Pale reddish gray marks the legacy trouble spots and deep rust marks the new computation.')
(OUT / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
print(f'{changed} paint attributes recolored; SVG geometry, text, and connectivity unchanged.')
