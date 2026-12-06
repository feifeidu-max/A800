"""Render one authored design as editable draw.io/SVG and vector PDF/PNG."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET


def drawio(spec, output):
    doc = ET.Element('mxfile', host='app.diagrams.net', version='24.7.17')
    diagram = ET.SubElement(doc, 'diagram', name='跨域适应与评价', id='cross-domain-method')
    model = ET.SubElement(diagram, 'mxGraphModel', dx='1320', dy='880', grid='1', gridSize='10',
                          page='1', pageScale='1', pageWidth='1320', pageHeight='880')
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', id='0')
    ET.SubElement(root, 'mxCell', id='1', parent='0')
    shapes = {n['id']: n for n in spec['nodes']}
    count = dict(panels=0, nodes=0, labels=0, connectors=0, rasters=0)
    def box(identifier, bounds, text, style):
        cell = ET.SubElement(root, 'mxCell', id=identifier, value=text, style=style, vertex='1', parent='1')
        x, y, w, h = bounds
        ET.SubElement(cell, 'mxGeometry', x=str(x), y=str(y), width=str(w), height=str(h), attrib={'as':'geometry'})
    def label(identifier, bounds, text, size, bold=False, align='center', color='#17324d'):
        box(identifier, bounds, text,
            'text;html=0;whiteSpace=wrap;overflow=hidden;align=%s;verticalAlign=middle;fontFamily=SimHei;fontSize=%s;fontColor=%s;fontStyle=%d;' %
            (align, size, color, 1 if bold else 0))
        count['labels'] += 1
    for panel in spec['panels']:
        box(panel['id'], panel['box'], '', 'rounded=1;arcSize=3;fillColor=%s;strokeColor=#dce4eb;' % panel['fill'])
        count['panels'] += 1
    for edge in spec['connectors']:
        points = edge['points']
        style = 'edgeStyle=none;rounded=0;strokeColor=#516a82;strokeWidth=1.8;endArrow=%s;endFill=1;dashed=%d;' % (
            'block' if edge.get('arrow') else 'none', int(edge.get('dashed', False)))
        attrs = dict(id=edge['id'], value='', edge='1', parent='1')
        for kind, prefix, point in [('source','exit',points[0]),('target','entry',points[-1])]:
            node_id = edge.get(kind)
            if node_id:
                attrs[kind] = node_id
                x, y, w, h = shapes[node_id]['box']
                style += '%sX=%.6f;%sY=%.6f;%sPerimeter=0;' % (prefix, (point[0]-x)/w, prefix, (point[1]-y)/h, prefix)
        attrs['style'] = style
        cell = ET.SubElement(root, 'mxCell', **attrs)
        geometry = ET.SubElement(cell, 'mxGeometry', relative='1', attrib={'as':'geometry'})
        if not edge.get('source'):
            ET.SubElement(geometry, 'mxPoint', x=str(points[0][0]), y=str(points[0][1]), attrib={'as':'sourcePoint'})
        if not edge.get('target'):
            ET.SubElement(geometry, 'mxPoint', x=str(points[-1][0]), y=str(points[-1][1]), attrib={'as':'targetPoint'})
        if len(points) > 2:
            array = ET.SubElement(geometry, 'Array', attrib={'as':'points'})
            for x, y in points[1:-1]:
                ET.SubElement(array, 'mxPoint', x=str(x), y=str(y))
        count['connectors'] += 1
    for node in spec['nodes']:
        box(node['id'], node['box'], '', 'rounded=1;arcSize=12;fillColor=%s;strokeColor=#7a90a5;strokeWidth=1.4;' % node['fill'])
        count['nodes'] += 1
        x,y,w,h = node['box']
        size = 16.5 if node.get('note') else 18
        line_height = 25
        total = len(node['lines'])*line_height
        for i, line in enumerate(node['lines']):
            label(node['id']+'_text_'+str(i), [x+8, y+(h-total)/2+i*line_height, w-16, line_height],
                  line, size, bold=i==0 and not node.get('note'))
    for panel in spec['panels']:
        x,y,w,h=panel['box']
        label(panel['id']+'_title', [x+12,y+14,w-24,38], panel['title'], 21, True, 'left')
    for item in spec['labels']:
        label(item['id'], item['box'], item['text'], item['size'], item.get('weight')=='bold',
              'left', item.get('color','#17324d'))
    for edge in spec['connectors']:
        if edge.get('label'):
            item=edge['label']
            label(edge['id']+'_label', item['box'], item['text'], 16, color='#506477')
    ET.indent(doc, space='  ')
    ET.ElementTree(doc).write(output, encoding='utf-8', xml_declaration=True)
    return count


def render(spec, output, font_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import FT2Font
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from matplotlib.path import Path as PlotPath
    width,height=spec['canvas']['width'],spec['canvas']['height']
    font=FontProperties(fname=str(font_path))
    chars=set(''.join([item['text'] for item in spec['labels']] +
        [p['title'] for p in spec['panels']] + [line for n in spec['nodes'] for line in n['lines']] +
        [e['label']['text'] for e in spec['connectors'] if 'label' in e]))
    charmap=FT2Font(str(font_path)).get_charmap()
    missing=sorted(c for c in chars if not c.isspace() and ord(c) not in charmap)
    if missing:
        raise ValueError('Font lacks required glyphs: '+''.join(missing))
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(width/100,height/100),dpi=100,facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,width); ax.set_ylim(height,0); ax.axis('off')
    texts=[]
    def text_at(text,bounds,size,bold=False,left=False,color='#17324d'):
        x,y,w,h=bounds
        artist=ax.text(x if left else x+w/2, y+h/2, text, ha='left' if left else 'center',va='center',
            fontsize=size*.72,fontproperties=font,fontweight='bold' if bold else 'normal',color=color,
            linespacing=1.4,zorder=4)
        texts.append((artist,bounds,text))
    for panel in spec['panels']:
        x,y,w,h=panel['box']
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=14',
            facecolor=panel['fill'],edgecolor='#dce4eb',linewidth=1,zorder=0))
    for edge in spec['connectors']:
        points=edge['points']
        path=PlotPath(points,[PlotPath.MOVETO]+[PlotPath.LINETO]*(len(points)-1))
        if edge.get('arrow'):
            patch=FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=14,
                linewidth=1.5,color='#516a82',linestyle='--' if edge.get('dashed') else '-',zorder=1)
            ax.add_patch(patch)
        else:
            ax.plot([p[0] for p in points],[p[1] for p in points],color='#516a82',linewidth=1.5,zorder=1)
    for node in spec['nodes']:
        x,y,w,h=node['box']
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=10',
            facecolor=node['fill'],edgecolor='#7a90a5',linewidth=1,zorder=2))
        size=16.5 if node.get('note') else 18
        line_height=25
        total=len(node['lines'])*line_height
        for i,line in enumerate(node['lines']):
            text_at(line,[x+8,y+(h-total)/2+i*line_height,w-16,line_height],size,
                    bold=i==0 and not node.get('note'))
    for panel in spec['panels']:
        x,y,w,h=panel['box']
        text_at(panel['title'],[x+12,y+14,w-24,38],21,True,True)
    for item in spec['labels']:
        text_at(item['text'],item['box'],item['size'],item.get('weight')=='bold',True,item.get('color','#17324d'))
    for edge in spec['connectors']:
        if 'label' in edge:
            item=edge['label'];text_at(item['text'],item['box'],16,color='#506477')
    with warnings.catch_warnings():
        warnings.filterwarnings('error',message='Glyph .* missing from font')
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        overflows=[]
        for artist,bounds,text in texts:
            measured=artist.get_window_extent(renderer)
            x,y,w,h=bounds
            if measured.width > w+1 or measured.height > h+1:
                overflows.append(dict(text=text,measured=[measured.width,measured.height],bounds=bounds))
        if overflows:
            raise ValueError('Text exceeds planned geometry: '+json.dumps(overflows,ensure_ascii=False))
        for extension in ('svg','pdf','png'):
            fig.savefig(output/('方法结构.'+extension),dpi=spec['canvas']['export_dpi'],facecolor='white')
    plt.close(fig)
    return dict(renderer='matplotlib '+matplotlib.__version__,font=str(font_path),font_family=font.get_name(),
                glyph_coverage=True,text_bounds_checked=len(texts),visual_review='pending')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--design',required=True)
    ap.add_argument('--font',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    output=Path(args.out).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    spec=json.loads(Path(args.design).read_text(encoding='utf-8'))
    output.mkdir(parents=True,exist_ok=False)
    rendered=render(spec,output,Path(args.font).resolve())
    counts=drawio(spec,output/'方法结构.drawio')
    report=dict(schema='cross_domain_method_figure_export_v1',scientific_message=spec['scientific_message'],
        design_sha256=hashlib.sha256(Path(args.design).read_bytes()).hexdigest(),
        renderer=rendered,editable_objects=counts,backend=spec['backend'],
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Structure/glyph checks passed; independent visual review remains required.')
    with (output/'export_report.json').open('x',encoding='utf-8') as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
