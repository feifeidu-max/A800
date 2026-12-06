from pathlib import Path
import shutil
import subprocess
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


def xml_child(parent, tag):
    child = parent.find(qn(tag))
    if child is None:
        child = OxmlElement(tag)
        parent.append(child)
    return child


def style_font(style, name, size, bold=False):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().rFonts
    for key in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
        fonts.set(qn('w:' + key), name)
    for key in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
        if qn('w:' + key) in fonts.attrib:
            del fonts.attrib[qn('w:' + key)]


def style(d, name, size, bold, top, bottom, align, keep=False):
    try:
        s = d.styles[name]
    except KeyError:
        s = d.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style_font(s, 'Times New Roman', size, bold)
    pf = s.paragraph_format
    pf.space_before, pf.space_after = Pt(top), Pt(bottom)
    pf.line_spacing = 1.3
    pf.first_line_indent = Pt(0)
    pf.alignment = align
    pf.keep_with_next = keep
    pf.widow_control = True
    return s


def format_doc(src, dest, table_layout=None):
    d = Document(src)
    for sect in d.sections:
        sect.page_width, sect.page_height = Mm(210), Mm(297)
        sect.top_margin, sect.bottom_margin = Mm(24), Mm(24)
        sect.left_margin, sect.right_margin = Mm(25.4), Mm(25.4)
        sect.header_distance, sect.footer_distance = Mm(10), Mm(12)
        footer = sect.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        f = OxmlElement('w:fldSimple')
        f.set(qn('w:instr'), 'PAGE')
        footer._p.append(f)
    j, l, c = (WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER)
    style(d, 'Normal', 11, False, 0, 5, j)
    style(d, 'Body Text', 11, False, 0, 5, j)
    style(d, 'First Paragraph', 11, False, 0, 5, j)
    style(d, 'Title', 20, True, 0, 11, c, True)
    for level, sz in [(1, 13), (2, 12), (3, 11)]:
        style(d, f'Heading {level}', sz, True, 10 if level < 3 else 7, 4, l, True)
    style(d, 'Manuscript Metadata', 10, False, 0, 4, c, True)
    style(d, 'Result Caption', 10, False, 6, 4, l, True)
    style(d, 'Figure Caption', 10, False, 1, 6, l)
    style(d, 'Academic Table Cell', 9.5, False, 0, 0, l)
    st = style(d, 'Numbered Bibliography', 10.5, False, 0, 2, l)
    st.paragraph_format.line_spacing = 1.18
    st.paragraph_format.left_indent = Mm(8)
    st.paragraph_format.first_line_indent = Mm(-8)
    st.paragraph_format.tab_stops.add_tab_stop(Mm(8))
    d.core_properties.author = ''
    d.core_properties.subject = 'PDCAT 2026 extension | SI2026-06'
    d.core_properties.keywords = 'indoor IoT; edge computing; 3D point cloud segmentation; few-shot learning'
    seen_reference_header = False
    prev = None
    for p in d.paragraphs:
        text = p.text.strip()
        if p.style.name in ('Heading 2', 'Heading 3'):
            if text == 'References':
                seen_reference_header = True
            if p.style.name == 'Heading 2':
                p.style = d.styles['Heading 1']
            else:
                p.style = d.styles['Heading 2']
        if text.startswith('Research article') or text.startswith('Author and affiliation information'):
            p.style = d.styles['Manuscript Metadata']
        if text.startswith('Table ') and '. ' in text[:13]:
            p.style = d.styles['Result Caption']
        if text.startswith('Figure 1.'):
            p.style = d.styles['Figure Caption']
            if prev is not None:
                prev.paragraph_format.keep_with_next = True
        if p._p.xpath('.//w:drawing'):
            p.alignment = c
            p.paragraph_format.keep_with_next = True
        if seen_reference_header and text.startswith('[') and '] ' in text[:6]:
            p.style = d.styles['Numbered Bibliography']
            for run in p.runs:
                if '] ' in run.text[:6]:
                    run.text = run.text.replace('] ', ']\t', 1)
                    break
        prev = p
    col_pct = table_layout or ([.39, .1525, .1525, .1525, .1525], [.37, .21, .42], [.25, .19, .29, .27], [.44, .14, .14, .14, .14])
    for idx, table in enumerate(d.tables):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        cols = col_pct[idx]
        for i, col in enumerate(table.columns):
            col.width = Mm(159.2 * cols[i])
        tpr = table._tbl.tblPr
        xm = xml_child(tpr, 'w:tblCellMar')
        for side, width in [('top', '50'), ('left', '70'), ('bottom', '50'), ('right', '70')]:
            x = xml_child(xm, 'w:' + side)
            x.set(qn('w:w'), width)
            x.set(qn('w:type'), 'dxa')
        borders = xml_child(tpr, 'w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            edge = xml_child(borders, 'w:' + side)
            edge.set(qn('w:val'), 'single' if side in ('top', 'bottom') else 'nil')
            edge.set(qn('w:sz'), '8')
            edge.set(qn('w:color'), '333333')
        for ri, row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            xml_child(trpr, 'w:cantSplit')
            if ri == 0:
                xml_child(trpr, 'w:tblHeader')
            for ci, cell in enumerate(row.cells):
                cell.width = Mm(159.2 * cols[ci])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if ri == 0:
                    tcpr = cell._tc.get_or_add_tcPr()
                    line = xml_child(xml_child(tcpr, 'w:tcBorders'), 'w:bottom')
                    line.set(qn('w:val'), 'single')
                    line.set(qn('w:sz'), '4')
                    line.set(qn('w:color'), '696969')
                for p in cell.paragraphs:
                    p.style = d.styles['Academic Table Cell']
                    p.alignment = c if ci and (len(cols) != 3 or ci != 2) else l
                    p.paragraph_format.keep_with_next = ri < (len(table.rows) - 1)
                    for r in p.runs:
                        if ri == 0 or table_layout is None:
                            r.bold = ri == 0
    assert len(d.tables) == 4 and len(d.inline_shapes) == 1
    with dest.open('xb') as f:
        d.save(f)


def main():
    base = Path(sys.argv[1]).resolve()
    name = 'HCIS_PDCAT_IoT_Manuscript_v2'
    raw = base / 'review/conversion_v2_raw.docx'
    final = base / (name + '.docx')
    if raw.exists() or final.exists():
        raise FileExistsError('Fresh conversion is required')
    command = [shutil.which('pandoc') or 'pandoc', '--from=markdown', '--to=docx',
               '--resource-path=.', '--metadata=lang:en-US', name + '.md', '-o', str(raw)]
    subprocess.run(command, cwd=base, check=True)
    format_doc(raw, final)
    print(final.name)


if __name__ == '__main__':
    main()
