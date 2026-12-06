"""Build the Figure-1-led revision with exactly 20 verified references."""
import hashlib
import io
import json
import re
import struct
import textwrap
import zlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / '图表加强_v2'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract_block(text, kind, label):
    for m in re.finditer(r'\\begin\{' + re.escape(kind) + r'\}.*?\\end\{' + re.escape(kind) + r'\}', text, re.S):
        if r'\label{' + label + '}' in m.group():
            return m.group()
    raise ValueError('Missing block: ' + label)


def image_object(path, name, macro):
    with Image.open(path) as src:
        if 'A' in src.getbands():
            rgba = src.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, 'white')
            bg.alpha_composite(rgba)
            image = bg.convert('RGB')
        else:
            image = src.convert('RGB')
        width, height = image.size
        pixel_sha = sha(image.tobytes())
        stream = io.BytesIO()
        image.save(stream, format='PNG', optimize=True)
    png = stream.getvalue()
    pos, idat = 8, []
    while pos < len(png):
        length = struct.unpack('>I', png[pos:pos + 4])[0]
        kind = png[pos + 4:pos + 8]
        payload = png[pos + 8:pos + 8 + length]
        if kind == b'IHDR':
            assert struct.unpack('>IIBBBBB', payload) == (width, height, 8, 2, 0, 0, 0)
        elif kind == b'IDAT':
            idat.append(payload)
        pos += length + 12
    payload = b''.join(idat)
    assert len(zlib.decompress(payload)) == (width * 3 + 1) * height
    wrapped = '\n'.join(textwrap.wrap(payload.hex().upper() + '>', 120))
    displayheight = 504 * height / width
    obj = r'''\begingroup
\pdfcompresslevel=0
\immediate\pdfobj stream attr{
/Type /XObject /Subtype /Image /Width @W@ /Height @H@
/ColorSpace /DeviceRGB /BitsPerComponent 8
/Filter [/ASCIIHexDecode /FlateDecode]
/DecodeParms [null << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns @W@ >>]
}{@DATA@}
\xdef\@NAME@Object{\the\pdflastobj}
\endgroup
\newcommand{\@MACRO@}{%
\raisebox{0pt}[@DH@ bp][0pt]{\makebox[504bp][l]{%
\pdfliteral{q 504 0 0 @DH@ 0 0 cm /@NAME@ Do Q}}}}
'''
    for key, value in {'@W@': str(width), '@H@': str(height), '@DATA@': wrapped,
                       '@DH@': f'{displayheight:.6f}', '@NAME@': name, '@MACRO@': macro}.items():
        obj = obj.replace(key, value)
    return obj, {'file': str(path.resolve()), 'sha256': sha(path.read_bytes()),
                 'pixels': [width, height], 'rgb_pixel_sha256': pixel_sha,
                 'encoded_idat_sha256': sha(payload), 'display_width_bp': 504,
                 'display_height_bp': displayheight}


def main():
    old_bytes = (OLD / 'main.tex').read_bytes()
    assert sha(old_bytes) == '273d8cf23893a93e84229f6e58184f133542b1d9539f632b03372fd629d053a1'
    old = old_bytes.decode('utf-8')
    body = (ROOT / 'body.tex').read_text(encoding='utf-8')
    tables = {k: extract_block(old, kind, label) for k, kind, label in [
        ('MAIN_TABLE', 'table*', 'tab:main'), ('ABLATION_TABLE', 'table*', 'tab:ablation'),
        ('CAPACITY_TABLE', 'table', 'tab:capacity')]}
    tables['ABLATION_TABLE'] = re.sub(
        r'\\caption\{.*?\}\s*\\label\{tab:ablation\}',
        lambda m: r'\caption{Support-side component ablation: weighted out-of-fold NLL ($\downarrow$), averaged over five registrations. Class and Scene indicate balancing in ridge fitting; all rows retain the same validation weights and folds. Temp. and Fusion indicate temperature calibration and source-probability fusion. Scores are the criterion used for support-side selection.}' + '\n' + r'\label{tab:ablation}',
        tables['ABLATION_TABLE'], count=1, flags=re.S)
    for marker, table in tables.items():
        body = body.replace('%%' + marker + '%%', table)
    gains = (OLD / 'paired_gains.tikz').read_text(encoding='utf-8')
    body = body.replace('%%GAINS%%', r'\resizebox{\textwidth}{!}{%' + '\n' + gains + '\n}')
    qual = OLD / 'figure_work/qualitative_a1/qualitative.png'
    fig_code, fig_info = image_object(ROOT / 'fig1.png', 'UserFigOne', 'userfigoneimage')
    qual_code, qual_info = image_object(qual, 'QualScene', 'qualitativeimage')
    resources = r'''\edef\AllFigureResources{\the\pdfpageresources\space /XObject << /UserFigOne \UserFigOneObject\space 0 R /QualScene \QualSceneObject\space 0 R >>}
\expandafter\pdfpageresources\expandafter{\AllFigureResources}
'''
    body = body.replace('%%IMAGE_OBJECTS%%', fig_code + qual_code + resources)
    bib_body = old.split(r'\begin{thebibliography}', 1)[1].split(r'\end{thebibliography}', 1)[0]
    bib = {m.group(1): m.group(2).strip() for m in re.finditer(
        r'\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\Z)', bib_body, re.S)}
    assert len(bib) == 12
    added = json.loads((ROOT / 'verified_additional_references.json').read_text(encoding='utf-8'))
    assert len(added) == 8 and not (set(bib) & set(added))
    bib.update({k: v['tex'] for k, v in added.items()})
    order = []
    for group in re.findall(r'\\cite\{([^}]+)\}', body):
        for key in group.split(','):
            if key not in order:
                order.append(key)
    assert len(order) == 20 and set(order) == set(bib)
    refs = [r'\begin{thebibliography}{20}']
    for key in order:
        refs.extend([r'\bibitem{' + key + '}', bib[key]])
    refs.append(r'\end{thebibliography}')
    references = '\n'.join(refs) + '\n'
    body = body.replace('%%REFERENCES%%', references)
    assert not re.search(r'%%[A-Z_]+%%', body)
    labels = re.findall(r'\\label\{([^}]+)\}', body)
    refs_used = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', body)
    assert len(labels) == len(set(labels)) and set(refs_used) <= set(labels)
    assert body.count(r'\begin{figure*}') == 3
    assert body.count(r'\begin{table*}') == 2 and body.count(r'\begin{table}[') == 1
    assert body.count('Method &') == 1
    body.encode('ascii')
    for name, content in [('main.tex', body), ('references.tex', references)]:
        with (ROOT / name).open('x', encoding='utf-8', newline='\n') as f:
            f.write(content)
    original_pdf = ROOT / 'fig1.pdf'
    assert sha(original_pdf.read_bytes()) == '280a9911857fab47f14e37c0a4b966ca9c362bd3eb07bb581de2c8cc4c1b2818'
    receipt = {'source_sha256': sha(body.encode()), 'previous_source_sha256': sha(old_bytes),
               'reference_count': 20, 'reference_order': order, 'added_verified_references': added,
               'user_figure_pdf_sha256': sha(original_pdf.read_bytes()),
               'method_image': fig_info, 'qualitative_image': qual_info,
               'figures': 3, 'tables': 3, 'numeric_tables_unchanged': True,
               'manuscript_structure': ['Introduction', 'Support setup', 'Balanced ridge',
                   'Calibrate and refit', 'Query inference', 'Experiments', 'Conclusion'],
               'image_embedding': 'lossless RGB PNG predictor within PDF image objects; no external upload or shell escape',
               'gpu_work_started': False}
    with (ROOT / 'verification/assembly_a1.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'added_verified_references'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
