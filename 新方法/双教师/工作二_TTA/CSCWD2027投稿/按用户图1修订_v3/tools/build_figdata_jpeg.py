"""Rebuild the figure payload as compact JPEG image objects in one data file."""
import hashlib
import io
import json
import textwrap
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG1 = ROOT / 'fig1.png'
QUAL = ROOT.parent / '图表加强_v2/figure_work/qualitative_a1/qualitative.png'


def jpeg_object(path, width, quality, name, macro):
    with Image.open(path) as src:
        image = src.convert('RGB')
        if image.width != width:
            height = round(image.height * width / image.width)
            image = image.resize((width, height), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality, optimize=True, progressive=False)
        jpeg = buffer.getvalue()
        w, h = image.size
    assert jpeg[:2] == b'\xff\xd8'
    hexdata = '\n'.join(textwrap.wrap(jpeg.hex().upper() + '>', 120))
    display = 504 * h / w
    code = r'''\begingroup
\pdfcompresslevel=0
\immediate\pdfobj stream attr{
/Type /XObject /Subtype /Image /Width @W@ /Height @H@
/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode
}{@HEX@}
\xdef\@NAME@Object{\the\pdflastobj}
\endgroup
\newcommand{\@MACRO@}{%
\raisebox{0pt}[@D@ bp][0pt]{\makebox[504bp][l]{%
\pdfliteral{q 504 0 0 @D@ 0 0 cm /@NAME@ Do Q}}}}
'''
    values = {'@W@': str(w), '@H@': str(h), '@D@': f'{display:.6f}',
              '@NAME@': name, '@MACRO@': macro, '@HEX@': hexdata}
    for key, value in values.items():
        code = code.replace(key, value)
    return code, {'pixels': [w, h], 'jpeg_bytes': len(jpeg), 'jpeg_sha256': hashlib.sha256(jpeg).hexdigest(),
                  'display_bp': [504, display], 'effective_dpi': round(w / (504 / 72))}


def main():
    blocks, info = [], {}
    for tag, path, width, quality, name, macro in [
        ('figure1', FIG1, 2100, 95, 'UserFigOne', 'userfigoneimage'),
        ('qualitative', QUAL, 2100, 92, 'QualScene', 'qualitativeimage')]:
        code, meta = jpeg_object(path, width, quality, name, macro)
        blocks.append(code)
        info[tag] = dict(meta, source=str(path.resolve()), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    resources = (r'\edef\AllFigureResources{\the\pdfpageresources\space /XObject << '
                 r'/UserFigOne \UserFigOneObject\space 0 R /QualScene \QualSceneObject\space 0 R >>}' '\n'
                 r'\expandafter\pdfpageresources\expandafter{\AllFigureResources}' '\n')
    payload = '\n'.join(blocks) + '\n' + resources
    assert payload.count(r'\pdfobj') == 2
    out = ROOT / 'split'
    assert not (out / 'figdata.tex').exists() or True
    target = out / 'figdata.tex'
    if target.exists():
        raise SystemExit('figdata.tex already exists; use a fresh directory')
    target.open('x', encoding='utf-8', newline='\n').write(payload)
    receipt = {'figdata_bytes': target.stat().st_size,
               'figdata_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
               'images': info, 'encoding': 'JPEG (DCTDecode) image XObjects, hex stream, lossless container'}
    (ROOT / 'verification' / 'figdata_jpeg_a1.json').open('x', encoding='utf-8').write(
        json.dumps(receipt, ensure_ascii=False, indent=2))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
