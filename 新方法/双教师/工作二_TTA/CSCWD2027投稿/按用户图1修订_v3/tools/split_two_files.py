"""Emit two small image-data files plus a text-only main file."""
import hashlib
import io
import json
import textwrap
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'split2'
OUT.mkdir(exist_ok=False)


def jpeg_object(path, width, quality, name, macro):
    with Image.open(path) as src:
        image = src.convert('RGB')
        if image.width != width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=quality, optimize=True)
        jpeg = buf.getvalue()
        w, h = image.size
    hexdata = '\n'.join(textwrap.wrap(jpeg.hex().upper() + '>', 120))
    display = 504 * h / w
    code = (r'\begingroup' '\n'
            r'\pdfcompresslevel=0' '\n'
            r'\immediate\pdfobj stream attr{' '\n'
            r'/Type /XObject /Subtype /Image /Width @W@ /Height @H@' '\n'
            r'/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode' '\n'
            r'}{@HEX@}' '\n'
            r'\xdef\@NAME@Object{\the\pdflastobj}' '\n'
            r'\endgroup' '\n'
            r'\edef\@NAME@Res{\the\pdfpageresources\space /XObject << /@NAME@ \@NAME@Object\space 0 R >>}' '\n'
            r'\expandafter\pdfpageresources\expandafter{\@NAME@Res}' '\n'
            r'\newcommand{\@MACRO@}{%' '\n'
            r'\raisebox{0pt}[@D@ bp][0pt]{\makebox[504bp][l]{%' '\n'
            r'\pdfliteral{q 504 0 0 @D@ 0 0 cm /@NAME@ Do Q}}}}' '\n')
    for key, val in {'@W@': str(w), '@H@': str(h), '@D@': f'{display:.6f}',
                     '@NAME@': name, '@MACRO@': macro, '@HEX@': hexdata}.items():
        code = code.replace(key, val)
    return code, {'pixels': [w, h], 'jpeg_bytes': len(jpeg), 'display_bp': [504, display],
                  'effective_dpi': round(w / 7)}


fig1_code, fig1_meta = jpeg_object(ROOT / 'fig1.png', 2100, 95, 'UserFigOne', 'userfigoneimage')
qual_code, qual_meta = jpeg_object(ROOT.parent / '图表加强_v2/figure_work/qualitative_a1/qualitative.png',
                                   2100, 92, 'QualScene', 'qualitativeimage')
(OUT / 'fig1data.tex').open('x', encoding='utf-8', newline='\n').write(fig1_code)
(OUT / 'qualdata.tex').open('x', encoding='utf-8', newline='\n').write(qual_code)

text = (ROOT / 'main.tex').read_text(encoding='utf-8')
start = text.index('\\begingroup')
body_at = text.index('\\begin{document}')
small = (text[:start].rstrip('\n') + '\n\\input{fig1data}\n\\input{qualdata}\n\n' + text[body_at:])
assert '\\pdfobj' not in small and small.count('\\bibitem{') == 20
(OUT / 'main.tex').open('x', encoding='utf-8', newline='\n').write(small)

receipt = {name: {'bytes': (OUT / name).stat().st_size,
                  'sha256': hashlib.sha256((OUT / name).read_bytes()).hexdigest()}
           for name in ('main.tex', 'fig1data.tex', 'qualdata.tex')}
receipt['images'] = {'figure1': fig1_meta, 'qualitative': qual_meta}
(ROOT / 'verification' / 'split2_receipt.json').open('x', encoding='utf-8').write(
    json.dumps(receipt, ensure_ascii=False, indent=2))
print(json.dumps(receipt, ensure_ascii=False, indent=2))
