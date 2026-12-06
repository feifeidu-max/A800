"""Build one self-contained main.tex sized comfortably under Overleaf's document limit."""
import hashlib
import io
import json
import textwrap
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / 'split3/main.tex').read_text(encoding='utf-8')
head, rest = TEXT.split('\\begin{document}', 1)
# Drop the previous \input lines; images are embedded in this file.
head = head.split('\\input{fig1data}')[0].rstrip('\n')


def jpeg_object(path, width, quality, name, macro):
    with Image.open(path) as src:
        image = src.convert('RGB')
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=quality, optimize=True)
        data = buf.getvalue()
        w, h = image.size
    hexdata = '\n'.join(textwrap.wrap(data.hex().upper() + '>', 118))
    display = 504 * h / w
    code = ('\\begingroup\n\\pdfcompresslevel=0\n\\immediate\\pdfobj stream attr{\n'
            '/Type /XObject /Subtype /Image /Width @W@ /Height @H@\n'
            '/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/ASCIIHexDecode /DCTDecode]\n'
            '}{@HEX@}\n\\xdef\\@NAME@Object{\\the\\pdflastobj}\n\\endgroup\n'
            '\\edef\\@NAME@Res{\\the\\pdfpageresources\\space /XObject << /@NAME@ \\@NAME@Object\\space 0 R >>}\n'
            '\\expandafter\\pdfpageresources\\expandafter{\\@NAME@Res}\n'
            '\\newcommand{\\@MACRO@}{%\n\\raisebox{0pt}[@D@ bp][0pt]{\\makebox[504bp][l]{%\n'
            '\\pdfliteral{q 504 0 0 @D@ 0 0 cm /@NAME@ Do Q}}}}\n')
    for key, val in {'@W@': str(w), '@H@': str(h), '@D@': f'{display:.6f}',
                     '@NAME@': name, '@MACRO@': macro, '@HEX@': hexdata}.items():
        code = code.replace(key, val)
    return code, {'pixels': [w, h], 'jpeg_bytes': len(data), 'effective_dpi': round(w / 7)}


fig1, meta1 = jpeg_object(ROOT / 'fig1.png', 1700, 88, 'UserFigOne', 'userfigoneimage')
qual, meta2 = jpeg_object(ROOT.parent / '图表加强_v2/figure_work/qualitative_a1/qualitative.png',
                          1700, 88, 'QualScene', 'qualitativeimage')
doc = head + '\n\n' + fig1 + qual + '\n\\begin{document}' + rest
assert doc.count('\\begin{document}') == 1 and doc.count('\\end{document}') == 1
assert doc.count('\\bibitem{') == 20 and '\\input{fig1data}' not in doc
assert doc.count('\\pdfpageresources') == 4
out = ROOT / 'final_single'
out.mkdir(exist_ok=False)
(out / 'main.tex').open('x', encoding='utf-8', newline='\n').write(doc)
receipt = {'bytes': (out / 'main.tex').stat().st_size,
           'sha256': hashlib.sha256((out / 'main.tex').read_bytes()).hexdigest(),
           'images': {'figure1': meta1, 'qualitative': meta2}}
(ROOT / 'verification' / 'single_file_receipt.json').open('x', encoding='utf-8').write(
    json.dumps(receipt, ensure_ascii=False, indent=2))
print(json.dumps(receipt, ensure_ascii=False, indent=2))
