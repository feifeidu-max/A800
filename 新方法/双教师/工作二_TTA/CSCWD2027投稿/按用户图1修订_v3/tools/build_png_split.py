"""PNG+Flate image objects at moderate resolution (proven-rendering path)."""
import hashlib
import io
import json
import struct
import textwrap
import zlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'split4'
OUT.mkdir(exist_ok=False)


def png_object(path, width, name, macro):
    with Image.open(path) as src:
        image = src.convert('RGB')
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        w, h = image.size
        buf = io.BytesIO()
        image.save(buf, format='PNG', optimize=True)
        png = buf.getvalue()
    pos, idat = 8, []
    while pos < len(png):
        length = struct.unpack('>I', png[pos:pos + 4])[0]
        kind = png[pos + 4:pos + 8]
        chunk = png[pos + 8:pos + 8 + length]
        if kind == b'IHDR':
            assert struct.unpack('>IIBBBBB', chunk) == (w, h, 8, 2, 0, 0, 0)
        elif kind == b'IDAT':
            idat.append(chunk)
        pos += length + 12
    payload = b''.join(idat)
    assert len(zlib.decompress(payload)) == (w * 3 + 1) * h
    wrapped = '\n'.join(textwrap.wrap(payload.hex().upper() + '>', 118))
    display = 504 * h / w
    code = ('\\begingroup\n\\pdfcompresslevel=0\n\\immediate\\pdfobj stream attr{\n'
            '/Type /XObject /Subtype /Image /Width @W@ /Height @H@\n'
            '/ColorSpace /DeviceRGB /BitsPerComponent 8\n'
            '/Filter [/ASCIIHexDecode /FlateDecode]\n'
            '/DecodeParms [null << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns @W@ >>]\n'
            '}{@HEX@}\n\\xdef\\@NAME@Object{\\the\\pdflastobj}\n\\endgroup\n'
            '\\edef\\@NAME@Res{\\the\\pdfpageresources\\space /XObject << /@NAME@ \\@NAME@Object\\space 0 R >>}\n'
            '\\expandafter\\pdfpageresources\\expandafter{\\@NAME@Res}\n'
            '\\newcommand{\\@MACRO@}{%\n\\raisebox{0pt}[@D@ bp][0pt]{\\makebox[504bp][l]{%\n'
            '\\pdfliteral{q 504 0 0 @D@ 0 0 cm /@NAME@ Do Q}}}}\n')
    for key, val in {'@W@': str(w), '@H@': str(h), '@D@': f'{display:.6f}',
                     '@NAME@': name, '@MACRO@': macro, '@HEX@': wrapped}.items():
        code = code.replace(key, val)
    return code, {'pixels': [w, h], 'effective_dpi': round(w / 7)}


fig1, m1 = png_object(ROOT / 'fig1.png', 1400, 'UserFigOne', 'userfigoneimage')
qual, m2 = png_object(ROOT.parent / '图表加强_v2/figure_work/qualitative_a1/qualitative.png',
                      1400, 'QualScene', 'qualitativeimage')
(OUT / 'fig1data.tex').open('x', encoding='utf-8', newline='\n').write(fig1)
(OUT / 'qualdata.tex').open('x', encoding='utf-8', newline='\n').write(qual)
(OUT / 'main.tex').open('x', encoding='utf-8', newline='\n').write(
    (ROOT / 'split3/main.tex').read_text(encoding='utf-8'))
receipt = {n: {'bytes': (OUT / n).stat().st_size, 'sha256': hashlib.sha256((OUT / n).read_bytes()).hexdigest()}
           for n in ('main.tex', 'fig1data.tex', 'qualdata.tex')}
receipt['images'] = {'figure1': m1, 'qualitative': m2}
(ROOT / 'verification' / 'split4_receipt.json').open('x', encoding='utf-8').write(
    json.dumps(receipt, ensure_ascii=False, indent=2))
print(json.dumps(receipt, ensure_ascii=False, indent=2))
