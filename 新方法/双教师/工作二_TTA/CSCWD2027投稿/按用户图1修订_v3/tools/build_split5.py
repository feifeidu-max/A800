"""Rebuild one combined figure-data file using the previously rendering code path."""
import hashlib
import io
import json
import struct
import textwrap
import zlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
QUAL = ROOT.parent / '图表加强_v2/figure_work/qualitative_a1/qualitative.png'


def image_object(path, width, objname, macro):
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
    data = b''.join(idat)
    assert len(zlib.decompress(data)) == (w * 3 + 1) * h
    hexdata = '\n'.join(textwrap.wrap(data.hex().upper() + '>', 120))
    display = 504 * h / w
    return (
        '\\begingroup\n'
        '\\pdfcompresslevel=0\n'
        '\\immediate\\pdfobj stream attr{\n'
        f'/Type /XObject /Subtype /Image /Width {w} /Height {h}\n'
        '/ColorSpace /DeviceRGB /BitsPerComponent 8\n'
        '/Filter [/ASCIIHexDecode /FlateDecode]\n'
        f'/DecodeParms [null << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns {w} >>]\n'
        '}{\n' + hexdata + '\n}\n'
        f'\\xdef\\{objname}Object{{\\the\\pdflastobj}}\n'
        '\\endgroup\n'
        f'\\newcommand{{\\{macro}}}{{%\n'
        f'\\raisebox{{0pt}}[{display:.6f}bp][0pt]{{\\makebox[504bp][l]{{%\n'
        f'\\pdfliteral{{q 504 0 0 {display:.6f} 0 0 cm /{objname} Do Q}}}}}}\n'
    ), {'pixels': [w, h], 'effective_dpi': round(w / 7)}


fig, meta1 = image_object(ROOT / 'fig1.png', 1400, 'FigOne', 'userfigoneimage')
qual, meta2 = image_object(QUAL, 1400, 'QualScene', 'qualitativeimage')
resources = ('\\pdfpageresources{\\the\\pdfpageresources /XObject << '
             '/FigOne \\FigOneObject\\space 0 R /QualScene \\QualSceneObject\\space 0 R >>}\n')
payload = fig + qual + resources

out = ROOT / 'split5'
out.mkdir(exist_ok=False)
(out / 'figdata.tex').open('x', encoding='utf-8', newline='\n').write(payload)
main = (ROOT / 'split3/main.tex').read_text(encoding='utf-8')
main = main.replace('\\input{fig1data}\n\\input{qualdata}', '\\input{figdata}')
assert '\\input{figdata}' in main and main.count('\\input{') == 1
(out / 'main.tex').open('x', encoding='utf-8', newline='\n').write(main)
receipt = {n: {'bytes': (out / n).stat().st_size, 'sha256': hashlib.sha256((out / n).read_bytes()).hexdigest()}
           for n in ('main.tex', 'figdata.tex')}
receipt['images'] = {'figure1': meta1, 'qualitative': meta2}
(ROOT / 'verification' / 'split5_receipt.json').open('x', encoding='utf-8').write(
    json.dumps(receipt, ensure_ascii=False, indent=2))
print(json.dumps(receipt, ensure_ascii=False, indent=2))
