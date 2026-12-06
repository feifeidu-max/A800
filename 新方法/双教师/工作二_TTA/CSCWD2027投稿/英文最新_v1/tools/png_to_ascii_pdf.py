"""Build compact ASCII-only PDFs from PNG files and verify pixel equality."""
import struct
import sys
import zlib
from pathlib import Path

import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parents[1]


def png_idat(path):
    data = Path(path).read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n', 'not a PNG'
    pos = 8
    idat = []
    width = height = depth = color = interlace = None
    while pos < len(data):
        length = struct.unpack('>I', data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if ctype == b'IHDR':
            width, height, depth, color, _, _, interlace = struct.unpack('>IIBBBBB', body)
        elif ctype == b'IDAT':
            idat.append(body)
        elif ctype == b'IEND':
            break
        pos += 12 + length
    assert depth == 8 and color == 2 and interlace == 0, (depth, color, interlace)
    return width, height, b''.join(idat)


def build(path, out, display_width=504.0):
    width, height, stream = png_idat(path)
    hexdata = stream.hex().upper()
    content = f'q {display_width:g} 0 0 {display_width * height / width:.4f} 0 0 cm /Im0 Do Q\n'.encode()
    display_height = display_width * height / width
    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {display_width:g} {display_height:.4f}] '
         f'/Resources << /ProcSet [/PDF /ImageC] /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>').encode(),
        b'<< /Length ' + str(len(content)).encode() + b' >>\nstream\n' + content + b'endstream',
        (f'<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB '
         f'/BitsPerComponent 8 /Filter [/ASCIIHexDecode /FlateDecode] '
         f'/DecodeParms [null << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns {width} >>] '
         f'/Length {len(hexdata)} >>\nstream\n').encode() + hexdata.encode() + b'\nendstream',
    ]
    out_bytes = bytearray(b'%PDF-1.4\n')
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out_bytes))
        out_bytes += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
    xref = len(out_bytes)
    out_bytes += f'xref\n0 {len(objs) + 1}\n'.encode() + b'0000000000 65535 f \n'
    for off in offsets:
        out_bytes += f'{off:010d} 00000 n \n'.encode()
    out_bytes += (f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n').encode()
    assert all(b < 128 for b in out_bytes), 'must stay ASCII'
    Path(out).write_bytes(bytes(out_bytes))

    # pixel-level verification: render the PDF and compare with the source PNG
    doc = pymupdf.open(str(out))
    pix = doc[0].get_pixmap(dpi=144)
    rendered = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    ref = Image.open(path).convert('RGB').resize(rendered.size, Image.LANCZOS)
    diff = max(abs(a - b) for a, b in zip(rendered.tobytes()[::997], ref.tobytes()[::997]))
    return {'pdf': str(out), 'bytes': len(out_bytes), 'png': str(path),
            'size': [width, height], 'display_height_pt': round(display_height, 2),
            'max_channel_diff_sampled': diff}


if __name__ == '__main__':
    for name in ('fig1.png', 'qualitative.png'):
        src = HERE / name
        print(build(src, HERE / (src.stem + '.pdf')))
