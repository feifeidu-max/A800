"""Resize the official payment QR, composite onto white, inject as data URI."""
import base64
import io
import re
from pathlib import Path

import pymupdf

SRC = Path('C:/Ai/a800/新方法/双教师/pay_tmp.png')
FRAG = Path('D:/Users/feifei/.zcode/v2/visualizations/'
            'e60df2758a64bb4d6915d6c62300c8c639b087df8667dd90d6210480b2025ee7/'
            'pdcat-payment-qr.html')

pix = pymupdf.Pixmap(str(SRC))
print('src', pix.width, pix.height, 'n', pix.n, 'alpha', pix.alpha)
print('corner', pix.pixel(0, 0))

# flatten alpha onto white so the code stays scannable on any theme
if pix.alpha:
    pix = pymupdf.Pixmap(pix, 0)

target_w = 640
zoom = target_w / pix.width
mat = pymupdf.Matrix(zoom, zoom)
small = pymupdf.Pixmap(pix, pix.width, pix.height, None) if False else None

doc = pymupdf.open()
page = doc.new_page(width=pix.width, height=pix.height)
page.insert_image(page.rect, pixmap=pix)
out = pymupdf.open()
p2 = out.new_page(width=target_w, height=target_w * pix.height / pix.width)
p2.insert_image(p2.rect, pixmap=pix)
buf = p2.get_pixmap(dpi=72).tobytes('png')

# ensure opaque white background underneath
png = pymupdf.Pixmap(io.BytesIO(buf))
print('resized', png.width, png.height, 'alpha', png.alpha, 'bytes', len(buf))

uri = 'data:image/png;base64,' + base64.b64encode(buf).decode('ascii')
html = FRAG.read_text(encoding='utf-8')
old = re.search(r'src="(?:__QR_DATA_URI__|data:image/png;base64,[^"]*)"', html)
assert old, 'no placeholder and no existing data uri'
html = html[:old.start()] + 'src="' + uri + '"' + html[old.end():]
FRAG.write_text(html, encoding='utf-8', newline='\n')
print('fragment bytes', FRAG.stat().st_size)
