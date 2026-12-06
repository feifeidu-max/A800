"""Rasterize the two new English figure PDFs and pack them as ASCII-only PDFs."""
import sys
from pathlib import Path

import pymupdf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from png_to_ascii_pdf import build  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '按模块润色_v13'
OUT = ROOT / '中文版_v4'

JOBS = [('registration_gains.pdf', 400), ('qualitative_comparison.pdf', 300)]
for name, dpi in JOBS:
    doc = pymupdf.open(str(SRC / name))
    assert doc.page_count == 1
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi)
    png = OUT / (Path(name).stem + '_raster.png')
    Image.frombytes('RGB', (pix.width, pix.height), pix.samples).save(png)
    info = build(png, OUT / name)
    print({'source': name, 'dpi': dpi, **info, 'page_pt': [page.rect.width, page.rect.height]})
