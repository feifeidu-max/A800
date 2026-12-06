"""Patch just the two text objects of the pinned CSCWD figure PDFs."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pikepdf
import pymupdf


LABEL_OBJECT = re.compile(
    rb"^q\n1 0 -?0 1 (?P<x>[\d.]+) (?P<y>[\d.]+) cm\n"
    rb"(?P<text>BT\n.*?\nET)\nQ(?=\n|$)", re.MULTILINE | re.DOTALL,
)
CASES = (
    ("registration_gains.pdf", "ba67eeb8c17ef6b802a67d4a732467d3b9b34dca80ee34953a50b5a51c413c14",
     "Dual teacher", "Dual teacher [19]", 354, 381, 9, 9, 128, (306, 0, 456, 16), 0),
    ("qualitative_comparison.pdf", "8a0949264d6b4e1352beab72526b6dbdaca9e2b23cf2551a076869bf80ceea66",
     "HOP3D + readout", "SGCA", 413.796875, 448.875, 8, 8.5, 237, (394, 0, 503, 15), 12),
)
TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES


def label_pdf(label, center, y, size, height):
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties

    with mpl.rc_context({"pdf.fonttype": 42}):
        figure = Figure(figsize=(505 / 72, height / 72))
        font = Path(os.environ["WINDIR"]) / "Fonts" / "arialbd.ttf"
        figure.text(center / 505, 1 - y / height, label, ha="center", va="center",
                    fontproperties=FontProperties(fname=font, size=size))
        buf = BytesIO()
        FigureCanvasPdf(figure).print_pdf(buf)
        return buf.getvalue()


def image_streams(page):
    return {key: (img.Width, img.Height, img.read_raw_bytes(),
                  img.SMask.read_raw_bytes() if "/SMask" in img else None)
            for key, img in page.Resources.XObject.items() if img.Subtype == "/Image"}


def label_span(page, label):
    span, = (s for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]
             for line in block["lines"] for s in line["spans"] if s["text"] == label)
    return span


def render(page, scale):
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)


def patch_and_verify(source, case):
    name, digest, old, new, old_x, center, y, size, height, box, image_count = case
    assert sha256(source).hexdigest() == digest, name
    with pikepdf.Pdf.open(BytesIO(source)) as pdf, pikepdf.Pdf.open(
        BytesIO(label_pdf(new, center, y, size, height))
    ) as donor:
        page, = pdf.pages
        donor_page, = donor.pages
        original = page.Contents.read_bytes()
        target, = (m for m in LABEL_OBJECT.finditer(original) if float(m["x"]) == old_x)
        other, = LABEL_OBJECT.finditer(donor_page.Contents.read_bytes())
        assert target["text"].count(b"/F1 ") == other["text"].count(b"/F1 ") == 1
        donor_font = donor_page.Resources.Font.F1
        assert str(donor_font.BaseFont).split("+")[-1] == str(page.Resources.Font.F1.BaseFont).split("+")[-1]
        assert "/FontFile2" in donor_font.DescendantFonts[0].FontDescriptor
        assert "/FLabel" not in page.Resources.Font
        page.Resources.Font["/FLabel"] = pdf.copy_foreign(donor_font)
        # Preserve the baseline, color commands, and every byte outside this text object.
        patch = (target[0][:target.start("x") - target.start()] + other["x"]
                 + b" " + target["y"] + b" cm\n"
                 + other["text"].replace(b"/F1 ", b"/FLabel ") + b"\nQ")
        revised = original[:target.start()] + patch + original[target.end():]
        images = image_streams(page)
        assert len(images) == image_count
        page.Contents.write(revised)
        buf = BytesIO()
        pdf.save(buf)
        result = buf.getvalue()

    with pikepdf.Pdf.open(BytesIO(result)) as checked:
        page, = checked.pages
        assert page.Contents.read_bytes() == revised
        assert image_streams(page) == images
        assert "/FontFile2" in page.Resources.Font.FLabel.DescendantFonts[0].FontDescriptor

    with pymupdf.open(stream=source, filetype="pdf") as before, pymupdf.open(
        stream=result, filetype="pdf"
    ) as after:
        original_page, = before
        patched_page, = after
        for key in ("rect", "mediabox", "cropbox", "trimbox", "bleedbox", "artbox", "rotation"):
            assert getattr(original_page, key) == getattr(patched_page, key)
        assert tuple(patched_page.rect)[2:] == (505, height)
        assert before.metadata == after.metadata
        assert original_page.get_text().count(old) == 1
        assert patched_page.get_text() == original_page.get_text().replace(old, new)
        assert original_page.get_drawings() == patched_page.get_drawings()
        span1, span2 = label_span(original_page, old), label_span(patched_page, new)
        for key in ("font", "size", "color", "flags"):
            assert span1[key] == span2[key], (name, key)
        assert abs(span1["origin"][1] - span2["origin"][1]) < 0.01
        assert abs((span2["bbox"][0] + span2["bbox"][2]) / 2 - center) < 0.15

        scale = 5
        px1, px2 = render(original_page, scale), render(patched_page, scale)
        shape = (px1.height, px1.width, px1.n)
        changed = np.any(np.frombuffer(px1.samples, dtype=np.uint8).reshape(shape) !=
                         np.frombuffer(px2.samples, dtype=np.uint8).reshape(shape), axis=2)
        yy, xx = np.nonzero(changed)
        extent = (xx.min() / scale, yy.min() / scale, (xx.max() + 1) / scale, (yy.max() + 1) / scale)
        assert box[0] <= extent[0] < extent[2] <= box[2] and box[1] <= extent[1] < extent[3] <= box[3]
        preview = render(patched_page, 2).tobytes("png")

    print(f"{name}: {new}; 1 page, 505 x {height} pt, {len(result)} B, {image_count} unchanged images,"
          f" pixel diff bounds {tuple(float(v) for v in extent)} pt; SHA256 {sha256(result).hexdigest()}")
    return result, preview


def main(baseline, out, work):
    assert work.parent == out and baseline != out
    targets = [out / case[0] for case in CASES]
    previews = [work / (path.stem + "_check.png") for path in targets]
    if any(p.exists() for p in targets + previews):
        raise FileExistsError("Use new output paths")
    with TemporaryDirectory(dir=work) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        assets = [patch_and_verify((baseline / case[0]).read_bytes(), case) for case in CASES]
    for target, preview, (pdf, png) in zip(targets, previews, assets):
        with target.open("xb") as f:
            f.write(pdf)
        with preview.open("xb") as f:
            f.write(png)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
