"""Measure structure of downloaded CSCWD sample PDFs (untrusted input, read-only)."""
import glob
import os
import re
import traceback

import pymupdf

ROMAN = r'(?:I|II|III|IV|V|VI|VII|VIII|IX|X)'
TOP = re.compile(r'^\s*(' + ROMAN + r')\.\s+([A-Z][^\n]{2,70})$', re.M)


def norm(t):
    return re.sub(r'\s+', ' ', t).strip()


for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', '*.pdf'))):
    try:
        doc = pymupdf.open(path)
        text = '\n'.join(p.get_text() for p in doc)
        flat = norm(text)
        heads = [(m.start(), m.group(1), norm(m.group(2))) for m in TOP.finditer(text)]
        intro_words = None
        for i, (pos, num, name) in enumerate(heads):
            if 'INTRODUCTION' in name.upper():
                end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
                intro_words = len(norm(text[pos:end]).split())
                break
        refs = len(re.findall(r'\n\s*\[\d+\]', text))
        figs = len(re.findall(r'(?:Fig\.|Figure)\s*\d+[:.]', text))
        tabs = len(re.findall(r'(?:TABLE|Table)\s*[IVX\d]+[:.]', text))
        print('=' * 76)
        print(os.path.basename(path), '| pages', doc.page_count, '| words', len(flat.split()),
              '| intro_words', intro_words, '| refs~', refs, '| figs~', figs, '| tables~', tabs)
        print('  sections:', [f'{n}. {t}' for _, n, t in heads][:10])
    except Exception:
        print('FAILED', os.path.basename(path))
        traceback.print_exc()
