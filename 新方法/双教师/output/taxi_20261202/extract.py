import sys

import pymupdf

for path in sys.argv[1:]:
    print("=" * 20, path, "=" * 20)
    doc = pymupdf.open(path)
    print("pages:", doc.page_count)
    for i, page in enumerate(doc):
        print(f"--- page {i + 1} ---")
        print(page.get_text("text"))
