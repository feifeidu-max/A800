import pymupdf, collections, re
p = "样板文字icassp.pdf"
doc = pymupdf.open(p)
print("=== %s ===" % p)
print("pages:", doc.page_count)
print("metadata:", {k: v for k, v in doc.metadata.items() if v})
t = doc[0].get_text()
print("--- page1 head ---")
print(t[:700])
