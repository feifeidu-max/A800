"""Split image-object code out of main.tex so the editable file stays small."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / 'main.tex'
text = src.read_text(encoding='utf-8')
assert src.stat().st_size > 2_000_000

start = text.index('\\begingroup')
body_start = text.index('\\begin{document}')
block = text[start:body_start].strip('\n')
header = text[:start].rstrip('\n')
rest = text[body_start:]

assert block.count('\\immediate\\pdfobj') == 2
assert block.count('\\newcommand{\\userfigoneimage}') == 1
assert block.count('\\newcommand{\\qualitativeimage}') == 1

out = ROOT / 'split'
out.mkdir(exist_ok=False)
(out / 'figdata.tex').open('x', encoding='utf-8', newline='\n').write(block + '\n')
small = header + '\n\\input{figdata}\n\n' + rest
assert '\\pdfobj' not in small
(out / 'main.tex').open('x', encoding='utf-8', newline='\n').write(small)

receipt = {
    'original_bytes': src.stat().st_size,
    'figdata_bytes': (out / 'figdata.tex').stat().st_size,
    'figdata_sha256': hashlib.sha256((out / 'figdata.tex').read_bytes()).hexdigest(),
    'main_bytes': (out / 'main.tex').stat().st_size,
    'main_sha256': hashlib.sha256((out / 'main.tex').read_bytes()).hexdigest(),
    'text_preserved': (out / 'main.tex').read_text(encoding='utf-8').count('\\bibitem{') == 20,
}
(out.parent / 'verification' / 'split_receipt.json').open('x', encoding='utf-8').write(
    json.dumps(receipt, ensure_ascii=False, indent=2))
print(json.dumps(receipt, ensure_ascii=False, indent=2))
