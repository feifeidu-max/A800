"""Write the small editable main.tex that inputs the image data file."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / 'main.tex').read_text(encoding='utf-8')
start = text.index('\\begingroup')
body = text.index('\\begin{document}')
header = text[:start].rstrip('\n')
rest = text[body:]
small = header + '\n\\input{figdata}\n\n' + rest
assert '\\pdfobj' not in small
assert small.count('\\bibitem{') == 20
assert small.count('\\begin{figure*}') == 3
target = ROOT / 'split/main.tex'
target.open('x', encoding='utf-8', newline='\n').write(small)
print(json.dumps({'main_bytes': target.stat().st_size,
                  'main_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                  'figdata_bytes': (ROOT / 'split/figdata.tex').stat().st_size}, indent=2))
