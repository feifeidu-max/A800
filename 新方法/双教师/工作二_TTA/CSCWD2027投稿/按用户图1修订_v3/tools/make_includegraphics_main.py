"""Create the includegraphics-based main file."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / 'split3/main.tex').read_text(encoding='utf-8')
text = text.replace('\\input{fig1data}\n\\input{qualdata}\n', '')
text = text.replace('\\resizebox{\\textwidth}{!}{\\userfigoneimage}',
                    '\\includegraphics[width=\\textwidth]{fig1.png}')
text = text.replace('\\resizebox{\\textwidth}{!}{\\qualitativeimage}',
                    '\\includegraphics[width=\\textwidth]{qualitative.png}')
assert 'includegraphics' in text and '\\input{' not in text and text.count('\\bibitem{') == 20
out = ROOT / 'final_includegraphics'
out.mkdir(exist_ok=False)
(out / 'main.tex').open('x', encoding='utf-8', newline='\n').write(text)
print((out / 'main.tex').stat().st_size, hashlib.sha256(text.encode()).hexdigest()[:16])
