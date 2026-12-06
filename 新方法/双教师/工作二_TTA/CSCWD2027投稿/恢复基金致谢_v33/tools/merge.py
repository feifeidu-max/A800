from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'main.tex'
s = p.read_text(encoding='utf-8')

old = ('A separate diagnostic uses 27 development scans in one five-shot registration. '
       r'Across these scans, grouped fusion gives the largest change at $+0.025$ HM points, '
       r'and probability and feature smoothing give $+0.002$ and $-0.009$.')
new = (r'Across a separate 27-scan diagnostic in one five-shot registration, grouped fusion gives '
       r'the largest change at $+0.025$ HM points, and probability and feature smoothing give '
       r'$+0.002$ and $-0.009$.')

assert s.count(old) == 1, 'pattern not found'
s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8', newline='\n')
print('merged diagnostic sentences')
