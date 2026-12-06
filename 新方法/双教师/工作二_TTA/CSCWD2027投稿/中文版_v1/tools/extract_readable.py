"""Collapse the embedded PDF image payload into a marker for readable review."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT.parent / '图表加强_v2/main.tex').read_text(encoding='utf-8')
anchor = src.find('/Filter [/ASCIIHexDecode /FlateDecode]')
assert anchor > 0
start = src.find('}{', anchor) + 2
end_marker = '>}\n'
end = src.find(end_marker, start)
assert end > start, 'payload end not found'
end += len('>')
payload = src[start:end]
assert set(payload.replace('\n', '')) <= set('0123456789ABCDEF>') and payload.count('\n') > 1000
out = src[:start] + '<<<HEX_PAYLOAD>>>' + src[end:]
dest = ROOT / 'readable_en_a2.tex'
with dest.open('x', encoding='utf-8', newline='\n') as f:
    f.write(out)
print({'payload_chars': len(payload), 'readable_chars': len(out), 'lines': out.count('\n'),
       'path': str(dest)})
