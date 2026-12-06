import re
from pathlib import Path

h = Path('C:/Ai/a800/新方法/双教师/regform_tmp.html').read_text(encoding='utf-8', errors='replace')

print('=== form tag ===')
m = re.search(r'<form[^>]*>', h)
print(m.group(0) if m else 'NONE')

print()
print('=== all input/select/textarea with attrs ===')
for m in re.finditer(r'<(input|select|textarea)\b([^>]*)>', h, re.I):
    tag, attrs = m.group(1).lower(), m.group(2)
    print(f'[{tag}]', ' '.join(attrs.split())[:400])

print()
print('=== select options ===')
for m in re.finditer(r'<select\b([^>]*)>(.*?)</select>', h, re.S | re.I):
    name = re.search(r'name="([^"]+)"', m.group(1))
    print('select name=', name.group(1) if name else '?')
    for o in re.finditer(r'<option\b([^>]*)>(.*?)</option>', m.group(2), re.S):
        print('   ', ' '.join(o.group(1).split())[:120], '|', re.sub(r'<[^>]+>', '', o.group(2)).strip())

print()
print('=== script / submit endpoint ===')
for m in re.finditer(r'<script\b[^>]*>', h, re.I):
    print(m.group(0)[:200])
for kw in ['fetch(', 'action=', 'Formspree', 'formspree', 'google', 'POST', 'endpoint', 'submit']:
    if kw in h:
        for m in re.finditer(r'.{0,120}' + re.escape(kw) + r'.{0,160}', h, re.S):
            print('[' + kw + ']', ' '.join(m.group(0).split())[:300])

print()
print('=== help text near payment ===')
for kw in ['receipt', 'Receipt', 'transaction', 'payment_date', 'Payment Date']:
    for m in re.finditer(r'.{0,140}' + kw + r'.{0,220}', h, re.S):
        print('[' + kw + ']', ' '.join(m.group(0).split())[:360])
