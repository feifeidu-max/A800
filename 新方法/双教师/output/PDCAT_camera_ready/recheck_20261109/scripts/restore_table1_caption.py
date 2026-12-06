from pathlib import Path

p = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')
s = p.read_text(encoding='utf-8')

old = ('whereas HOP3D~\\cite{hop3d} is reproduced using the same evaluation splits and support sets. '
       'Calibration uses the annotated training scenes described in Sec.~\\ref{ssec:teacher}. '
       'Boldface denotes the highest mean.')
new = ('whereas HOP3D~\\cite{hop3d} is reproduced under the same protocol. '
       'Boldface denotes the best result among the compared methods.')

n = s.count(old)
print('hits:', n)
if n != 1:
    raise SystemExit('unexpected match count')

s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8', newline='\n')
print('chars:', len(s))
print('check proto:', 'reproduced under the same protocol' in s)
print('check removed:', 'Calibration uses the annotated training scenes' not in s)
print('check best:', 'best result among the compared methods' in s)
