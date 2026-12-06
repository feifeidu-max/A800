from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'main.tex'
s = p.read_text(encoding='utf-8')

pairs = [
    ('by class and scan or block. Base labels come from training. Per class, we sample up to '
     'eight 0.5-m-radius patches with up to 16 permitted original points each and remove duplicate points.',
     'by class and scan or block; base labels come from training. Per class, we sample up to '
     'eight 0.5-m-radius patches of up to 16 original points and remove duplicates.'),
    (r'Published HOP3D scores provide context; we measure gains on our frozen HOP3D reproduction~\cite{du2026}.',
     r'Published HOP3D scores give context; gains use our frozen reproduction~\cite{du2026}.'),
    (r'At both shot counts, $\beta=0.75$ and $\beta=1$ agree to two decimal places; '
     r'$\beta=0.75$ keeps one quarter of the copied probabilities and $\beta=1$ uses only the anchor estimate.',
     r'At both shot counts, $\beta=0.75$ and $\beta=1$ agree to two decimal places; '
     r'$\beta=0.75$ retains one quarter of the copied probabilities.'),
    ('A separate diagnostic on 27 development scans uses a single five-shot support registration.',
     'A separate diagnostic uses 27 development scans in one five-shot registration.'),
]

for a, b in pairs:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b, 1)

p.write_text(s, encoding='utf-8', newline='\n')
print('trimmed', len(pairs), 'passages')
