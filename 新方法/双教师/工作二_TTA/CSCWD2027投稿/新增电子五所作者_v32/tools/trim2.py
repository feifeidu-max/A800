from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'main.tex'
s = p.read_text(encoding='utf-8')

pairs = [
    ('On our reproduction of HOP3D, a model based on hierarchical orthogonal prototypes, SGCA raises HM',
     'On our HOP3D reproduction, SGCA raises HM'),
    ('Support-Guided Classifier Adaptation (SGCA) reuses training annotations to refine decisions in frozen 3D feature space.',
     'SGCA reuses training annotations to refine decisions in frozen 3D feature space.'),
]
for a, b in pairs:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b, 1)

p.write_text(s, encoding='utf-8', newline='\n')
print('edited', len(pairs))
