"""Report structural statistics of the assembled English manuscript."""
import re
from pathlib import Path

s = Path(__file__).resolve().parents[1].joinpath('readable_en_a2.tex').read_text(encoding='utf-8')


def between(a, b):
    i = s.find(a)
    j = s.find(b)
    assert 0 <= i < j
    return s[i:j]


def words(t):
    t = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', ' ', t)
    t = re.sub(r'[$\\{}&~]', ' ', t)
    return len(t.split())


intro = between(r'\section{Introduction}', r'\section{Related Work}')
related = between(r'\section{Related Work}', r'\section{Method}')
method = between(r'\section{Method}', r'\section{Experiments}')
experiments = between(r'\section{Experiments}', r'\section{Discussion and Conclusion}')
print('intro_words', words(intro))
print('intro_paragraphs', len([p for p in intro.split('\n\n') if p.strip() and not p.strip().startswith('\\')]))
print('related_words', words(related))
print('method_words', words(method))
print('experiments_words', words(experiments))
print('total_words', words(s))
print('references', len(re.findall(r'\\bibitem', s)))
print('figures', len(re.findall(r'\\begin\{figure\*?\}', s)))
print('tables', len(re.findall(r'\\begin\{table\*?\}', s)))
print('equations', len(re.findall(r'\\begin\{equation\}', s)) + len(re.findall(r'\\begin\{align\}', s)))
print('sections', re.findall(r'\\section\{([^}]*)\}', s))
print('subsections', re.findall(r'\\subsection\{([^}]*)\}', s))
