"""Six-page compliance pass: shrink figures and float spacing only, no text edits."""
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "main.tex"
s = p.read_text(encoding="utf-8")
orig = s

reps = [
    (r"\includegraphics[width=\textwidth]{fig1.png}",
     r"\includegraphics[width=0.84\textwidth]{fig1.png}"),
    (r"\includegraphics[width=\textwidth]{qualitative.png}",
     r"\includegraphics[width=0.88\textwidth]{qualitative.png}"),
    (r"\resizebox{\linewidth}{!}{%",
     r"\resizebox{0.86\linewidth}{!}{%"),
    ("\\newcommand{\\R}{\\mathbb R}\n",
     "\\newcommand{\\R}{\\mathbb R}\n"
     "\\setlength{\\textfloatsep}{8pt plus 2pt minus 2pt}\n"
     "\\setlength{\\floatsep}{8pt plus 2pt minus 2pt}\n"
     "\\setlength{\\intextsep}{8pt plus 2pt minus 2pt}\n"
     "\\setlength{\\abovecaptionskip}{4pt}\n"
     "\\setlength{\\belowcaptionskip}{0pt}\n"),
]

for old, new in reps:
    if s.count(old) != 1:
        raise SystemExit(f"expected exactly one occurrence, found {s.count(old)}: {old[:50]}")
    s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("changed:", s != orig, "bytes:", len(s.encode("utf-8")))
