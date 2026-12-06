import re
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
body = src.split("\begin{thebibliography}")[0]
order = []
for m in re.finditer(r"\cite\{([^}]*)\}", body):
    for k in m.group(1).split(","):
        k = k.strip()
        if k and k not in order:
            order.append(k)
bib = src.split("\begin{thebibliography}")[1]
bibs = re.findall(r"\bibitem\{([^}]*)\}", bib)
print("cited in order (%d):" % len(order))
for i, k in enumerate(order, 1):
    print("  %2d %s" % (i, k))
print("\nbibitem order (%d):" % len(bibs))
for i, k in enumerate(bibs, 1):
    print("  %2d %s" % (i, k))
print("\nMATCH:", order == bibs)
only_bib = [b for b in bibs if b not in order]
only_cite = [c for c in order if c not in bibs]
print("in bib but never cited:", only_bib)
print("cited but not in bib:", only_cite)
