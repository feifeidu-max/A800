# -*- coding: utf-8 -*-
"""Rebuild cr_pre_htbp/main.tex from cr_a4/main.tex: old caption + [htbp] tables."""
from pathlib import Path

src = Path(r"C:/Ai/a800/_texprobe/cr_a4/main.tex")
dst = Path(r"C:/Ai/a800/_texprobe/cr_pre_htbp/main.tex")

new_cap = " Boldface denotes the best result among the compared methods.}"
old_cap = (" Boldface denotes the best result among the compared methods. "
           "Block~(c) reports the paired per-fold differences on the five shared support splits "
           "together with their standard deviation.}")

t = src.read_text(encoding="utf-8")
assert t.count(new_cap) == 1
t = t.replace(new_cap, old_cap)
n = t.count("\\begin{table}[t]")
t = t.replace("\\begin{table}[t]", "\\begin{table}[htbp]")
dst.write_text(t, encoding="utf-8")
print("tables changed:", n)
print("first line:", dst.read_text(encoding="utf-8").splitlines()[0])
