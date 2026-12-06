"""Inspect the live PDF's measured paragraph endpoints and table ink, without changing layout."""
from pathlib import Path
import collections,importlib.util,re,sys
import pymupdf
root=Path(__file__).resolve().parents[1]
modfile=root.parent/'SGCA六页排版_v22/tools/layout_report.py'
sp=importlib.util.spec_from_file_location('paper_metrics',modfile)
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
tex,pdf=map(Path,sys.argv[1:3]);s=tex.read_text(encoding='utf-8');d=pymupdf.open(pdf)
paras,heads,_=m.tex_paragraphs(s);rows,bounds,primary,fam,size,tables=m.pdf_rows(d);body,eqs,refs=m.pdf_body(rows,bounds,primary,fam,size,heads);matches=m.align(paras,body,eqs)
vals=[]
for a in matches:
    if a.note or a.row is None:print('UNMATCHED',a.paragraph.line,a.note);continue
    r=a.row;left,right=bounds[r.col];gap=right-r.x1
    # Enumerated text uses a hanging indent. Its natural left edge is the repeated line start of its paragraph.
    if a.paragraph.kind in ('列表项','贡献'):
        xs=[round(body[i].x0,1) for i in a.covered_rows if body[i].col==r.col]
        if xs:left=collections.Counter(xs).most_common(1)[0][0]
    val=1-gap/(right-left);vals.append(val)
    print(f'{a.paragraph.line:3} p{r.page} {val:6.1%} gap={gap:6.1f} {r.text[:85]}')
print('Matched',len(vals),'of',len(paras),'median',f'{sorted(vals)[len(vals)//2]:.1%}','min',f'{min(vals):.1%}','at least .90/.95',sum(v>=.90 for v in vals),sum(v>=.95 for v in vals))
for p in d:
    ws=p.get_text('words');wy=sorted([w[1] for w in ws if w[4]=='TABLE']);
    if wy:
        drawings=[o['rect'] for o in p.get_drawings() if o['rect'].width>120 and o['rect'].height<2 and o['rect'].y0>=wy[0]]
        if drawings: print(f'Tables p{p.number+1}: horizontal ink {min(box.x0 for box in drawings):.1f} to {max(box.x1 for box in drawings):.1f} vs allowed {bounds[0][0]:.1f} to {bounds[1][1]:.1f}')
old=(root.parent/'恢复IEEE模板仅用文字_v24/main.tex').read_text(encoding='utf-8');templ=(root/'table-defaults.tex').read_text(encoding='utf-8')
eq=lambda x:re.findall(r'\\begin\{equation\}.*?\\end\{equation\}',x,re.S)
assert eq(old)==eq(s) and len(eq(s))==10
assert s.split(r'\begin{thebibliography}',1)[1]==old.split(r'\begin{thebibliography}',1)[1]
alltabs=lambda t:re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',t,re.S)
assert alltabs(s)==alltabs(templ)[1:] and len(alltabs(s))==3
first=lambda t:t[t.rindex(r'\begin{table*}',0,t.index(r'\label{tab:main}')):t.index(r'\end{table*}',t.index(r'\label{tab:main}'))+len(r'\end{table*}')]
old1=first(old).replace('\\fontsize{7.5}{9}\\selectfont\n','').replace(r'\setlength{\tabcolsep}{1.6pt}',r'\setlength{\tabcolsep}{4pt}').replace('\\renewcommand{\\arraystretch}{1.10}\n','').replace(r'\cellcolor{metrichead}',r'\cellcolor[HTML]{EDF1F4}')
assert first(s)==old1
# Only standard semantic commands outside the approved local Table I block.
mac=lambda t:set(re.findall(r'\\[a-zA-Z@]+', re.sub(r'(?m)(?<!\\)%[^\n]*','',t)))
print('New macros outside Table I relative to cleaned baseline:',mac(s.replace(first(s),''))-mac(templ))
assert not (mac(s.replace(first(s),''))-mac(templ))
print('Equations, bibliography, original complete Table I matrix and exact remaining default tables verified.')
