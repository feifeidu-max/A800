from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
old=(root.parent/'恢复IEEE模板仅用文字_v24/main.tex').read_text(encoding='utf-8')
s=(root/'prose-01.tex').read_text(encoding='utf-8')
def table1(t):
    k=t.index(r'\label{tab:main}')
    a=t.rindex(r'\begin{table*}',0,k);b=t.index(r'\end{table*}',k)+len(r'\end{table*}')
    return t[a:b]
block=table1(old)
block=block.replace('\\fontsize{7.5}{9}\\selectfont\n','').replace(r'\setlength{\tabcolsep}{1.6pt}',r'\setlength{\tabcolsep}{4pt}').replace('\\renewcommand{\\arraystretch}{1.10}\n','').replace(r'\cellcolor{metrichead}',r'\cellcolor[HTML]{EDF1F4}')
s=s.replace(table1(s),block).replace(r'\usepackage{booktabs}',r'\usepackage{booktabs}'+'\n'+r'\usepackage[table]{xcolor}')
def fix(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b,1)
fix('that share a downsampled unit.', 'that share a single downsampled unit.')
fix('as a sparsely annotated room.', 'as any sparsely annotated room.')
fix('shows an HM gain.', 'shows higher query HM.')
fix('Here we reuse the registered training labels after the source model is frozen, fitting a separate classifier on its features.', 'After the source model is frozen, we use registered training labels to fit a separate classifier on its features.')
fix(r"SGCA reduces the frozen classifier's NLL on held-out ScanNet++ one-shot supports by 42.4\%.",r"SGCA lowers the frozen classifier's NLL by 42.4\% on ScanNet++ one-shot supports.")
fix('A separate diagnostic on 27 development scans uses a single five-shot registration.', 'A separate diagnostic on 27 development scans uses a single five-shot support registration.')
# Explain two already specified consequences without changing the model or the experimental claims.
fix('Each class receives total weight $1/C$, shared equally among its scenes. The rows of',"Each class receives total weight $1/C$, shared equally among its scenes. Adding more points from a room reduces their individual weights but leaves the room's total contribution to that class unchanged. The rows of")
fix('At five shots each fold holds out one physical scene with all its scans, blocks, and classes.', 'A held-out support point is excluded from the ridge fit that scores it. The source classifier remains frozen and retains what it learned from the registered supports during training. At five shots each fold holds out one physical scene with all its scans, blocks, and classes.')
assert table1(s)==block
assert s.replace(block,'').count(r'\begin{tabular}')==3
assert not re.search(r'\\(?:setlength|extracolsep|hspace|arraystretch|fontsize|selectfont|small|noindent|parfillskip|looseness|resizebox)\b',s.replace(block,''))
assert s.count(r'\setlength')==1 and s.count(r'\fontsize')==0 and s.count(r'\small')==0
with (root/'native-main-01.tex').open('x',encoding='utf-8',newline='\n') as f:f.write(s)
print('Original Table I rows, separators, citations, 16 scores per method and bold cells restored verbatim; only local padding and default float typography. Other three tables native.')
