from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
source = root.parent/'恢复IEEE模板仅用文字_v24/main.tex'
s = source.read_text(encoding='utf-8')

# Preserve all numerical cells and their individual bold attributes while pairing the two shot settings.
order = [(0, 1), (2, 3), (4, 7), (5, 8), (6, 9), (10, 13), (11, 14), (12, 15)]
a = s.index(r'\fontsize{7.5}{9}\selectfont')
b = s.index(r'\end{tabular*}', a) + len(r'\end{tabular*}')
old = s[a:b]
rows = []
for line in old.splitlines():
    if line.lstrip().startswith('%') or line.count('&') != 16 or not line.rstrip().endswith(r'\\'):
        continue
    name, *cells = [x.strip() for x in line.strip()[:-2].split('&')]
    if all(re.fullmatch(r'(?:\\textbf\{)?\d+\.\d+\}?', x) for x in cells):
        rows.append((name,cells))
assert len(rows)==9 and rows[0][0]=='Fully supervised' and rows[-1][0]==r'\textbf{SGCA}'
new = [r'\begin{tabular}{lrrrrrrrr}', r'\toprule',
       r' & \multicolumn{2}{c}{\textbf{Primary score: HM $\uparrow$}} & \multicolumn{3}{c}{ScanNet200: IoU} & \multicolumn{3}{c}{ScanNet++: IoU} \\',
       r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
       r'Method & ScanNet200 & ScanNet++ & B & N & A & B & N & A \\', r'\midrule']
for i,(name,cells) in enumerate(rows):
    if i in (1,8): new.append(r'\midrule')
    packed = [cells[u]+'/'+cells[v] for u,v in order]
    recovered = [None]*16
    for cell,(u,v) in zip(packed,order): recovered[u],recovered[v]=cell.split('/')
    assert recovered==cells
    new.append(' & '.join([name]+packed)+r' \\')
new.extend([r'\bottomrule',r'\end{tabular}'])
s=s[:a]+'\n'.join(new)+s[b:]
s=s.replace(r'\caption{Full-scene comparison (\%). Bold marks column maxima among the few-shot methods, including ties; the fully supervised reference is not ranked.',r'\caption{Full-scene comparison (\%). Each cell gives one-shot/five-shot scores; bold marks the best few-shot score for each setting, including ties. The fully supervised reference is not ranked.')
s=s.replace(r'\centering\small',r'\centering')
s=s.replace('\\setlength{\\tabcolsep}{4pt}\n','')
for cols in ('lccccrrrr','lrr','lrrrr'):
    pat=r'\\begin\{tabular\*\}\{\\(?:columnwidth|textwidth)\}\{@\{\\extracolsep\{\\fill\}\}'+cols+r'@\{\}\}'
    s,n=re.subn(pat,lambda _: r'\begin{tabular}{'+cols+'}',s);assert n==1,cols
s=s.replace(r'\end{tabular*}',r'\end{tabular}')
s=re.sub(r'\\noindent ?', '', s)
s=s.replace(r'\usepackage{booktabs,tabularx}',r'\usepackage{booktabs}').replace('\\usepackage[table]{xcolor}\n','').replace(r'\usepackage{graphicx,tikz}',r'\usepackage{graphicx}').replace('\\definecolor{metrichead}{HTML}{EDF1F4}\n','')
assert s.count(r'\begin{tabular}')==4 and s.count(r'\end{tabular}')==4
assert not re.search(r'\\(?:fontsize|setlength|renewcommand|extracolsep|hspace|vspace|noindent|small|resizebox|scalebox|parfillskip)\b|tabular\*|microtype',s)
assert s.split(r'\begin{thebibliography}')[1]==source.read_text(encoding='utf-8').split(r'\begin{thebibliography}')[1]
with (root/'table-defaults.tex').open('x',encoding='utf-8',newline='\n') as f: f.write(s)
print('Four native tables; recovered all 144 original Table I scores with exact emphasis.')
