import json,re,sys
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
source_name,target_name,*patchnames=sys.argv[1:]
s=(root/source_name).read_text(encoding='utf-8')
before=s
for filename in patchnames:
    for item in json.loads((root/'tools'/filename).read_text(encoding='utf-8')):
        a=re.sub(r'\\noindent ?', '', item['old']);b=re.sub(r'\\noindent ?', '', item['new'])
        # Adjust the results alternatives to the first default-table proof.
        if filename=='prose_results.json':
            if a.startswith('adaptation gains use our frozen reproduction'): b=r'we measure gains on our frozen HOP3D reproduction~\cite{du2026}.'
            elif a=='gains use unrounded pairs.': b='gains use paired scores before rounding.'
            elif a.startswith('On ScanNet200 five-shot, novel IoU'): b='On ScanNet200 five-shot, novel IoU rises from 33.39 to 34.31, whereas base IoU shows a smaller change from 67.04 to 67.08.'
            elif a.startswith('On independent query scenes, the corresponding'): b=r'In the independent query evaluation, which scores the predicted labels, the corresponding ScanNet++ one-shot gain is 2.552 HM points (Table~\ref{tab:main}).'
        if s.count(a)!=1: raise ValueError((filename,s.count(a),a))
        s=s.replace(a,b,1)

def displays(t):return re.findall(r'\\begin\{equation\}.*?\\end\{equation\}',t,re.S)
def tabulars(t):return re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',t,re.S)
assert displays(s)==displays(before) and len(displays(s))==10
assert tabulars(s)==tabulars(before) and len(tabulars(s))==4
assert s.split(r'\begin{thebibliography}',1)[1]==before.split(r'\begin{thebibliography}',1)[1]
def citations(t):return Counter(k for group in re.findall(r'\\cite\{([^}]+)\}',t) for k in group.split(','))
assert citations(s)==citations(before)
assert Counter(re.findall(r'\\label\{(.*?)\}',s))==Counter(re.findall(r'\\label\{(.*?)\}',before))
assert s.split(r'\begin{document}')[0]==before.split(r'\begin{document}')[0]
assert not re.search(r'\\(?:fontsize|setlength|renewcommand|extracolsep|hspace|vspace|noindent|small|resizebox|scalebox|parfillskip|linebreak|looseness|emergencystretch|sloppy|hfill|hskip|vskip|kern|pagebreak|newpage|clearpage|hyphenpenalty|spaceskip|pdfadjustspacing)\b|microtype',s)
assert s.count('\\\\')==before.count('\\\\')
with (root/target_name).open('x',encoding='utf-8',newline='\n') as f:f.write(s)
print(f'{target_name}: {len(patchnames)} patch sets; ten equations, four tables, bibliography and citation keys retained.')
