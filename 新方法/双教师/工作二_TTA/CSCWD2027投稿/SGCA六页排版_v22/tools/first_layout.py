"""Place floats early enough for IEEE two-column output and set prose line endings."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
s=(root/'content-v137.tex').read_text(encoding='utf-8')

def move(label,target,env):
    global s
    pos=s.index(r'\label{'+label+'}')
    a=s.rindex('\\begin{'+env+'}',0,pos); b=s.index('\\end{'+env+'}',pos)+len('\\end{'+env+'}')
    block=s[a:b].replace('[t]','[!t]',1)
    s=s[:a]+s[b:]; idx=s.index(target);s=s[:idx]+block+'\n\n'+s[idx:]

move('tab:main',r'\section{Problem Definition}','table*')
move('fig:gains',r'\subsection{Query-Point Semantic Prediction}','figure*')
move('fig:qualitative',r'\subsection{Experimental Setup}','figure*')
move('tab:ablation',r'\subsection{Experimental Setup}','table*')
move('tab:capacity',r'\subsection{Main Results}','table')
move('tab:reconstruction',r'\subsection{Main Results}','table')

s=s.replace(r'\usepackage{cite,url}',r'''\usepackage{cite,url}
\usepackage[protrusion=false,expansion=true]{microtype}
% Use the conference measure for prose; preserve normal display and bibliography settings.
\newcommand{\sgprose}{\parfillskip=0pt\relax}''')
s=s.replace(r'\begin{abstract}',r'\begin{abstract}\sgprose')
s=s.replace(r'\section{Introduction}',r'\section{Introduction}\sgprose')
s=s.replace(r'\begin{enumerate}',r'\begin{enumerate}\sgprose')
s=s.replace(r'\begin{thebibliography}{20}',r'\parfillskip=0pt plus 1fil\relax'+'\n'+r'\begin{thebibliography}{20}')
s=re.sub(r'\n{3,}','\n\n',s)
with (root/'layout-01.tex').open('x',encoding='utf-8',newline='\n') as f:f.write(s)
