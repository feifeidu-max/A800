"""Keep the editable introduction companion aligned with the accepted manuscript text."""
from pathlib import Path
import re,sys
root=Path(__file__).resolve().parents[1]
base=(root.parent/'符号定义与全表列最优_v21/intro_versions.md').read_text(encoding='utf-8')
tex=Path(sys.argv[1]).read_text(encoding='utf-8')
section=tex.split(r'\section{Introduction}',1)[1].split(r'\section{Related Work}',1)[0]
refs=dict(enumerate(re.findall(r'\\bibitem\{([^}]+)\}',tex),1)); refs={k:str(n) for n,k in refs.items()}
def plain(s):
    s=re.sub(r'~?\\cite\{([^}]+)\}',lambda m:' ['+', '.join(refs[x] for x in m[1].split(','))+']',s)
    s=s.replace(r'Fig.~\ref{fig:overview}','Fig. 1')
    s=re.sub(r'\\textbf\{([^}]+)\}',r'**\1**',s)
    s=s.replace('--','–').replace('~',' ')
    return s
paras=section.split(r'\noindent\textbf{Contributions.}')[0].strip().split('\n\n'); assert len(paras)==5
items=re.findall(r'^\\item (.*)$',section,re.M); assert len(items)==3
out=base.split('## 合并版')[0]
out=out.replace('Our support-guided readout separates','Support-Guided Classifier Adaptation (SGCA) separates').replace('the readout temperature','the adapted classifier’s temperature').replace('the full readout raises HM','SGCA raises HM')
out+='## 合并版（五个自然段，正式稿采用）\n\n'+'\n\n'.join(map(plain,paras))+'\n\n## 主要贡献（正式稿接在合并版之后）\n\n'+'\n'.join(str(i)+'. '+plain(s) for i,s in enumerate(items,1))+'\n'
with (root/'intro_versions.md').open('x',encoding='utf-8',newline='\n') as f: f.write(out)
