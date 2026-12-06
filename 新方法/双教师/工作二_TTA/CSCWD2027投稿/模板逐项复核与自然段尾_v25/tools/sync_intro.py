from pathlib import Path
import re,sys
root=Path(__file__).resolve().parents[1]
s=(root/sys.argv[1]).read_text(encoding='utf-8')
orig=(root.parent/'恢复IEEE模板仅用文字_v24/intro_versions.md').read_text(encoding='utf-8')
sec=s.split(r'\section{Introduction}',1)[1].split(r'\section{Related Work}',1)[0]
nums={k:str(i) for i,k in enumerate(re.findall(r'\\bibitem\{(.*?)\}',s),1)}
def plain(t):
 t=t.replace(r'Fig.~\ref{fig:overview}','Fig. 1').replace('--','–').replace(r'\%', '%')
 t=re.sub(r'~?\\cite\{(.*?)\}',lambda m:' ['+', '.join(nums[k] for k in m[1].split(','))+']',t)
 t=re.sub(r'\\textbf\{(.*?)\}',r'**\1**',t)
 return t
paras=[plain(i) for i in sec.split('Our three contributions address',1)[0].strip().split('\n\n')]
assert len(paras)==5 and all('\\' not in p for p in paras)
items=[plain(i) for i in re.findall(r'^\\item (.*)$',sec,re.M)]
assert len(items)==3
un=orig.split('## 合并版')[0].split('\n\n')
assert un[3].startswith('3D point cloud') and un[4].startswith('The task presents')
un[3:5]=paras[:2]
un[1]=un[1].replace('两个版本均保留润色前的前两段','两版沿用原引言前两段的论述，只微调段末措辞')
text='\n\n'.join(un)+'## 合并版（五个自然段，正式稿采用）\n\n'+'\n\n'.join(paras)+'\n\n## 主要贡献（正式稿接在合并版之后）\n\n'+'\n'.join(f'{i}. {x}' for i,x in enumerate(items,1))+'\n'
with (root/sys.argv[2]).open('x',encoding='utf-8',newline='\n') as f:f.write(text)
