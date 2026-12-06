# -*- coding: utf-8 -*-
"""Build 中文版_v166/main_zh.tex from 中文版_v164/main_zh.tex (English v164 -> v166).

English v166 restores the older related-work structure:
- heading back to "From support matching to joint segmentation." with the
  "We instead revisit the same supports after training." closing sentence
- "Open-vocabulary supervision." heading restored; the sentence says
  "The readout draws on a different source of supervision at deployment"
  (the word readout is reintroduced in English, mirrored in Chinese)
- "Adapting the classifier." heading restored with re-tightened wording
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v164' / 'main_zh.tex'
EN = ROOT / '中文版_v166' / 'english_v166' / 'main.tex'
DEST = ROOT / '中文版_v166' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = [
    (r'''% CSCWD 2027 中文阅读版 v164（对应英文版云端 v164，2026-11-29 修订，
% 本地基准：english_v164/main.tex）''',
     r'''% CSCWD 2027 中文阅读版 v166（对应英文版云端 v166，2026-11-29 修订，
% 本地基准：english_v166/main.tex）'''),
    (r'\textbf{少样本与广义场景分割。}PIFS~\cite{pifs} 利用原型为图像分割模型增加新类。在三维分割中，AttMPTI~\cite{attmpti} 从多个原型出发传播标签，而 COSeg~\cite{coseg} 对支持样本与查询样本的相关性建模。面向联合识别，几何词~\cite{gw} 在类别之间传递局部形状线索；HOP3D~\cite{hop3d} 在正交约束下按层级组织基类与新类的原型。',
     r'\textbf{从支持匹配到联合分割。}PIFS~\cite{pifs} 通过原型为图像分割模型增加新类。在三维分割中，AttMPTI~\cite{attmpti} 从多个原型出发传播标签；COSeg~\cite{coseg} 对支持样本与查询样本的相关性建模。面向基类与新类的联合识别，几何词~\cite{gw} 在类别之间传递局部形状线索；HOP3D~\cite{hop3d} 学习分层正交原型。我们则重新审视训练结束后的同一批支持样本。'),
    (r'OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言对齐；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。在广义少样本分割中，GFS-VL~\cite{gfsvl} 在训练阶段把稠密的视觉—语言伪标签与稀疏人工标签结合。在源模型冻结之后，我们用注册的训练标注在其三维特征上拟合一个独立的分类器。',
     r'\textbf{开放词汇监督。}OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言关联，用于语义识别；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。GFS-VL~\cite{gfsvl} 用视觉—语言伪标签补充稀疏人工标签，以训练联合分割器。读出在部署阶段利用的是另一种监督来源：训练时已使用过的注册标签。'),
    (r'\textbf{闭式适配与校准预测。}少样本分类器复用已学到的特征~\cite{closerlook}。R2D2~\cite{r2d2} 和 MetaOptNet~\cite{metaoptnet} 分别在元学习中使用岭回归与凸优化求解器。Tip-Adapter~\cite{tipadapter} 将缓存的支持样本分数与冻结模型的预测相结合；温度缩放~\cite{guo2017}则用于调整置信度。我们的岭回归拟合在类别与场景之间取得均衡；其惩罚强度、温度与融合权重都在留出的支持点上调定。',
     r'\textbf{分类器适配。}少样本分类器复用已学到的特征~\cite{closerlook}。R2D2~\cite{r2d2} 在元学习中嵌入岭回归求解器；MetaOptNet~\cite{metaoptnet} 使用凸优化求解器。Tip-Adapter~\cite{tipadapter} 将缓存的支持样本分数与冻结模型的预测融合；温度缩放~\cite{guo2017}则用于调整置信度。针对稠密的三维支持样本，我们的岭回归拟合在类别与场景之间取得均衡；留出样本决定其惩罚强度、温度与源融合权重。'),
]

for i, (old, new) in enumerate(R):
    c = zh.count(old)
    assert c == 1, f'replacement #{i} matches {c} times: {old[:60]!r}'
    zh = zh.replace(old, new)

# validation
for e in ['document', 'abstract', 'IEEEkeywords', 'figure*', 'figure', 'table*',
          'table', 'tabular*', 'tabular', 'equation', 'enumerate', 'thebibliography']:
    b, t = zh.count(f'\\begin{{{e}}}'), zh.count(f'\\end{{{e}}}')
    assert b == t, f'env {e} unbalanced'
    assert b == en.count(f'\\begin{{{e}}}'), f'env {e} count mismatch'

labels = lambda s: re.findall(r'\\label\{([^}]+)\}', s)
refs = lambda s: re.findall(r'\\ref\{([^}]+)\}', s)
assert sorted(labels(zh)) == sorted(labels(en))
assert not [r for r in refs(zh) if r not in labels(zh)]

cite = lambda s: sorted({k.strip() for m in re.findall(r'\\cite\{([^}]+)\}', s) for k in m.split(',')})
assert cite(zh) == cite(en)

bibs = lambda s: re.findall(r'\\bibitem\{([^}]+)\}', s)
assert bibs(zh) == bibs(en) and len(bibs(zh)) == 20


def eqs(text):
    out = {}
    for m in re.finditer(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}', text, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        out[lab.group(1) if lab else 'x@%d' % m.start()] = re.sub(r'\s+', ' ', body).strip()
    return out


assert eqs(zh) == eqs(en) and len(eqs(zh)) == 10

# v166 reintroduces the word "readout" in the open-vocabulary sentence
assert 'readout' in en and '读出' in zh

DEST.write_text(zh, encoding='utf-8', newline='\n')
print('OK: 4 replacement groups applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print('sha256:', hashlib.sha256(zh.encode('utf-8')).hexdigest())
