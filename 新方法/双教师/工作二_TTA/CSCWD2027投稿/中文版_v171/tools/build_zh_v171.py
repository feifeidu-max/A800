# -*- coding: utf-8 -*-
"""Build 中文版_v171/main_zh.tex from 中文版_v166/main_zh.tex (English v166 -> v171).

English v171 changes:
- abstract rewritten: semantic map / person-robot common reference opening,
  SGCA framing, held-out predictions, all 20 shots/registrations, same frozen
  ScanNet++ five-shot checkpoints
- introduction paragraph 1 rewritten around a sink-as-landmark example
- related work: "joint 3D segmenter"; last sentence of the classifier paragraph
  rephrased to "We balance the dense 3D ridge fit by class and scene; holdouts
  set its penalty, temperature, and weight on source probabilities."
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v166' / 'main_zh.tex'
EN = ROOT / '中文版_v171' / 'english_v171' / 'main.tex'
DEST = ROOT / '中文版_v171' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = [
    (r'''% CSCWD 2027 中文阅读版 v166（对应英文版云端 v166，2026-11-29 修订，
% 本地基准：english_v166/main.tex）''',
     r'''% CSCWD 2027 中文阅读版 v171（对应英文版云端 v171，2026-11-29 修订，
% 本地基准：english_v171/main.tex）'''),
    (r'共享室内地图需要在仅标注少量扫描的情况下，为新出现的物体赋予标签，同时不影响熟悉类别的识别。在广义少样本三维点云分割中，来自单个房间的大量标注点，几乎不能说明其他房间中的类别变化。我们提出支持引导分类器自适应（SGCA），在分割模型冻结之后复用训练标注。岭回归分类器为每个类别赋予相同的权重，并在该类的各个支持场景间均分。留出支持样本上的预测决定岭惩罚强度，校准分类器的分数，并确定它与原分类器并列时的影响权重。在我们复现的 HOP3D（一种基于分层正交原型的模型）上，SGCA 使四个基准设置中的每一组支持注册都取得 HM 提升。在 ScanNet++ 五样本的匹配对比中，HM 从 34.339 升至 39.186（+4.847 个点）。基类与新类 IoU 分别提高 2.767 和 4.366 个点。两种方法使用相同的训练标注与冻结模型权重。',
     r'语义地图可以为人与机器人在室内工作空间中提供物体的共同参照。当少量带标注扫描引入一个新类别时，地图的分类器必须保留熟悉类别，即使大量标注点可能来自同一个房间。我们提出面向广义少样本三维点云分割的支持引导分类器自适应（SGCA）。SGCA 利用训练分割器所用的标注，在冻结特征上拟合岭回归分类器。每个类别获得相同权重，并在其各个支持场景间均分。留出支持样本上的预测决定岭惩罚强度、校准分数，并确定适配分类器与原预测头并列时的权重。在我们复现的 HOP3D（一种基于分层正交原型的模型）上，SGCA 使 ScanNet200 与 ScanNet++ 这两组基准在一样本和五样本下的全部五组支持注册都取得 HM 提升。在同一批冻结的 ScanNet++ 五样本权重上，HM 从 34.339 升至 39.186（+4.847 个点）；基类与新类 IoU 分别提高 2.767 和 4.366 个点。'),
    (r'三维点云语义分割为室内导航、物体操作与人机交互提供物体标签。人与机器人工具可以把这些标签作为协作的情境信息共享~\cite{dey_context}。真实环境种类繁多，识别不能局限于预定义词表；而逐点标注需要判断三维结构、遮挡关系与物体边界。因此，用少量标注样例扩展感知能力，能以可接受的标注成本支撑协作。广义少样本三维点云分割（GFS-PCS）正是依据一小组带标注的新类支持，把基类与新类放在一起识别~\cite{gfsvl,hop3d}。',
     r'人引导机器人穿过室内工作空间时，可能把水槽当作地标。即使扫描捕捉到了水槽盆体的几何形状，一张把它标为架子的地图也无法指认这个地标。语义分割为三维点赋予物体标签，为地图提供人与机器人可以共享的上下文~\cite{dey_context}。新房间可能包含基类训练集中不存在的类别，而为每个这样的类别收集稠密标注代价高昂。广义少样本三维点云分割（GFS-PCS）正是为解决这一问题：在给定每个新类少量带标注样例的情况下，联合识别基类与新类~\cite{gfsvl,hop3d}。'),
    (r'以训练联合分割器。', r'以训练三维联合分割器。'),
    (r'针对稠密的三维支持样本，我们的岭回归拟合在类别与场景之间取得均衡；留出样本决定其惩罚强度、温度与源融合权重。',
     r'我们按类别与场景均衡稠密三维支持样本上的岭回归拟合；留出样本决定其惩罚强度、温度，以及源概率上的权重。'),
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

DEST.write_text(zh, encoding='utf-8', newline='\n')
print('OK: 5 replacement groups applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print('sha256:', hashlib.sha256(zh.encode('utf-8')).hexdigest())
