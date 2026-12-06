# -*- coding: utf-8 -*-
"""Write the zh_v163 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v163 (English v157 -> cloud v163)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'cloud_versions_synced': 'v158-v163 (latest toV=163)',
        'latest_change_files': ['main.tex', 'intro_versions.md (v159-v161)'],
        'zip_snapshot': str(ROOT / '中文版_v163' / 'english_v163.zip'),
        'baseline': str(ROOT / '中文版_v163' / 'english_v163' / 'main.tex'),
        'baseline_sha256': sha('english_v163/main.tex')[:16],
        'baseline_bytes': 36086,
        'diff_vs_previous': 'en_v157_to_v163.diff (205 lines)',
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 35340,
        'cloud_doc_chars': 22864,
        'cloud_vs_local_identical': True,
        'cloud_version_after_write': 50,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v163_a1.pdf',
        'bytes': 1559164,
        'pages': 6,
        'sha256': sha('compiled_zh_v163_a1.pdf'),
    },
    'checks': {
        'replacement_groups': 56,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_bibs_parity': True,
        'graphics': ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'],
        'table_structure_parity': 'plain tabular for ablation/capacity/reconstruction; main table keeps tabular* with tabcolsep=4pt',
        'retired_terms_absent': ['tabularx', 'tikz', 'metrichead', 'sgprose',
                                 'sgnormal', 'microtype', '读出', 'readoutrow',
                                 'readoutbest', 'rowcolor'],
        'pdf_key_strings_present': True,
    },
    'v163_changes_synced': [
        '移除 tabularx 与 tikz 依赖；删除自定义 metrichead 颜色，表头改用 HTML cellcolor',
        '主表改为 tabcolsep=4pt（去掉 7.5pt 字号与 1.1 倍行距）；消融/容量/重建表改用原生 tabular',
        '摘要结尾拆为三句：匹配对比 / IoU 提升 / 相同标注与冻结权重',
        '引言：一小组带标注的新类支持、过拟合表述、查询数据落点、源分类器、下采样单元共享',
        '贡献三条措辞更新（稀疏标注房间、复用拟合、每组配对取得更高查询 HM）',
        '相关工作：去掉 noindent、HOP3D 组织基类与新类原型、语言线索段与分类器适配段收束',
        '问题定义：基数/零值定义/适配分类器矩阵的表述',
        '方法：所得类别分数、复制到每个点、类别—场景权重效果补句、57/30 类情形表述',
        '折外校准开头新增“留出支持点不参与打分拟合、源分类器保持冻结”两句',
        '融合与查询：推理期间固定、设定一次并复用；预测段细化表述',
        '实验：去除重复点、冻结 HOP3D 复现、每组注册相同设置、舍入前配对分数',
        '主要结果基类 IoU 改为“变化较小”；迁移段同一对推理种子；逐点标签变化改写',
        '消融：冻结预测头 NLL 降低 42.4%；独立查询评估表述',
        '容量表“一半的分类器系数”；邻域重建独立诊断段并指出分组融合增益最大',
        '结论改为不改变编码器、不增加标注；致谢加“经费”',
    ],
    'deliberate_deviation': [],
}

out = HERE / 'verification' / 'zh_v163_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
