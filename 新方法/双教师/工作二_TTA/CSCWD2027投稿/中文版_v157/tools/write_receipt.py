# -*- coding: utf-8 -*-
"""Write the zh_v157 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v157 (English v19 -> cloud v157)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'cloud_versions_synced': 'v150-v157 (latest toV=157)',
        'latest_change_files': ['main.tex'] + ['intro_versions.md (v151, v154)'],
        'zip_snapshot': str(ROOT / '中文版_v157' / 'english_v157.zip'),
        'baseline': str(ROOT / '中文版_v157' / 'english_v157' / 'main.tex'),
        'baseline_sha256': sha('english_v157/main.tex')[:16],
        'baseline_bytes': 35392,
        'diff_vs_previous': 'en_v19_to_v157.diff (156 lines)',
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 34863,
        'cloud_doc_chars': 22911,
        'cloud_vs_local_identical': True,
        'cloud_version_after_write': 47,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v157_a1.pdf',
        'bytes': 1560489,
        'pages': 6,
        'sha256': sha('compiled_zh_v157_a1.pdf'),
    },
    'checks': {
        'replacement_groups': 38,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_bibs_parity': True,
        'graphics': ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'],
        'retired_terms_absent': ['sgprose', 'sgnormal', 'microtype', 'parfillskip',
                                 '读出', 'readoutrow', 'readoutbest', 'rowcolor'],
        'float_placements_match_v157': '[t] for all floats (the [!t] experiment reverted)',
        'pdf_key_strings_present': True,
    },
    'v157_changes_synced': [
        '撤销排版实验：删除 microtype/iftex 守卫与 sgprose/sgnormal 宏，浮动体还原为 [t]',
        '标题加前缀 SGCA：SGCA：面向广义少样本三维点云分割的支持引导分类器自适应',
        '贡献第 2 条改为“在完整支持库上拟合一次即可服务所有查询场景”',
        '相关工作三段精简：PIFS/联合识别措辞、语言线索小节改名、分类器适配段收束',
        '问题定义收尾：非负点权重、ρ 控制 Frobenius 惩罚的表述',
        '方法概述第 2 段、折外校准首段、查询融合收尾、查询点预测首段均精简',
        '实验实现段：主表对比句改为“对比原始 HOP3D 分类器与 SGCA”',
        '主要结果：SGCA 使全部 20 组匹配配对取得 HM 提升；ScanNet200 基类 IoU 改报 67.04→67.08',
        '迁移段新增：ScanNet200 一样本/五样本平均增益 0.399/0.722，ScanNet++ 一样本 2.549',
        'NLL 段精简；邻域重建段新增 β=0.75 与 β=1 两位小数一致的说明',
    ],
    'deliberate_deviation': [],
}

out = HERE / 'verification' / 'zh_v157_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
