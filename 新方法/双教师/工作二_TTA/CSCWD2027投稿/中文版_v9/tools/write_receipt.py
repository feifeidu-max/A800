# -*- coding: utf-8 -*-
"""Write the zh_v9 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v9 (English v18 -> v19)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'latest_version_toV': 149,
        'latest_change_files': ['intro_versions.md', 'main.tex'],
        'zip_snapshot': str(ROOT / '中文版_v8' / 'english_v19.zip'),
        'baseline': str(ROOT / '中文版_v8' / 'english_v19' / 'main.tex'),
        'baseline_sha256': sha('../中文版_v8/english_v19/main.tex')[:16],
        'baseline_bytes': 36451,
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 35894,
        'cloud_doc_chars': 23706,
        'cloud_vs_local_identical': True,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v9_a1.pdf',
        'bytes': 1566011,
        'pages': 6,
        'sha256': sha('compiled_zh_v9_a1.pdf'),
    },
    'checks': {
        'replacements': 39,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_bibs_parity': True,
        'graphics': ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'],
        'retired_terms_absent': ['读出(全部)', 'readoutrow', 'readoutbest', 'rowcolor', '本文源模型'],
        'pdf_key_strings_present': True,
    },
    'v19_changes_synced': [
        '标题/摘要：方法改名 支持引导分类器自适应（SGCA），线性读出→岭回归分类器',
        '引言：三项设计选择段重写；贡献改为“依次应对上述挑战”并列三点',
        '相关工作：开放词汇监督→三维分割中的语言线索',
        '主表移至问题定义之前：去增益行、去底纹，行名 HOP3D（Our Impl.）/SGCA',
        '方法：概述改为 SGCA 总述两段；四个小节改名并加 label（sglearn/sgcal/sgfusion/sgpred）',
        '折外校准小节收尾改为与源预测比较；新增 源—适配概率融合 小节',
        '查询点语义预测：新增最大分量给标签句',
        '图 2（注册增益）移入方法章；图 3（定性）与消融表移到实验章开头',
        '实验设置：比较方法段改写并加主表对比句；主要结果以 SGCA 为主语改写',
        '消融：新增 NLL 与查询 IoU 关系的说明段；容量表读出→分类器',
        '结论/致谢改写；全文加 sgsprose/sgnormal 段落排版宏',
    ],
    'deliberate_deviation': [
        'microtype 行用 iftex 守卫包裹（XeLaTeX 不支持 expansion）：英文原行保留在 ifPDFTeX 分支内',
    ],
}

out = HERE / 'verification' / 'zh_v9_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
