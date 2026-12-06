# -*- coding: utf-8 -*-
"""Write the zh_v164 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v164 (English v163 -> cloud v164)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'cloud_versions_synced': 'v164 (latest toV=164)',
        'latest_change_files': ['main.tex'],
        'zip_snapshot': str(ROOT / '中文版_v164' / 'english_v164.zip'),
        'baseline': str(ROOT / '中文版_v164' / 'english_v164' / 'main.tex'),
        'baseline_sha256': sha('english_v164/main.tex')[:16],
        'baseline_bytes': 36081,
        'diff_vs_previous': 'en_v163_to_v164.diff (12 lines)',
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 35316,
        'cloud_doc_chars': 22850,
        'cloud_vs_local_identical': True,
        'cloud_version_after_write': 53,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v164_a1.pdf',
        'bytes': 1557106,
        'pages': 6,
        'sha256': sha('compiled_zh_v164_a1.pdf'),
    },
    'checks': {
        'replacement_groups': 4,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_parity': True,
        'retired_headings_absent': ['从支持匹配到联合分割', '三维中的语言线索', '分类器适配。'],
        'new_headings_present': ['少样本与广义场景分割', '闭式适配与校准预测'],
        'pdf_key_strings_present': True,
    },
    'v164_changes_synced': [
        '相关工作第一段小标题：从支持匹配到联合分割 → 少样本与广义场景分割',
        '相关工作第二段去掉小标题（直接以 OpenScene 开头）',
        '相关工作第三段小标题：分类器适配 → 闭式适配与校准预测',
    ],
    'deliberate_deviation': [],
}

out = HERE / 'verification' / 'zh_v164_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
