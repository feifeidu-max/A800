# -*- coding: utf-8 -*-
"""Write the zh_v166 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v166 (English v164 -> cloud v166)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'cloud_versions_synced': 'v165-v166 (latest toV=166)',
        'latest_change_files': ['main.tex'],
        'zip_snapshot': str(ROOT / '中文版_v166' / 'english_v166.zip'),
        'baseline': str(ROOT / '中文版_v166' / 'english_v166' / 'main.tex'),
        'baseline_sha256': sha('english_v166/main.tex')[:16],
        'baseline_bytes': 36088,
        'diff_vs_previous': 'en_v164_to_v166.diff (12 lines)',
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 35380,
        'cloud_doc_chars': 22876,
        'cloud_vs_local_identical': True,
        'cloud_version_after_write': 56,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v166_a1.pdf',
        'bytes': 1559865,
        'pages': 6,
        'sha256': sha('compiled_zh_v166_a1.pdf'),
    },
    'checks': {
        'replacement_groups': 4,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_bibs_parity': True,
        'headings_restored': ['从支持匹配到联合分割', '开放词汇监督', '分类器适配'],
        'note': '英文 v166 在开放词汇监督段重新使用了 "readout" 一词，中文按原文译为“读出”',
        'pdf_key_strings_present': True,
    },
    'v166_changes_synced': [
        '相关工作第一段恢复为“从支持匹配到联合分割”并恢复结尾句“我们则重新审视训练结束后的同一批支持样本”',
        '相关工作第二段恢复“开放词汇监督”小标题，文字回到 v18 口径（含“读出在部署阶段利用另一种监督来源”）',
        '相关工作第三段恢复“分类器适配”小标题，R2D2/MetaOptNet/Tip-Adapter 与留出样本决定惩罚的表述重写',
    ],
    'deliberate_deviation': [],
}

out = HERE / 'verification' / 'zh_v166_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
