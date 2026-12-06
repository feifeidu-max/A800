# -*- coding: utf-8 -*-
"""Write the zh_v171 sync receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


receipt = {
    'sync': 'zh_v171 (English v166 -> cloud v171)',
    'date': '2026-11-29',
    'english': {
        'project': '6b08f7b548be0fb580a48892',
        'cloud_versions_synced': 'v167-v171 (latest toV=171)',
        'latest_change_files': ['main.tex', 'intro_versions.md (v169, v171)'],
        'zip_snapshot': str(ROOT / '中文版_v171' / 'english_v171.zip'),
        'baseline': str(ROOT / '中文版_v171' / 'english_v171' / 'main.tex'),
        'baseline_sha256': sha('english_v171/main.tex')[:16],
        'baseline_bytes': 36027,
        'diff_vs_previous': 'en_v166_to_v171.diff (16 lines)',
    },
    'chinese': {
        'project': '6b092edccd199abb27fbcb5b',
        'output': 'main_zh.tex',
        'sha256': sha('main_zh.tex'),
        'bytes': 35432,
        'cloud_doc_chars': 22912,
        'cloud_vs_local_identical': True,
        'cloud_version_after_write': 59,
    },
    'compile': {
        'status': 'Compile finished with 6 warnings',
        'errors': 0,
    },
    'pdf': {
        'file': 'compiled_zh_v171_a1.pdf',
        'bytes': 1557185,
        'pages': 6,
        'sha256': sha('compiled_zh_v171_a1.pdf'),
    },
    'checks': {
        'replacement_groups': 5,
        'equations_byte_identical_vs_english': '10/10',
        'env_counts_parity_with_english': True,
        'labels_refs_cites_bibs_parity': True,
        'pdf_key_strings_present': True,
    },
    'v171_changes_synced': [
        '摘要重写：语义地图作为人与机器人共同参照；SGCA 用训练分割器的标注拟合岭回归；相同冻结 ScanNet++ 五样本权重上 HM 34.339→39.186',
        '引言第一段改为“水槽地标”叙事：扫描捕捉几何但地图误标为架子则无法指认；稠密标注代价高；GFS-PCS 联合识别',
        '相关工作：GFS-VL 训练“三维联合分割器”',
        '相关工作末句：按类别与场景均衡稠密三维支持样本上的岭回归拟合；留出样本决定惩罚、温度与源概率权重',
    ],
    'deliberate_deviation': [],
}

out = HERE / 'verification' / 'zh_v171_receipt_a1.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print('receipt written:', out)
