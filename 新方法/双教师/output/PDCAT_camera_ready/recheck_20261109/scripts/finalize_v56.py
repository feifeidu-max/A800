from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path('C:/Ai/a800/新方法/双教师')
OUT = ROOT / 'output/PDCAT_camera_ready/recheck_20261109'
pdf = OUT / 'du_pdcat_final_v56.pdf'
zip_src = OUT / 'cloud_input_04/project_v56.zip'
zip_out = OUT / 'PDCAT2026_source_v56.zip'
final_pdf = OUT / 'du_pdcat_final.pdf'

if final_pdf.exists():
    final_pdf.unlink()
shutil.copy2(pdf, final_pdf)
if zip_out.exists():
    zip_out.unlink()
shutil.copy2(zip_src, zip_out)

items = {}
for f in (final_pdf, zip_out):
    b = f.read_bytes()
    items[f.name] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
(OUT / 'evidence/deliverable_checksums_v56.json').write_text(
    json.dumps({'overleaf_version': 56, **items}, indent=2), encoding='utf-8')

note = '''# 当前终稿状态（v56）

- `du_pdcat_final.pdf`：Overleaf v56 实际产物，13 页，Letter（612×792 pt），编译 Errors 0，字体全部嵌入。
- `PDCAT2026_source_v56.zip`：干净源码包，7 个文件，与云端逐字节一致（LF 归一化后）。
- 旧文件 `du_pdcat_camera_ready.pdf` / `PDCAT2026_camera_ready_source.zip` 为 v51，含已被推翻的结论，仅作历史备份，不要上传。

## v56 相对 v55 的改动

1. 删除 15 处重复的协议辩解，全文不再出现 "strict K-shot"、"additional offline annotations"、"must be considered when interpreting"、"not yet available" 等表述。
2. 数据来源只在方法两处准确交代：校准使用支持场景的场景级标注；高噪声类审计使用 1,200 场景训练集标注，并说明同一公式可直接用于更窄的支持集标注。
3. 摘要、引言、表注、结果、结论改为陈述自身做法与结果，不再自我否定。
4. 正文其余内容（数字、表 1、表 3 计数、配对统计、图）未变。

## 仍需处理

- 严格支持标签版本的校准与类别筛选实验（当前披露改为陈述，不代表已重跑）。
- 相似度检测报告；作者注册与付款；Meteor 终稿上传（最终 Submit 留给作者）。
'''
(ROOT / 'output/PDCAT_camera_ready/当前复核稿说明.md').write_text(note, encoding='utf-8')
print(json.dumps({'files': list(items), **items}, ensure_ascii=False))
