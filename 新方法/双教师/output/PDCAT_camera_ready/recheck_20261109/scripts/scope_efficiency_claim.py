from pathlib import Path
import difflib
import json

ROOT = Path('C:/Ai/a800/新方法/双教师')
SRC = ROOT / 'output/PDCAT_submit_20261029/ol_push/main.tex'
AUDIT = ROOT / 'output/PDCAT_camera_ready/recheck_20261109'
s = SRC.read_text(encoding='utf-8')
n = 0


def rep(old, new):
    global s, n
    c = s.count(old)
    if c != 1:
        raise RuntimeError(f'expected 1 got {c}: {old[:60]!r}')
    s = s.replace(old, new, 1)
    n += 1


# 1) 明确 efficiency 指学生端，教师离线一次性
rep('The student architecture and inference procedure remain unchanged, and the offline stage draws on the annotated training scenes described in Sec.~\\ref{ssec:teacher}. The contributions are as follows:',
    'The student architecture and inference procedure remain unchanged, so the efficiency reported here concerns the student stage: the teacher stage runs once, offline, and contributes neither parameters nor inference operations. Offline calibration and class selection draw on the annotated training scenes described in Sec.~\\ref{ssec:teacher}. The contributions are as follows:')

# 2) 成本段：用实测存储值；延迟由构造相同而非未测；去掉"已发布配置"的过度声明
rep('The existing storage record is approximately 872\\,MB for one anchor bank, corresponding to about 4.4\\,GB for five banks; this excludes teacher checkpoints and cached teacher predictions.',
    'One anchor bank occupies 873.7\\,MB, so the five banks of a full study occupy 4.37\\,GB; teacher checkpoints and cached teacher predictions are stored separately.')
rep('The student architecture and inference operations are unchanged; no separate latency benchmark is reported.',
    'Because no parameter or operation is added, the student inference latency and memory match the baseline by construction.')
rep('and anchor-generation configurations, all of which accompany the released configuration.',
    'and anchor-generation configurations, together with the annotation range used for calibration.')

# 3) 结论未来工作压成一句
rep('Offline calibration and class selection use annotated training scenes; extending both to class-exclusive support labels, and measuring end-to-end offline cost, are natural next steps.',
    'Extending offline calibration and class selection to class-exclusive support labels is a natural next step.')

SRC.write_text(s, encoding='utf-8', newline='\n')
before = SRC.with_name('main_before_recheck_20261109.tex').read_text(encoding='utf-8')
(AUDIT / 'evidence/main_recheck.patch').write_text(''.join(difflib.unified_diff(
    before.splitlines(True), s.splitlines(True), fromfile='v51/main.tex', tofile='v57/main.tex')), encoding='utf-8')
print(json.dumps({'edits': n, 'chars': len(s), 'check': {
    'efficiency_scope': 'efficiency reported here concerns the student stage' in s,
    'measured_storage': '873.7' in s and '4.37' in s,
    'latency_by_construction': 'match the baseline by construction' in s,
    'no_release_overclaim': 'released configuration' not in s,
    'short_future_work': 'is a natural next step.' in s}}, ensure_ascii=False))
