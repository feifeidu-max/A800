"""Read-only AST scan of the real pointcept package used by the HOP3D config."""
import ast
import json
import re
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
PC = ROOT / 'repo/pointcept'
out = {'external_by_file': {}, 'external_modules': [], 'definitions': {},
       'flash_context': [], 'package_init': [], 'builder_models': []}

stdlib = {
    'abc', 'argparse', 'ast', 'base64', 'bisect', 'builtins', 'collections',
    'contextlib', 'copy', 'csv', 'ctypes', 'dataclasses', 'datetime', 'enum',
    'fcntl', 'functools', 'glob', 'hashlib', 'heapq', 'importlib', 'inspect',
    'io', 'itertools', 'json', 'logging', 'math', 'multiprocessing', 'numbers',
    'operator', 'os', 'pathlib', 'pickle', 'random', 're', 'shutil', 'signal',
    'socket', 'statistics', 'string', 'struct', 'subprocess', 'sys', 'tempfile',
    'textwrap', 'threading', 'time', 'traceback', 'types', 'typing', 'unittest',
    'urllib', 'uuid', 'warnings', 'weakref', 'zipfile', 'zlib',
}

files = [p for p in PC.rglob('*.py') if p.is_file()]
allmods = set()
for p in files:
    try:
        tree = ast.parse(p.read_text(encoding='utf-8', errors='replace'))
    except (SyntaxError, OSError):
        continue
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split('.')[0])
    ext = sorted(m for m in mods if m not in stdlib and m != 'pointcept')
    if ext:
        out['external_by_file'][str(p.relative_to(ROOT))] = ext
        allmods.update(ext)
out['external_modules'] = sorted(allmods)

# Class / function definitions on the real readout path.
targets = ('RegisTrainSegmentor', 'PT-v3m1', 'PDNorm', 'BackboneLoader',
           'GFSSemSegTester', 'GFS_VL_Trainer')
for p in files:
    try:
        text = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        continue
    for name in targets:
        if re.search(r'^(class|def)\s+' + re.escape(name) + r'\b', text, re.M) or \
           ('type="%s"' % name) in text or ("type='%s'" % name) in text:
            out['definitions'].setdefault(name, []).append(str(p.relative_to(ROOT)))

# Show all lines mentioning flash_attn with file:line (paths only + short line).
for p in files:
    try:
        lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        continue
    for i, line in enumerate(lines, 1):
        if 'flash_attn' in line:
            out['flash_context'].append({'file': str(p.relative_to(ROOT)), 'line': i,
                                         'text': line.strip()[:180]})

init = PC / '__init__.py'
if init.is_file():
    out['package_init'] = init.read_text(encoding='utf-8', errors='replace').splitlines()[:80]

builder = PC / 'models/builder.py'
if builder.is_file():
    out['builder_models'] = builder.read_text(encoding='utf-8', errors='replace').splitlines()[:80]
print(json.dumps(out, ensure_ascii=False, indent=2))
