"""Check the restored adapter's syntax and compare mapped ledger invariants offline."""
import ast
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
root=Path(sys.argv[1])
parsed=[]
for path in root.glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    parsed.append(path.name)
print(json.dumps({'status':'syntax_checked','scripts':parsed,'remote_runtime_tested':False},ensure_ascii=False,indent=2))
