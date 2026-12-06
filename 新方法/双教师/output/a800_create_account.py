import ast
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

if len(sys.argv) != 3 or sys.argv[1] not in ("inspect", "create"):
    raise SystemExit("usage: a800_create_account.py inspect|create username")
mode, username = sys.argv[1:]
if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", username):
    raise SystemExit("invalid username")
source = Path(__file__).with_name("a800_yezefeng_admin.py").read_text(encoding="utf-8")
constants = {}
for node in ast.parse(source).body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in ("REMOTE_WRAPPER", "INSPECT_CODE", "CREATE_CODE"):
                constants[target.id] = ast.literal_eval(node.value)
password = sys.stdin.read().rstrip("\r\n")
if not password:
    raise SystemExit("root password must be supplied on standard input")
code = constants["INSPECT_CODE" if mode == "inspect" else "CREATE_CODE"].replace("yezefeng", username)
result = subprocess.run(["ssh", "-o", "ConnectTimeout=25", "a800", "python3 -c " + shlex.quote(constants["REMOTE_WRAPPER"])], input=json.dumps({"password": password, "code": code}), text=True, encoding="utf-8")
sys.exit(result.returncode)
