#!/usr/bin/env python3
"""Capture one explicit command in a fresh local evidence file."""
import argparse
import json
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', required=True)
parser.add_argument('--timeout', type=int, default=60)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command[:1] == ['--'] else args.command
if not command or args.timeout < 1 or args.timeout > 600:
    raise ValueError('explicit command and bounded timeout required')
path = Path(args.out)
if path.exists():
    raise ValueError('fresh capture required')
started = time.monotonic()
result = subprocess.run(command, text=True, encoding='utf-8', capture_output=True, timeout=args.timeout)
value = dict(returncode=result.returncode, seconds=time.monotonic()-started,
             stdout=result.stdout, stderr=result.stderr)
with path.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(result.stdout, end='')
if result.stderr:
    print(result.stderr, end='')
raise SystemExit(result.returncode)
