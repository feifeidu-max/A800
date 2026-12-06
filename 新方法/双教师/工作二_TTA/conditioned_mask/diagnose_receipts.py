#!/usr/bin/env python3
"""Diagnose a local/remote JSON receipt difference without changing either file."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('local', type=Path)
p.add_argument('remote', type=Path)
a = p.parse_args()
x, y = a.local.read_bytes(), a.remote.read_bytes()
result = {'local_bytes': len(x), 'remote_bytes': len(y),
          'local_sha256': hashlib.sha256(x).hexdigest(),
          'remote_sha256': hashlib.sha256(y).hexdigest(),
          'local_crlf': x.count(b'\r\n'), 'remote_crlf': y.count(b'\r\n'),
          'lf_normalized_equal': x.replace(b'\r\n', b'\n') == y.replace(b'\r\n', b'\n'),
          'json_equal': json.loads(x) == json.loads(y)}
print(json.dumps(result, indent=2))
if not result['json_equal'] or not result['lf_normalized_equal']:
    raise SystemExit(1)
