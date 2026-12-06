#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract the startup config pretty-text from a Pointcept train.log into a .py config."""
import os
import re
import sys

log_path, out_path = sys.argv[1], sys.argv[2]
lines = open(log_path, errors="replace").read().splitlines()
start = None
for i, line in enumerate(lines):
    if "Config:" in line and "INFO" in line:
        start = i + 1
        break
assert start is not None, "Config: block not found in %s" % log_path
block = []
for line in lines[start:]:
    if re.match(r"^\[\d{4}-\d{2}-\d{2} ", line):
        break
    block.append(line)
text = "\n".join(block).rstrip() + "\n"
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
open(out_path, "w").write(text)
print("[extract] %s -> %s (%d lines)" % (log_path, out_path, len(block)))
