#!/usr/bin/env python3
"""Reconnect only the read-only supervisor of an already started stage."""
import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage', choices=('select', 'smoke', 'dev12', 'dev24', 'evaluate12', 'evaluate24'), required=True)
parser.add_argument('--attempt', type=int, default=1)
args = parser.parse_args()
if args.attempt < 1:
    raise ValueError('positive attempt required')
raise SystemExit(subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).with_name('supervise.py')),
                                 'watch', '--stage', args.stage, '--attempt', str(args.attempt)]).returncode)