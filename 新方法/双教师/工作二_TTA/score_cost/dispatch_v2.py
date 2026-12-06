#!/usr/bin/env python3
"""Reuse the sealed single-arm dispatcher for the fixed V2 initialization protocol."""
import hashlib
import importlib.util
from pathlib import Path

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_cost_v2_20261108'
REFERENCE = BASE / 'work2_score_cost_20261108/code_dispatch_v1/dispatch.py'
REFERENCE_SHA = 'e9e7a8b8111c2342285eaa955dfdfca1e31f23889084cb162903ab085e2f166e'


def main():
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed dispatcher reference changed')
    spec = importlib.util.spec_from_file_location('_cost_v2_dispatch', str(REFERENCE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.SELF = ROOT / 'code_dispatch_v1/dispatch.py'
    module.FIXED = dict(module.FIXED, protocol='8590c06b80e30f02be85aae44c83234a137da5ca7d59a8351e2fb9c3a3be4799')
    module.name_of = lambda round_index, arm, attempt: 'cost_v2_round{}_{}_attempt{}'.format(round_index, arm, attempt)
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
