"""Run final delivery checks after the manually reviewed documents are frozen."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = dict(workspace=root,
        score=root / 'evidence/fixed86_confirmation_v1/score/fixed_score01.json',
        registry=root / 'evidence/round2_confirmation_v1/fixed_registry01/models.json',
        audit=root / 'evidence/fixed86_confirmation_v1/audit/audit.json',
        tables=root / 'evidence/fixed86_confirmation_v1/audit/tables.json',
        analysis=root / 'thesis/fixed_analysis_v2/analysis.json',
        costs=root / 'thesis/fixed_costs_v1/costs.json',
        out=Path(args.out).resolve())
    argv = [sys.executable, '-I', '-B', str(root / 'round2/check_thesis_delivery.py')]
    for key, value in paths.items():
        argv.extend(['--' + key, str(value)])
    return subprocess.run(argv, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
