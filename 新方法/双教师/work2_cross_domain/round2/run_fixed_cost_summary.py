"""Run the frozen cost summarizer on the recorded fixed86 delivery paths."""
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
    evidence = root / 'evidence/fixed86_confirmation_v1'
    old = root / 'evidence/round2_confirmation_v1'
    argv = [sys.executable, '-I', '-B', str(root / 'round2/summarize_fixed86_costs.py'),
        '--predictions-meta', str(evidence / 'predictions_meta'),
        '--training-costs', str(root / 'thesis/training_costs_v1/training_costs.json'),
        '--supplement-summary', str(root / 'evidence/lf1_supplement_v1/train/training_summary.json'),
        '--supplement-stage', str(root / 'evidence/lf1_supplement_v1/train/status.json'),
        '--historical-prediction-costs', str(root / 'thesis/prediction_costs_v1/prediction_costs.json'),
        '--out', str(Path(args.out).resolve())]
    for name in ('base', 'linear', 'protected'):
        argv.extend(['--cost-report', str(evidence / ('cost/fixed_cost_' + name + '01.json'))])
    for name in ('replay_diag01', 'replay_diag02', 'prefix_formal01', 'prefix_diag01',
                 'observed_prefix01', 'observed_prefix02', 'fixed_prefix01', 'fixed_prefix03',
                 'fixed_prefix04', 'fixed_multi01', 'fixed_multi02'):
        argv.extend(['--research-stage', name + '=' + str(old / name / 'status.json')])
    argv.extend(['--research-stage', 'cost_base02_failed=' + str(old / 'cost/cost_base02_failed/status.json')])
    return subprocess.run(argv, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
