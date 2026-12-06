"""Prepare explicit fixed-numerics production stages; never submit or chain."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

RUN = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu'


def set_option(argv, option, value):
    if option in argv:
        argv[argv.index(option) + 1] = value
    else:
        argv.extend([option, value])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('predict', 'score', 'cost_base', 'cost_linear', 'cost_protected'), required=True)
    ap.add_argument('--attempt', required=True)
    args = ap.parse_args()
    assert args.attempt.replace('_', '').isalnum()
    folder = Path(__file__).resolve().parents[1] / 'stage_requests'
    template = {'predict': 'final_predictions01', 'score': 'final_score01',
                'cost_base': 'cost_base02', 'cost_linear': 'cost_linear02', 'cost_protected': 'cost_protected02'}[args.stage]
    request = json.loads((folder / (template + '.json')).read_text(encoding='utf-8'))
    argv = request['argv']
    if args.stage == 'predict':
        argv[3] = RUN + '/round2/predcode04/run_frozen_head_predictions.py'
        set_option(argv, '--registry', RUN + '/round2/fixed_registry01/models.json')
        set_option(argv, '--out', RUN + '/round2/fixed_predictions01')
    elif args.stage == 'score':
        argv[3] = RUN + '/round2/predcode04/score_frozen_heads.py'
        set_option(argv, '--predictions', RUN + '/round2/fixed_predictions01')
        set_option(argv, '--out-json', RUN + '/evidence/fixed_score01.json')
        set_option(argv, '--out-md', RUN + '/evidence/fixed_score01.md')
    else:
        argv[3] = RUN + '/round2/fixedcostcode01/benchmark_single_model.py'
        set_option(argv, '--prediction-code-root', RUN + '/round2/predcode04')
        set_option(argv, '--predictions', RUN + '/round2/fixed_predictions01')
        set_option(argv, '--out', RUN + '/evidence/' + args.attempt + '.json')
    if args.stage != 'score':
        set_option(argv, '--runtime-code-root', RUN + '/round2/fixedruntimecode02')
        set_option(argv, '--runtime-policy', RUN + '/round2/fixedpolicy01/policy.json')
        set_option(argv, '--numerical-validation', RUN + '/evidence/fixed_numerical_validation01.json')
    with (folder / (args.attempt + '.json')).open('x', encoding='utf-8') as stream:
        json.dump(request, stream, indent=2)
    print(folder / (args.attempt + '.json'))


if __name__ == '__main__':
    main()
