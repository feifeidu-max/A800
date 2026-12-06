"""Prepare one immutable three-scene numerical diagnostic request, without launch."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    assert args.attempt.replace('_', '').isalnum()
    folder = Path(__file__).resolve().parents[1] / 'stage_requests'
    request = json.loads((folder / 'prefix_formal01.json').read_text(encoding='utf-8'))
    argv = request['argv']
    pos = argv.index('--prefix')
    del argv[pos:pos+2]
    root = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu'
    argv[3] = root + '/round2/fixedmulticode01/run_fixed_multiscene_probe.py'
    argv[argv.index('--out') + 1] = root + '/round2/' + args.attempt
    argv.extend(['--replay-code-root', root + '/round2/replaycode01',
        '--runtime-code-root', root + '/round2/fixedruntimecode02',
        '--policy', root + '/round2/fixedpolicy01/policy.json',
        '--expected-runtime-sha256', '939f6ca1e42f97a1e09acb7f2ba71fcd66c2a5f050ce5a49008f7450d2f57f89',
        '--expected-policy-sha256', '27d91b41241d3c09755ad8de8cabc87ee7ac1b4eca1a5fe6b8591b33f3e41387'])
    with (folder / (args.attempt + '.json')).open('x', encoding='utf-8') as stream:
        json.dump(request, stream, indent=2)
    print(folder / (args.attempt + '.json'))


if __name__ == '__main__':
    main()
