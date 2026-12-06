"""Write one reviewable stage request; never submit or schedule work."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = '/duqifei/duqifei/fewshot/HOP3D'
RUN = ROOT + '/dual_teacher_v4/work2_cross_domain_20261106_gpu'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
SOURCE = ROOT + '/exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1'
TARGET = '/datasets/public/ScanNetpp'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['verify', 'cache', 'train', 'predict', 'score'], required=True)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--live', default='live_verification02.json')
    parser.add_argument('--cache', default='cache01')
    parser.add_argument('--training', default='training01')
    parser.add_argument('--predictions', default='predictions01')
    args = parser.parse_args()
    for value in vars(args).values():
        if '/' in value or '\\' in value or '..' in value:
            raise ValueError('Names must be path-free')
    code = RUN + '/snapshots/' + args.snapshot
    spec = code + '/execution_spec_gpu.json'
    if args.stage == 'verify':
        argv = [PYTHON, '-I', '-u', code + '/verify_live.py', '--root', ROOT, '--target-root', TARGET,
                '--protocol', code + '/evidence/protocol_7plus18_candidate.json',
                '--registration', code + '/evidence/target_k5_trial1_manifest.json',
                '--source-config', SOURCE + '/config.py', '--weight', SOURCE + '/model/model_best.pth',
                '--snapshot-dir', code + '/evidence/source_snapshot_20261106', '--execution-spec', spec,
                '--out', RUN + '/evidence/' + args.live]
    elif args.stage == 'cache':
        argv = [PYTHON, '-u', code + '/build_support_cache.py', '--repository-root', ROOT,
                '--config', SOURCE + '/config.py', '--weight', SOURCE + '/model/model_best.pth',
                '--target-config', ROOT + '/configs/scannetpp/phase2_entropy_256_k5_5.py',
                '--target-root', TARGET, '--execution-spec', spec, '--output', RUN + '/' + args.cache]
    elif args.stage == 'train':
        argv = [PYTHON, '-u', code + '/run_head_training.py', '--cache', RUN + '/' + args.cache,
                '--output', RUN + '/' + args.training, '--execution-spec', spec]
    elif args.stage == 'predict':
        argv = [PYTHON, '-u', code + '/run_query_predictions.py', '--repository', ROOT,
                '--source-config', SOURCE + '/config.py', '--source-weight', SOURCE + '/model/model_best.pth',
                '--target-root', TARGET, '--training-dir', RUN + '/' + args.training,
                '--cache-dir', RUN + '/' + args.cache, '--execution-spec', spec,
                '--live-verification', RUN + '/evidence/' + args.live,
                '--out', RUN + '/' + args.predictions, '--resume']
    else:
        argv = [PYTHON, '-u', code + '/score_predictions.py', '--predictions', RUN + '/' + args.predictions,
                '--target-root', TARGET, '--execution-spec', spec,
                '--out-json', RUN + '/evidence/' + args.attempt + '.json',
                '--out-md', RUN + '/evidence/' + args.attempt + '.md']
    value = dict(repository_root=ROOT, lock_file=RUN + '/gpu7.lock', uses_gpu=args.stage != 'score',
                 acceptable_returncodes=[0, 3] if args.stage == 'score' else [0], argv=argv)
    destination = HERE / 'stage_requests' / (args.attempt + '.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    print(str(destination))


if __name__ == '__main__':
    main()
