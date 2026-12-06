"""Launch exactly one declared experiment stage in a detached session."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('preflight', 'fit', 'predict', 'evaluate'), required=True)
    parser.add_argument('--key', default='preflight')
    parser.add_argument('--scope', choices=('d12', 'c24'), default='d12')
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    tag = '%s_%s_%s_s%d_a%d' % (args.key, args.scope, args.stage, args.seed, args.attempt)
    receipt = ROOT / 'logs' / (tag + '.job.json')
    if receipt.exists():
        raise RuntimeError('refuse existing launch receipt')
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='7', PYTHONUNBUFFERED='1')
    if args.stage == 'preflight':
        command = [PYTHON, '-I', '-B', str(ROOT / 'scripts/preflight.py')]
        out = ROOT / 'preflight'
        terminal = out / 'numerical_preflight.json'
    else:
        import hashlib
        manifest = ROOT / 'plans_v1/manifest.json'
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        out = ROOT / 'runs' / tag
        if out.exists():
            raise RuntimeError('refuse existing run output')
        command = [PYTHON, '-I', '-B', str(ROOT / ('code_v1/%s.py' % args.stage)),
                   '--manifest', str(manifest), '--manifest-sha256', digest,
                   '--key', args.key, '--scope', args.scope, '--seed', str(args.seed),
                   '--out-dir', str(out)]
        terminal = out / 'seal.json'
        if args.stage == 'predict':
            import hashlib
            candidates = []
            for path in (ROOT / 'runs').glob('%s_d12_fit_s*_a*' % args.key):
                seal_path = path / 'seal.json'
                if not seal_path.is_file():
                    continue
                seal = json.loads(seal_path.read_text(encoding='utf-8'))
                if seal.get('manifest_sha256') == digest and seal.get('status') == 'complete':
                    candidates.append(path)
            if not candidates:
                raise RuntimeError('no sealed fit under the current manifest for ' + args.key)
            fitdir = sorted(candidates)[-1]
            command += ['--fit-dir', str(fitdir), '--fit-seal',
                        hashlib.sha256((fitdir / 'seal.json').read_bytes()).hexdigest()]
        elif args.stage == 'evaluate':
            env['CUDA_VISIBLE_DEVICES'] = ''
            for suffix, seed in (('a', 20261106), ('b', 20261107)):
                found = []
                for path in (ROOT / 'runs').glob('%s_%s_predict_s%d_a*' % (args.key, args.scope, seed)):
                    seal_path = path / 'seal.json'
                    if not seal_path.is_file():
                        continue
                    seal = json.loads(seal_path.read_text(encoding='utf-8'))
                    if seal.get('manifest_sha256') == digest and seal.get('status') == 'complete':
                        found.append(path)
                if not found:
                    raise RuntimeError('no sealed prediction for %s seed %d' % (args.key, seed))
                preddir = sorted(found)[-1]
                command += ['--pred-dir-' + suffix, str(preddir), '--pred-seal-' + suffix,
                            hashlib.sha256((preddir / 'seal.json').read_bytes()).hexdigest()]
    if args.stage != 'evaluate':
        command = [PYTHON, '-I', '-B', str(ROOT / 'scripts/gpu_guard.py')] + command
    logfile = ROOT / 'logs' / (tag + '.log')
    launch = {'stage': args.stage, 'key': args.key, 'scope': args.scope, 'seed': args.seed,
              'out': str(out), 'success_file': str(terminal), 'log': str(logfile),
              'started': time.time(), 'command': command, 'physical_gpu': None if args.stage == 'evaluate' else 7}
    with logfile.open('xb') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    launch.update(pid=process.pid, pgid=process.pid)
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump(launch, stream, indent=2)
        stream.write('\n')
    pidfile = receipt.with_suffix('.pid')
    with pidfile.open('x', encoding='utf-8') as stream:
        stream.write(str(process.pid) + '\n')
    print(json.dumps({'receipt': str(receipt), 'pid': process.pid, 'pgid': process.pid,
                      'stage': args.stage, 'out': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
