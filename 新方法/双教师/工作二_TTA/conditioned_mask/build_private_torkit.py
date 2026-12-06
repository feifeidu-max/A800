#!/usr/bin/env python3
"""Build an audited CUDA extension into task-private directories without changing the environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import time

COMMIT = '235ecf60497271136f5552cb45bb7cf75ab1cb09'
ARCHIVE_SHA = 'a59c8eedfdfbb60ae263c1ef7e0a440dd14249f20560ee811051e9cc11a4e281'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def group_alive(pgid):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid and fields[0] not in ('Z', 'X'):
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
    return False


def stop(child, grace_seconds=10):
    pgid = child.pid
    try:
        if group_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic()+grace_seconds
            while group_alive(pgid) and time.monotonic() < deadline:
                child.poll()
                time.sleep(0.05)
            if group_alive(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic()+5
                while group_alive(pgid) and time.monotonic() < deadline:
                    child.poll()
                    time.sleep(0.05)
                if group_alive(pgid):
                    raise RuntimeError('Owned compiler process group did not exit')
    finally:
        child.wait(timeout=5)


def execute(argv, env, cwd, logpath, seconds):
    with logpath.open('xb') as log:
        child = None
        try:
            child = subprocess.Popen(argv, env=env, cwd=str(cwd), stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            rc = child.wait(timeout=seconds)
            if rc != 0:
                raise RuntimeError('Build step returned '+str(rc)+': '+logpath.name)
        finally:
            if child is not None:
                stop(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--target-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() or args.target_dir.exists():
        raise RuntimeError('Build attempt and private target must be new')
    source = args.asset_dir/'source'
    archive = args.asset_dir/('torkit3d_'+COMMIT+'.zip')
    receipt = json.loads((args.asset_dir/'source_receipt.json').read_text())
    if (receipt['commit'] != COMMIT or receipt['status'] != 'completed'
            or sha(archive) != ARCHIVE_SHA
            or sha(args.asset_dir/'source_receipt.json') != '5729518644a822fb7068924d5c94f5c3b8af12c5e1f8b8b66040a3c72cffbe60'):
        raise RuntimeError('Source identity mismatch')
    expected = receipt['files']
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if actual != set(expected):
        raise RuntimeError('Source file set differs from reviewed archive')
    for name, info in expected.items():
        relative = PurePosixPath(name)
        path = source.joinpath(*relative.parts)
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or sha(path) != info['sha256']:
            raise RuntimeError('Source file changed: '+name)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    args.target_dir.parent.mkdir(parents=True, exist_ok=True)
    work = args.out_dir/'build_source'
    shutil.copytree(source, work)
    wheels = args.out_dir/'wheels'
    wheels.mkdir()
    temporary = args.out_dir/'tmp'
    temporary.mkdir()
    prefix = Path(sys.prefix)
    env = os.environ.copy()
    for key in ('NVCC_FLAGS', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'CUDAHOSTCXX',
                'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='', CUDA_HOME=str(prefix), FORCE_CUDA='1',
               TORCH_CUDA_ARCH_LIST='8.0', MAX_JOBS='4', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               CC='/usr/bin/gcc-11', CXX='/usr/bin/g++-11',
               CUDACXX=str(prefix/'bin/nvcc'),
               PATH=str(prefix/'bin')+os.pathsep+env.get('PATH', ''),
               TMPDIR=str(temporary), PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PYTHONUNBUFFERED='1')
    neutral = Path(__file__).resolve().parent
    started = time.monotonic()
    record = dict(status='running', source_commit=COMMIT, archive_sha256=ARCHIVE_SHA,
                  original_source_manifest_sha256=sha(args.asset_dir/'source_receipt.json'),
                  builder_sha256=sha(Path(__file__)), python=sys.executable, cpu_threads=4,
                  cuda_home=str(prefix), cuda_arch='8.0', site_packages_modified=False,
                  gpu_forward=False, build_network=False, source_sha256_before={k: v['sha256'] for k, v in expected.items()})
    save(args.out_dir/'build.json', record)
    try:
        argv = [sys.executable, '-I', '-m', 'pip', 'wheel', '--no-index', '--no-deps',
                '--no-build-isolation', '--no-cache-dir', '--wheel-dir', str(wheels), str(work)]
        record['wheel_argv'] = argv
        save(args.out_dir/'build.json', record)
        print('开始私有扩展构建：CPU4、CUDA11.8、无GPU前向', flush=True)
        execute(argv, env, neutral, args.out_dir/'wheel.log', 600)
        candidates = list(wheels.glob('torkit3d-*.whl'))
        if len(candidates) != 1:
            raise RuntimeError('Expected exactly one private wheel')
        wheel = candidates[0]
        record['wheel_sha256'] = sha(wheel)
        record['wheel_file'] = wheel.name
        argv = [sys.executable, '-I', '-m', 'pip', 'install', '--no-index', '--no-deps',
                '--no-compile', '--no-cache-dir', '--target', str(args.target_dir), str(wheel)]
        record['install_argv'] = argv
        save(args.out_dir/'build.json', record)
        execute(argv, env, neutral, args.out_dir/'install.log', 60)
        package = args.target_dir/'torkit3d'
        files = {p.relative_to(args.target_dir).as_posix(): sha(p) for p in package.rglob('*')
                 if p.is_file() and (p.suffix == '.py' or (p.name.startswith('_C') and p.suffix == '.so'))}
        if not files or not any(k.endswith('.so') for k in files):
            raise RuntimeError('Private extension is absent')
        for name, info in expected.items():
            if sha(source/name) != info['sha256']:
                raise RuntimeError('Original source changed during build')
        record.update(status='completed', elapsed_seconds=time.monotonic()-started,
                      files=files, package_import_verified=False)
        save(args.target_dir/'dependency_manifest.json', record)
        save(args.out_dir/'build.json', record)
        print(json.dumps({'status': 'completed', 'elapsed_seconds': record['elapsed_seconds'],
                          'files': len(files), 'wheel_sha256': record['wheel_sha256'],
                          'dependency_manifest_sha256': sha(args.target_dir/'dependency_manifest.json')}), flush=True)
        return 0
    except Exception as error:
        record.update(status='failed', error=str(error), elapsed_seconds=time.monotonic()-started)
        save(args.out_dir/'build.json', record)
        print(json.dumps(record), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
