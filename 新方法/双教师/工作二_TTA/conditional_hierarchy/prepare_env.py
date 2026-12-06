#!/usr/bin/env python3
"""Prepare one isolated public-model runtime; never run model inference."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditional_hierarchy_20261107')
BASE_PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
SYSTEM_PYTHON = '/usr/bin/python3.10'
HELPER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py')
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
WHEEL_SHA = 'b7cf7c504d94bd6e4099ecd22ff7b20b1e6ea580f6e0761f3c1bd0b705b3a797'
MODEL_SHA = 'f5bae1d31181a1bb4ab8e97d2a5e62a504e856f23b4ea62c7fcc2f8eec4995b6'
NAME, BUDGET = 'prepare_attempt1', 1200


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1048576), b''): h.update(part)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA: raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n12_prepare_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def read(path):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return {}


def worker():
    helper = common(); started = time.monotonic(); state = ROOT/'jobs'/(NAME+'.json')
    result = dict(status='running', pid=os.getpid(), started_unix=time.time(), phase='核对固定公开资产')
    helper.save(state, result)
    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    try:
        artifacts = ROOT/'artifacts_v1'; wheel = artifacts/'tabicl-0.1.3-py3-none-any.whl'
        if sha(wheel) != WHEEL_SHA or sha(artifacts/'tabicl-classifier-v1-0208.ckpt') != MODEL_SHA:
            raise ValueError('Public artifact SHA mismatch')
        target = ROOT/'env_v1'; reports = ROOT/'prepare_v1'
        if target.exists(): raise ValueError('Existing isolated environment retained')
        def run(argv, phase):
            result['phase'] = phase; result['elapsed_seconds'] = time.monotonic()-started; helper.save(state, result)
            child = None
            try:
                child = subprocess.Popen(argv, cwd=str(reports), env=env, start_new_session=True)
                remaining = BUDGET-(time.monotonic()-started)
                if remaining <= 0: raise TimeoutError('Fixed setup budget exhausted')
                code = child.wait(timeout=remaining)
                if code: raise RuntimeError('Preparation step failed: '+phase+' rc='+str(code))
            finally:
                if child is not None: helper.stop_owned_child(child)
        run([SYSTEM_PYTHON, '-I', '-m', 'venv', '--without-pip', str(target)], '创建独立Python环境')
        pip = [BASE_PYTHON, '-I', '-m', 'pip', '--python', str(target/'bin/python'), 'install', '--no-input', '--only-binary=:all:']
        run(pip+['--report', str(reports/'torch_install_report.json'), '--index-url', 'https://download.pytorch.org/whl/cu118',
                 'torch==2.2.2'], '安装固定Torch运行时')
        runtime = ['numpy==1.26.4', 'scipy==1.13.1', 'scikit-learn==1.5.2', 'einops==0.8.1',
            'huggingface-hub==0.36.2', 'packaging==24.2', 'psutil==6.1.1', 'tqdm==4.67.1',
            'joblib==1.4.2', 'threadpoolctl==3.5.0']
        run(pip+['--report', str(reports/'runtime_install_report.json'), '--index-url', 'https://pypi.org/simple']+runtime,
            '安装固定推理依赖')
        run(pip+['--no-deps', '--report', str(reports/'tabicl_install_report.json'), str(wheel)], '安装已核验原版包')
        # Metadata only: this does not import TabICL, Torch or load a model.
        code = ('import importlib.metadata as m,json,sys; p=["torch","numpy","scipy","scikit-learn",'
            '"einops","huggingface-hub","packaging","psutil","tqdm","tabicl"]; '
            'print(json.dumps({"python":sys.version,"packages":{n:m.version(n) for n in p}},indent=2))')
        run([str(target/'bin/python'), '-I', '-c', code], '核对独立环境元数据')
        result.update(status='completed', completed=True, returncode=0, phase='环境准备完成',
            elapsed_seconds=time.monotonic()-started, model_loaded=False, model_inference=False,
            source_environment_modified=False, optional_training_dependencies_installed=False,
            artifact_sha256=dict(wheel=WHEEL_SHA, checkpoint=MODEL_SHA))
        helper.save(reports/'environment_receipt.json', result)
    except Exception as error:
        result.update(status='failed', completed=False, returncode=1, error=str(error), elapsed_seconds=time.monotonic()-started)
    result['finished_unix'] = time.time(); helper.save(state, result); print(json.dumps(result), flush=True)
    return result['returncode']


def launch():
    helper = common(); jobs = ROOT/'jobs'; state = jobs/(NAME+'.json'); submitted = jobs/(NAME+'.submitted.json'); log = jobs/(NAME+'.log')
    if any(p.exists() for p in (state, submitted, log, ROOT/'env_v1')): raise ValueError('Existing preparation attempt retained')
    with log.open('xb') as stream:
        child = subprocess.Popen([SYSTEM_PYTHON, '-I', '-B', str(ROOT/'prepare_v1/prepare_env.py'), 'worker'],
            cwd=str(ROOT/'prepare_v1'), stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log)); helper.save(submitted, result); print(json.dumps(result))
    return 0


def fetch():
    command = SYSTEM_PYTHON+' -I -B '+(ROOT/'prepare_v1/prepare_env.py').as_posix()+' probe'
    try:
        value = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
            capture_output=True, text=True, encoding='utf-8', timeout=40)
        return json.loads(value.stdout) if value.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError): return None


def watch():
    while True:
        result = fetch()
        if not result: print('[监督] SSH暂不可用，稍后重试', flush=True); time.sleep(10); continue
        done = result.get('status') == 'completed'; failed = result.get('status') == 'failed'
        elapsed = result.get('elapsed_seconds', 0) if done or failed else max(0, time.time()-result.get('started_unix', time.time()))
        label = '完成' if done else ('异常：'+result.get('error', '未知')[:140] if failed else '运行中')
        print('[{}] N12 {} {}/1 | 已用{:.0f}秒 | 当前阶段剩余估算中 | CPU4线程上限 | GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), result.get('phase', '初始化'), int(done), elapsed, label), flush=True)
        if done or failed:
            rc = 0 if done else 1; print('[SUPV] FINAL rc='+str(rc), flush=True); return rc
        time.sleep(60)


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=('launch', 'worker', 'probe', 'watch')); args = p.parse_args()
    if args.mode == 'launch': return launch()
    if args.mode == 'worker': return worker()
    if args.mode == 'probe': print(json.dumps(read(ROOT/'jobs'/(NAME+'.json')))); return 0
    return watch()


if __name__ == '__main__': raise SystemExit(main())
