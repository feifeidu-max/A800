"""Deploy a fresh immutable code/data bundle by exact byte payload, then bind it."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

WORK = Path(__file__).resolve().parent.parent
ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109'
EVIDENCE = WORK / '实验记录/20261109_raw_four_settings/deploy_attempt1'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    paths = {}
    names = ('feature_io', 'source_io', 'operators', 'support', 'common', 'run', 'evaluate',
             'dispatch', 'supervise', 'preflight_original', 'test_operators', 'test_feature_io',
             'test_support', 'test_source_io', 'test_run', 'test_evaluate')
    for name in names:
        paths['scannetpp_raw/' + name + '.py'] = WORK / 'scannetpp_raw' / (name + '.py')
    paths['scannetpp_raw/runtime.py'] = WORK / 'feature_preprocess_registered/runtime.py'
    for relative in ('joint_inference/feature_io.py', 'joint_inference/build_memory.py',
                     'random_discriminant/operators.py', 'score_calibration/operators.py'):
        paths[relative] = WORK / relative
    for directory in ('source_readonly_attempt1', 'source_inverse_readonly_attempt1'):
        folder = WORK / '实验记录/20261109_scannetpp_raw' / directory
        for source in folder.iterdir():
            if source.is_file():
                paths['实验记录/20261109_scannetpp_raw/' + directory + '/' + source.name] = source
    payload = {}
    for relative, path in paths.items():
        raw = path.read_bytes()
        if relative == 'scannetpp_raw/runtime.py':
            assert sha(raw) == '531356eb1cf66afd16a1c43bda8dec3e86381820e9ffbfba1e60341e61f12c8e'
        payload[relative] = dict(sha256=sha(raw), data=base64.b64encode(raw).decode('ascii'))
    protocol = (WORK / '双数据集一五样本raw验证_固定协议_20261109.md').read_bytes()
    code = '''import base64,hashlib,json
from pathlib import Path
root=Path(ROOT_VALUE)
bundle=root/'bundle_v1'
bundle.mkdir(exist_ok=False)
files=PAYLOAD_VALUE
for relative,value in files.items():
    raw=base64.b64decode(value['data'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==value['sha256']
    path=bundle/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==value['sha256']
protocol=base64.b64decode(PROTOCOL_VALUE,validate=True)
with (root/'protocol_v1.md').open('xb') as stream:stream.write(protocol)
ledger=root/'plans_v1/source_ledger.json'
assert hashlib.sha256(ledger.read_bytes()).hexdigest()=='bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
manifest=dict(schema_version=1,root=str(root),code={k:v['sha256'] for k,v in files.items()},
    ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256(protocol).hexdigest())
raw=(json.dumps(manifest,sort_keys=True,indent=2)+'\\n').encode()
with (root/'plans_v1/manifest.json').open('xb') as stream:stream.write(raw)
print(json.dumps(dict(manifest=manifest,manifest_sha256=hashlib.sha256(raw).hexdigest(),file_count=len(files))))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('PAYLOAD_VALUE', repr(payload)).replace('PROTOCOL_VALUE', repr(base64.b64encode(protocol).decode('ascii')))
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
        input=code, text=True, encoding='utf-8', capture_output=True, timeout=60)
    (EVIDENCE/'stdout.txt').write_text(result.stdout,encoding='utf-8')
    (EVIDENCE/'stderr.txt').write_text(result.stderr,encoding='utf-8')
    if result.returncode:
        raise SystemExit(result.returncode)
    value = json.loads(result.stdout)
    (EVIDENCE/'inventory.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(dict(manifest_sha256=value['manifest_sha256'],file_count=value['file_count'],protocol_sha256=value['manifest']['protocol_sha256'])))


if __name__ == '__main__':
    main()
