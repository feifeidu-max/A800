"""Explicit recovery execution adapter; the sealed runner and inputs are unchanged."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ORIGINAL = ROOT / 'repo/dual_teacher_v4/work2_raw_four_settings_20261109'
EXECUTION = ROOT / 'execution_v1'
BUNDLE = ORIGINAL / 'bundle_v1'
ORIGINAL_MANIFEST_SHA = 'c335bf8b8dec8e12a13c5d556add7758ef39b510a7251e5e94bb70776a95ec14'
ORIGINAL_LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
RECOVERY_LEDGER_SHA = 'a064edc46a0795c80afd76b3a9e1c06fc09983e2a9ae046a86d8f593d3d6cbd1'
PATHS = {'/datasets/public/ScanNet200': '/chencen005/server_management/datasets/public/ScanNet200',
         '/datasets/public/ScanNetpp': '/chencen005/server_management/datasets/public/ScanNetpp'}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecoveryCommon:
    def __init__(self, original, script_digest):
        self.original = original
        self.script_digest = script_digest

    def __getattr__(self, name):
        return getattr(self.original, name)

    def load_context(self, args):
        c = self.original
        c.bind(ORIGINAL/'plans_v1/manifest.json', ORIGINAL_MANIFEST_SHA)
        manifest = c.read_json(ORIGINAL/'plans_v1/manifest.json')
        c.need(manifest['root'] == str(c.ROOT), 'sealed original root changed')
        c.bind(ORIGINAL/'plans_v1/source_ledger.json', ORIGINAL_LEDGER_SHA)
        c.bind(ORIGINAL/'protocol_v1.md', manifest['protocol_sha256'])
        for relative, digest in manifest['code'].items():
            c.bind(BUNDLE/relative, digest)
        mapped_path = EXECUTION/'plans_v1/source_ledger.json'
        c.bind(mapped_path, RECOVERY_LEDGER_SHA)
        original = c.read_json(ORIGINAL/'plans_v1/source_ledger.json')
        mapped = c.read_json(mapped_path)
        c.need(re.fullmatch(r'(sc200|scpp)_k[15]_r[1-5]', args.key) is not None,
               'invalid source key')
        entry, source = mapped['entries'][args.key], original['entries'][args.key]
        expected = dict(source)
        expected['data_root'] = PATHS[source['data_root']]
        expected['support_path'] = str(Path(expected['data_root'])/Path(source['support_path']).name)
        c.need(entry == expected, 'recovery entry changed more than declared path mapping')
        c.need(Path(entry['data_root']).resolve() == Path(PATHS[source['data_root']]).resolve(),
               'unexpected canonical data location')
        for name in ('config', 'checkpoint', 'support'):
            c.bind(Path(entry[name+'_path']), entry[name+'_sha256'])
        c.bind(Path(entry['original_config_path']), entry['config_sha256'])
        for relative, digest in entry['source_sha256'].items():
            c.bind(ROOT/'repo'/relative, digest)
        c.need(set(entry['query_geometry']) == set(entry['query_scenes']), 'query inventory mismatch')
        for scene in entry['query_scenes']:
            c.verify_geometry(entry, scene)
        c.need(args.seed in (20261106,20261107), 'unregistered RNG')
        c.need(args.stage == 'query' or args.seed == 20261106, 'stage RNG mismatch')
        c.need((args.gpu == 7 and args.stage in ('smoke','support','query'))
               or (args.gpu is None and args.stage == 'select'), 'recovery GPU/stage mismatch')
        out = Path(args.out_dir)
        run_root = EXECUTION/'runs'
        run_root.mkdir(exist_ok=True)
        c.need(out.is_absolute() and out.parent == run_root
               and out.name.startswith(args.key+'_') and not out.exists() and not out.is_symlink(),
               'fresh recovery output required')
        out.mkdir(parents=True, exist_ok=False)
        recovery_manifest = {'schema_version': 1, 'root':str(EXECUTION), 'code':manifest['code'],
            'ledger_sha256':RECOVERY_LEDGER_SHA, 'protocol_sha256':manifest['protocol_sha256'],
            'recovery_adapter_sha256':self.script_digest, 'original_manifest_sha256':ORIGINAL_MANIFEST_SHA,
            'original_ledger_sha256':ORIGINAL_LEDGER_SHA, 'path_mappings':PATHS}
        manifest_digest = hashlib.sha256(json.dumps(recovery_manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        ctx = dict(entry=entry,key=args.key,root=EXECUTION,out=out,stage=args.stage,physical_gpu=args.gpu,
                   seed=args.seed,manifest=recovery_manifest,manifest_sha256=manifest_digest,
                   ledger_sha256=RECOVERY_LEDGER_SHA)
        c.write_json(out/'recovery_provenance.json', dict(
            original_manifest_sha256=ORIGINAL_MANIFEST_SHA, original_ledger_sha256=ORIGINAL_LEDGER_SHA,
            recovery_ledger_sha256=RECOVERY_LEDGER_SHA,recovery_adapter_sha256=self.script_digest,
            path_mappings=PATHS,original_artifact_identity_claimed=False,
            note='Same checkpoint/config/support bytes and query geometry; new environment and explicit path mapping.'))
        return ctx

    def seal_result(self, ctx, files, extra):
        if isinstance(files, dict):
            files = dict(files)
            files['recovery_provenance.json'] = self.original.sha(ctx['out']/'recovery_provenance.json')
        else:
            files = list(files)+['recovery_provenance.json']
        return self.original.seal_result(ctx,files,extra)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key',required=True)
    p.add_argument('--stage',required=True,choices=('smoke','support','select','query'))
    p.add_argument('--seed',type=int,default=20261106)
    p.add_argument('--gpu',type=int,default=None)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--input-dir')
    p.add_argument('--input-seal-sha256')
    args=p.parse_args()
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']='7' if args.gpu==7 else ''
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='4'
    sys.dont_write_bytecode=True
    common=load_module('_recovery_original_common',BUNDLE/'scannetpp_raw/common.py')
    runner=load_module('_recovery_original_runner',BUNDLE/'scannetpp_raw/run.py')
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    common_adapter=RecoveryCommon(common,digest)
    runner.execute(args,common_adapter)
    print(json.dumps({'status':'complete','output':args.out_dir,'seal_sha256':common.sha(Path(args.out_dir)/'seal.json')}),flush=True)


if __name__=='__main__':
    main()
