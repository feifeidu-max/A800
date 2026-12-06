"""Read-only validation of the actual fixed confirmation configuration files."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    for name in ('code-root','development-code-root','linear-code-root','training-code-root','spec-dir','registrations-dir'):
        ap.add_argument('--'+name,required=True)
    args=ap.parse_args()
    path=Path(args.training_code_root)/'train_registered_trials.py'
    loader=importlib.util.spec_from_file_location('authored_confirmation',path)
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
    dev,old=module.load_modules(args.code_root,args.development_code_root)
    linear=module.load_linear_module(args.linear_code_root)
    protocol=old.cache.read_json(old.root/'evidence/protocol_7plus18_candidate.json')
    split={}
    for name in ('train','val'):
        p=old.root/('evidence/remote_registration_20261106/nvs_sem_'+name+'.txt')
        split[name]=p.read_text().splitlines();split[name+'_sha256']=old.cache.sha256_file(p)
    summaries=[]
    for name in ('main_ten_trials.json','ablation_k5_trial1.json'):
        spec=old.cache.read_json(Path(args.spec_dir)/name)
        baseline=module.validate_spec(spec,old.cache.SOURCE_SHA256)
        for e in spec['experiments']:
            reg=old.cache.read_json(Path(args.registrations_dir)/('k%d_trial%d.json'%(e['shot'],e['trial'])))
            module.validate_registration(old,reg,protocol,split,e)
        summaries.append(dict(spec=name,baseline=baseline,experiments=len(spec['experiments']),
            models=len(spec['experiments'])*len(spec['candidates'])*len(spec['seeds']),spec_canonical_sha256=module.digest(spec)))
    print(json.dumps(dict(passed=True,specs=summaries,linear_code_sha256=old.cache.sha256_file(linear.__file__)),indent=2))


if __name__=='__main__':
    main()
