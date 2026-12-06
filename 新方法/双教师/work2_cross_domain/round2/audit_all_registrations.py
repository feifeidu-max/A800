"""Audit all fixed official registrations; only metadata, never annotation arrays."""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--registrations', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    spec = importlib.util.spec_from_file_location('authored_registration', root/'audit_registration.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol = json.loads((root/'evidence/protocol_7plus18_candidate.json').read_text(encoding='utf-8'))
    train = root/'evidence/remote_registration_20261106/nvs_sem_train.txt'
    val = root/'evidence/remote_registration_20261106/nvs_sem_val.txt'
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    counts = Counter()
    manifests = []
    original = set()
    for shot in (1,5):
        for trial in range(1,6):
            path = Path(args.registrations)/('scpp_regis_%d_%d.txt'%(shot,trial*10))
            result = module.parse_registration(path,train,val,protocol)
            name = 'k%d_trial%d.json'%(shot,trial)
            (out/name).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            pairs = {(e['relative_path'],e['raw_class_id']) for e in result['entries']}
            counts.update(pairs)
            if shot==5 and trial==1:
                original=pairs
            manifests.append(dict(shot=shot,trial=trial,file=name,entries=result['entry_count'],
                parents=result['parent_scene_count'],manifest_sha256=result['manifest_sha256']))
    summary=dict(protocol_sha256=protocol['protocol_sha256'],registrations=manifests,
        registered_entries_across_experiments=sum(counts.values()),unique_chunk_class_pairs=len(counts),
        already_extracted_k5_trial1=len(original),remaining_unique_pairs=len(set(counts)-original),
        pair_reuse_counts=[dict(relative_path=p[0],raw_class_id=p[1],appearances=n) for p,n in sorted(counts.items())],
        boundary='Geometry may be reused, but each experiment may supervise only its own registered chunk/class tuples; do not combine label budgets.',
        labels_opened=False)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='pair_reuse_counts'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
