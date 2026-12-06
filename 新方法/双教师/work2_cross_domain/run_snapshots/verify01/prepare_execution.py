"""Create a local CPU preparation manifest; never grants permission or launches jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    spec = json.loads((root / 'execution_spec.json').read_text(encoding='utf-8'))
    protocol = json.loads((root / 'evidence/protocol_7plus18_candidate.json').read_text(encoding='utf-8'))
    source = json.loads((root / 'evidence/phase1_checkpoint_cpu_audit.json').read_text(encoding='utf-8'))
    registration = json.loads((root / 'evidence/target_k5_trial1_manifest.json').read_text(encoding='utf-8'))
    preflight_path = Path(args.preflight)
    preflight = json.loads(preflight_path.read_text(encoding='utf-8'))
    checks = {
        'gpu_still_disabled': spec['gpu_execution_allowed'] is False,
        'specified_protocol': spec['protocol_sha256'] == protocol['protocol_sha256'],
        'specified_source': spec['source_checkpoint_sha256'] == source['sha256'],
        'source_has_no_novel_head': source['has_novel_proto'] is False and source['has_classifier_n'] is False,
        'source_shape': source['head_shapes']['base_proto'] == [12, 256],
        'registered_protocol': registration['protocol_sha256'] == protocol['protocol_sha256'],
        'registration_budget': registration['entry_count'] == 90 and registration['shot'] == 5,
        'local_tests_pass': preflight['success'] and preflight['tests_run'] > 0,
        'tests_cover_same_spec': preflight['execution_spec_sha256'] == file_sha(root / 'execution_spec.json'),
        'preflight_cpu_only': preflight['environment']['cuda_visible_devices'] == '',
    }
    for name, digest in preflight['source_sha256'].items():
        checks['tested_source:' + name] = file_sha(root / name) == digest
    metadata_dir = root / 'evidence/remote_registration_20261106'
    checks['registration_txt_hash'] = file_sha(metadata_dir / 'scpp_regis_5_10.txt') == registration['registration_sha256']
    checks['train_txt_hash'] = file_sha(metadata_dir / 'nvs_sem_train.txt') == registration['train_split_sha256']
    checks['val_txt_hash'] = file_sha(metadata_dir / 'nvs_sem_val.txt') == registration['val_split_sha256']
    result = dict(created_unix=time.time(), scope='local preparation only',
        preparation_checks=checks, preparation_pass=all(checks.values()),
        gpu_ready=False, experiment_started=False, effective_gpu_permission=False,
        source_snapshot_sha256={p.name:file_sha(p) for p in (root / 'evidence/source_snapshot_20261106').glob('*.py')},
        evidence_sha256={p.name:file_sha(p) for p in (root / 'evidence').glob('*.json')},
        preflight_sha256=file_sha(preflight_path),
        remaining=['User permission to use GPU7 after existing task',
                   'Production checkpoint/Pointcept integration and live model equivalence',
                   'Real target official preprocessing equivalence',
                   'Real support extraction/training/evaluation and research gates'])
    output = Path(args.out)
    if output.exists():
        raise FileExistsError('Do not overwrite a preparation record')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('preparation_pass','gpu_ready','experiment_started','remaining')},
                     ensure_ascii=False, indent=2))
    if not result['preparation_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
