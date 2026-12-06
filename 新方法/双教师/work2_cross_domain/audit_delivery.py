"""Verify delivered cross-domain stage identities; no training or GT reads."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.root)
    evidence = root / 'evidence'
    paths = dict(live=evidence/'remote_live_verification04.json',
        cache=evidence/'remote_cache04_completed/cache_manifest.json',
        training=evidence/'remote_train01_completed/training_summary.json',
        prediction=evidence/'remote_predict01_completed/prediction_manifest.json',
        score=evidence/'remote_score01_completed/score01.json')
    live, cache, training, pred, score = [read(paths[k]) for k in ('live','cache','training','prediction','score')]
    protocol = read(root/'evidence/protocol_7plus18_candidate.json')
    spec = read(root/'execution_spec_gpu.json')
    checks = {
        'live_gate_pass': live['gate_pass'] and all(live['checks'].values()),
        'cache_complete_90': cache['status'] == 'complete' and len(cache['entries']) == 90,
        'training_complete_four': training['status'] == 'complete' and len(training['runs']) == 4,
        'training_pair_checks': len(training['paired_checks']) == 2 and all(
            all(v is True for k,v in row.items() if k != 'seed') for row in training['paired_checks']),
        'training_budget': all(r['steps'] == 900 and len(r['exposure']) == 90 and set(r['exposure'].values()) == {10}
                               and r['source_gradients'] is False and r['cache_unchanged'] is True for r in training['runs']),
        'cache_identity_bound': training['cache_identity_sha256'] == cache['cache_identity_sha256'] == digest(cache['identity']),
        'prediction_complete_50': pred['status'] == 'complete' and len(pred['scenes']) == 50
                                  and len({s['scene'] for s in pred['scenes']}) == 50,
        'prediction_complete_7arms': len(pred['identity']['arms']) == 7,
        'prediction_manifest_canonical_hash': pred['manifest_sha256'] == digest({k:v for k,v in pred.items() if k!='manifest_sha256'}),
        'prediction_gt_not_loaded': pred['query_gt_loaded'] is False,
        'prediction_source_frozen': pred['source_frozen_verified'] is True,
        'score_complete_350': score['status'] == 'complete' and score['predictions_prevalidated'] == 350
                                and score['completed_original_scenes'] == 50,
        'score_bound_to_prediction': score['prediction_manifest_sha256'] == sha(paths['prediction'])
                                    and score['run_identity_sha256'] == pred['run_identity_sha256'],
        'protocol_consistent': score['protocol_sha256'] == training['protocol_sha256'] == cache['identity']['protocol_sha256']
                                == pred['identity']['protocol_sha256'] == protocol['protocol_sha256'] == spec['protocol_sha256'],
        'download_score_json_matches_remote': sha(paths['score']) == 'e2a0dbc52d84821e0500a49c23b20c225e151a60e135791b923834378a1b6c1d',
        'download_score_md_matches_remote': sha(evidence/'remote_score01_completed/score01.md') == '81947414129f564dc764ad4bccb8a98545fab657839b6e9abf5c221497db1e9c',
    }
    for name, folder in [('cache','remote_cache04_completed'), ('train','remote_train01_completed'),
                         ('predict','remote_predict01_completed'),('score','remote_score01_completed')]:
        state=read(evidence/folder/'stage_status.json')
        checks[name+'_stage_completed'] = state['status']=='completed' and state['returncode']==0
    for record in training['initializations'] + training['runs']:
        path = evidence/'remote_train01_checkpoints'/record['checkpoint']
        checks['checkpoint:' + record['checkpoint']] = path.is_file() and sha(path) == record['checkpoint_sha256']
    output = dict(schema='cross_domain_first_round_delivery_audit_v1', complete=all(checks.values()),checks=checks,
                  evidence_file_sha256={k:sha(v) for k,v in paths.items()},
                  scope='5shot trial1 two initialization seeds; fixed common feature seed; no expanded trials or 1shot results',
                  early_continuation_passed=score['continuation']['passed'],
                  not_claimed=['strong-baseline superiority','publication novelty','five-trial stability','1shot validation'])
    with Path(args.out).open('x',encoding='utf-8') as handle:
        json.dump(output,handle,ensure_ascii=False,indent=2)
    print(json.dumps(output,ensure_ascii=False,indent=2))
    return 0 if output['complete'] else 1


if __name__=='__main__':
    raise SystemExit(main())
