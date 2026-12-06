"""Collect verified delivery diagnostics as data, never as benchmark scores."""

import argparse
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

BASE = Path('/chencen005/users/duqifei/pdcat_ext_train_v1/supplement_v60/runs')


def collect_remote(names):
    result = {}
    for name in names:
        root = BASE / name
        state = json.loads((root / 'state.json').read_bytes())
        verification = json.loads((root / 'verification.json').read_bytes())
        if (state['status'] != 'completed' or verification['optimizer_updates'] != 0
                or not all(verification['checks'].values())):
            raise ValueError('unverified run: ' + name)
        files = ['state.json', 'metadata.json', 'verification.json']
        for i in range(state['batches_total']):
            filename = 'batch_%02d.json' % (i + 1)
            data = json.loads((root / filename).read_bytes())
            if not (data['loss_agrees'] and data['target_replay_equal'] and data['pseudo_mask_replay_equal']
                    and all(data['zero_update_checks'].values())):
                raise ValueError('failed batch replay: ' + name + '/' + filename)
            files.append(filename)
        result[name] = {}
        for filename in files:
            raw = (root / filename).read_bytes()
            result[name][filename] = {'content': base64.b64encode(raw).decode('ascii'),
                                      'sha256': hashlib.sha256(raw).hexdigest()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--remote', action='store_true')
    args = parser.parse_args()
    if any(re.fullmatch(r'delivery_(?:sc200|scpp)_k[15]_r2_[A-Za-z0-9_-]+', n) is None for n in args.run):
        parser.error('invalid diagnostic identifier')
    if args.remote:
        print(json.dumps(collect_remote(args.run)))
        return
    if args.output is None or args.output.exists():
        parser.error('an unused output directory is required')
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'a800',
               'python3 -I -B - --remote' + ''.join(' --run ' + name for name in args.run)]
    response = subprocess.run(command, input=Path(__file__).read_bytes(), capture_output=True, timeout=30)
    if response.returncode:
        raise RuntimeError(response.stderr.decode('utf-8', errors='replace'))
    payload = json.loads(response.stdout)
    if set(payload) != set(args.run):
        raise ValueError('unexpected run inventory')
    rows = []
    decoded = {}
    for name, files in payload.items():
        decoded[name] = {}
        for filename, packet in files.items():
            if re.fullmatch(r'(?:state|metadata|verification|batch_[0-9]{2})[.]json', filename) is None:
                raise ValueError('unexpected evidence filename')
            raw = base64.b64decode(packet['content'])
            if hashlib.sha256(raw).hexdigest() != packet['sha256']:
                raise ValueError('corrupt evidence transfer')
            decoded[name][filename] = raw
        state = json.loads(decoded[name]['state.json'])
        for i in range(state['batches_total']):
            batch = json.loads(decoded[name]['batch_%02d.json' % (i + 1)])
            body = batch['delivery']
            total = batch['original_seg_loss']
            contributions = [x['weighted_CE_contribution'] for x in body['sources'].values() if x['available']]
            if not math.isclose(sum(contributions), total, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError('source CE contributions do not reconcile: ' + name)
            for source, values in body['sources'].items():
                count = values['count']
                rows.append({'run': name, 'dataset': state.get('dataset', 'sc200'), 'shot': state['shot'],
                    'batch': i + 1, 'source': source, 'available': values['available'],
                    'source_points': count, 'valid_points': body['counts']['valid_points'],
                    'point_share_pct': 100*count/body['counts']['valid_points'] if count is not None else None,
                    'weight_sum': values['weight_sum'], 'unweighted_CE_contribution': values['unweighted_CE_contribution'],
                    'weighted_CE_contribution': values['weighted_CE_contribution'],
                    'source_CE_share_pct': 100*values['weighted_CE_contribution']/total if values['available'] and total else None,
                    'original_seg_loss': total, 'replay_loss_abs_difference': batch['max_loss_difference'],
                    'confidence_status': body['weight_flags']['anchor_weight_status'],
                    'scope': 'initial_model_real_batch_zero_update_not_final_training_gradient_or_HM'})
    args.output.mkdir(parents=True)
    receipt = {}
    for name, files in decoded.items():
        root = args.output / name
        root.mkdir()
        receipt[name] = {}
        for filename, raw in files.items():
            with (root / filename).open('xb') as stream:
                stream.write(raw)
            receipt[name][filename] = hashlib.sha256(raw).hexdigest()
    with (args.output / 'sources.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / 'receipt.json').open('x') as stream:
        json.dump({'schema': 'pdcat_delivery_diagnostic_evidence_v1', 'benchmark_score_eligible': False,
                   'files': receipt}, stream, indent=2)
    print('Collected %d verified runs and %d source rows; zero-update evidence only.' % (len(decoded), len(rows)))


if __name__ == '__main__':
    main()
