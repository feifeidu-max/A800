"""Read-only inventory of HCIS FedFold result seals and evaluations (Python 3.8 safe)."""
import hashlib
import json
import os
import sys

ROOTS = [
    '/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP',
    '/chencen005/users/duqifei/hcis_phase1_scpp_sealed_cpu_20261201.jX11T8Tf',
    '/chencen005/users/duqifei/hcis_fedfold_full_e6_sc200_gemini.t5pNi17o',
    '/chencen005/users/duqifei/hcis_e6_scpp_20261130_gemini.ghLZz2Fh',
    '/chencen005/users/duqifei/hcis_e6_scpp_phase1_20261201_run01',
    '/chencen005/users/duqifei/hcis_e6_20261130_phase1.AjtICu',
    '/chencen005/users/duqifei/hcis_fedfold_e4_batch_20261130.XVgVOq',
    '/chencen005/users/duqifei/hcis_fedfold_full_elastic_readouts_20261130_KPjcaYYg',
    '/chencen005/users/duqifei/hcis_fedfold_full_site_e5_readouts_20261130_xp3yrgIS',
    '/chencen005/users/duqifei/hcis_fedfold_gpu_20261130_run01.zllYFa',
]
TARGETS = ('prediction_seal.json', 'evaluation_seal.json', 'eval.json', 'completed.json')
MAX_DEPTH = 6


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_seal(doc):
    out = {}
    for key in ('schema', 'status', 'scope', 'dataset', 'model_family', 'registration',
                'checkpoint_sha256', 'model_state_sha256', 'axes_sha256', 'matrix_profile_sha256',
                'query_labels_read', 'gt_files_opened', 'scenes', 'support_scenes',
                'all_predictions_verified_before_first_gt_read'):
        if key in doc:
            out[key] = doc[key]
    if isinstance(doc.get('branches'), list):
        out['branch_count'] = len(doc['branches'])
        out['first_branch'] = doc['branches'][0] if doc['branches'] else None
    for key in ('paired_key_sha256', 'label_boundary', 'label_arm'):
        if key in doc:
            out[key] = bool(doc[key]) if not isinstance(doc[key], dict) else list(doc[key])[:6]
    return out


def summarize_eval(doc):
    out = {'schema': doc.get('schema'), 'status': doc.get('status'),
           'gt_files_opened': doc.get('gt_files_opened'),
           'query_labels_read': doc.get('query_labels_read'),
           'matrix_profile_sha256': doc.get('matrix_profile_sha256'),
           'datasets': list(doc.get('datasets') or []), 'runs': []}
    for run in doc.get('runs') or []:
        scores = run.get('scores') or {}
        compact = {}
        for branch, value in scores.items():
            if isinstance(value, dict) and 'hm' in value:
                compact[branch] = {k: round(float(value[k]), 6) for k in ('hm', 'base_iou', 'novel_iou') if k in value}
        out['runs'].append({'id': run.get('id'), 'dataset': run.get('dataset'), 'scope': run.get('scope'),
                            'model_family': run.get('model_family'), 'registration': run.get('registration'),
                            'prediction_seal_sha256': run.get('prediction_seal_sha256'),
                            'checkpoint_sha256': run.get('checkpoint_sha256'),
                            'branch_count': len(run.get('branches') or []), 'scores': compact})
    return out


def main():
    inventory = []
    errors = []
    for root in ROOTS:
        if not os.path.isdir(root):
            errors.append({'root': root, 'error': 'missing'})
            continue
        base_depth = root.rstrip('/').count('/')
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath.rstrip('/').count('/') - base_depth
            if depth >= MAX_DEPTH:
                dirnames[:] = []
            dirnames.sort()
            hits = [name for name in TARGETS if name in filenames]
            if not hits:
                continue
            for name in hits:
                path = os.path.join(dirpath, name)
                item = {'root': root, 'rel_dir': os.path.relpath(dirpath, root), 'name': name,
                        'bytes': os.path.getsize(path)}
                try:
                    item['sha256'] = sha256(path)
                    doc = json.load(open(path))
                    if name == 'prediction_seal.json':
                        item['seal'] = summarize_seal(doc)
                    elif name == 'eval.json':
                        item['eval'] = summarize_eval(doc)
                    elif name == 'completed.json':
                        item['completed'] = doc
                    else:
                        item['seal'] = summarize_seal(doc)
                except Exception as exc:  # noqa: BLE001
                    item['error'] = '%s: %s' % (type(exc).__name__, exc)
                inventory.append(item)
    json.dump({'generated_at': None, 'roots': ROOTS, 'items': inventory, 'errors': errors},
              sys.stdout, ensure_ascii=True, allow_nan=False, indent=1, sort_keys=True)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
