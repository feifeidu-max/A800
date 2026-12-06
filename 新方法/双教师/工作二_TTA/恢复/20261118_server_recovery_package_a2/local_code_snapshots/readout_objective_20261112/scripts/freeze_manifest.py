"""Freeze code, protocol, assets and old inference dependencies before real fitting."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UP = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109')
OLD = Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    target = ROOT / 'plans_v1/manifest.json'
    if target.exists():
        raise RuntimeError('refuse existing manifest')
    inventory_path = ROOT / 'preflight/asset_inventory.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    check = ROOT / 'preflight/numerical_preflight.json'
    if not json.loads(check.read_text())['passed']:
        raise RuntimeError('preflight not passed')
    value = {'schema_version': 1, 'root': str(ROOT),
             'ledger': {'path': str(UP / 'plans_v1/source_ledger.json'),
                        'sha256': sha(UP / 'plans_v1/source_ledger.json')},
             'inventory_sha256': sha(inventory_path), 'preflight_sha256': sha(check),
             'code': {'code_v1/' + p.name: sha(p) for p in sorted((ROOT / 'code_v1').glob('*.py'))},
             'documents': [{'path': 'plans_v1/' + p.name, 'sha256': sha(p)}
                           for p in sorted((ROOT / 'plans_v1').iterdir()) if p.name != 'manifest.json'],
             'assets': inventory['assets'], 'upstream_inference_dependencies': {}}
    legacy_core = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/code_v2/branches2.py')
    value['upstream_inference_dependencies'][str(legacy_core)] = sha(legacy_core)
    value['legacy_core'] = str(legacy_core)
    for base in (UP / 'bundle_v1/joint_inference', UP / 'bundle_v1/scannetpp_raw'):
        for path in sorted(base.glob('*.py')):
            value['upstream_inference_dependencies'][str(path)] = sha(path)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(sha(target))


if __name__ == '__main__':
    main()
