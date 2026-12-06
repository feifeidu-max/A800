"""Build experiment-source inputs from verified identities without executing configs."""
import ast
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
source = BASE / '20261123_hop3d_source_inventory_a1/stdout.txt'
raw = json.loads(source.read_text(encoding='utf-8'))
configs = BASE / '20261123_hop3d_source_configs_v1'
result = {'schema_version': 1, 'source': 'HOP3D_same_protocol_reproduction',
          'source_identity_evidence_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
          'source_root': raw['source_root'], 'entries': {}}
for key, entry in raw['entries'].items():
    cfg = configs / (key + '.py')
    tree = ast.parse(cfg.read_text(encoding='utf-8'))
    train_type = None
    forbidden = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [v.id for v in node.targets if isinstance(v, ast.Name)]
        if 'train' in names:
            if not isinstance(node.value, ast.Call):
                raise ValueError('unexpected train configuration')
            train_type = next(ast.literal_eval(k.value) for k in node.value.keywords if k.arg == 'type')
        for name in names:
            if name.startswith(('dual_teacher_target', 'dual_teacher_manifest', 'anchor_')):
                forbidden.append(name)
    if forbidden or train_type not in ('GFS_VL_Trainer', 'GFS_VL_DualTeacherAccum_Trainer'):
        raise ValueError('baseline control identity failed: ' + key)
    row = dict(entry)
    row['local_config_path'] = str(cfg)
    row['training_type'] = train_type
    row['dual_teacher_strict'] = False
    row['anchor_path'] = None
    row['already_completed'] = False
    row['source_training_identity'] = 'HOP3D_REGISTrain_without_additional_dualteacher_anchor_dataset'
    row['historical_metric_identity_pass'] = any(
        log['path'].endswith('/train.log') and log.get('derived_final')
        and log['derived_final']['hm_abs_diff'] <= 0.006 for log in row['logs'])
    if not row['historical_metric_identity_pass']:
        raise ValueError('historical metric check failed: ' + key)
    result['entries'][key] = row
out = BASE / '20261123_hop3d_baseline_sources_v1.json'
with out.open('x', encoding='utf-8') as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2)
inv = {'schema_version': 1, 'root': raw['source_root'], 'files': raw['source_inventory']}
with (BASE / '20261123_hop3d_eval_source_inventory_v1.json').open('x', encoding='utf-8') as stream:
    json.dump(inv, stream, ensure_ascii=False, indent=2)
print('verified sources:', len(result['entries']), 'source files:', len(inv['files']))
print(str(out))
