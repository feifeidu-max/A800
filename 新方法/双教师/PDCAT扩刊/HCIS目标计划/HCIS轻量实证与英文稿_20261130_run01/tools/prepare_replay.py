import argparse
import ast
import hashlib
import json
from pathlib import Path
import pprint

import numpy as np

CFG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
W_SHA = '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077'
SELECT_SHA = 'fc86004d6b557b9e99a5af9cd3312480396bdd70b8c4425a6a169fdd9ad41b7b'
CKPT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
IO_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def bound(path, expected):
    blob = path.read_bytes()
    if digest(blob) != expected:
        raise ValueError(f'Unexpected file identity: {path.name}')
    return blob


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict' and not node.args:
        if any(k.arg is None for k in node.keywords):
            raise ValueError('Unpacking not allowed in config data')
        return {k.arg: literal(k.value) for k in node.keywords}
    if isinstance(node, (ast.Tuple, ast.List)):
        return (tuple if isinstance(node, ast.Tuple) else list)(map(literal, node.elts))
    return ast.literal_eval(node)


def assignment(blob, name):
    tree = ast.parse(blob)
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == name:
            return statement.value
    raise ValueError(f'Missing assigned literal: {name}')


def put(path, data):
    with path.open('xb') as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('work2', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    root = a.work2
    log = root / '实验记录'
    cfg_src = log / '20261106_joint_p2/formal_snapshot/cfg_regis1.py'
    blob = bound(cfg_src, CFG_SHA)
    test_data = assignment(blob, 'data')
    data = {k.arg: literal(k.value) for k in test_data.keywords if k.arg in {'test', 'regis1'}}
    cfg = {k: literal(assignment(blob, k)) for k in ('model', 'k_shot', 'regis_train_list', 'empty_cache')}
    cfg['data'] = {'test': data['test'], 'regis1': {k: data['regis1'][k] for k in ('seed', 'k_shot')}}
    cfg['data']['test']['data_root'] = '/chencen005/server_management/datasets/public/ScanNet200'
    cfg_payload = '\n'.join(k + ' = ' + pprint.pformat(v, width=112) for k, v in cfg.items()).encode('ascii') + b'\n'
    io_blob = bound(root / 'joint_inference/feature_io.py', IO_SHA)
    names = tuple(literal(assignment(io_blob, 'BASE_NAMES'))) + tuple(literal(assignment(io_blob, 'NOVEL_NAMES')))
    assert len(names) == 57
    a.output.mkdir()
    a.output.joinpath('refs').mkdir()
    put(a.output / 'config_inference.py', cfg_payload)
    sel_dir = log / '20261108_score_calibration/select_attempt1'
    sel = json.loads(bound(sel_dir / 'selection.json', SELECT_SHA))['variants']['linear']
    model_file = sel_dir / 'models.npz'
    bound(model_file, W_SHA)
    with np.load(model_file, allow_pickle=False) as z:
        weights = z['linear_B'].copy(order='F')
    assert weights.shape == (256, 57) and weights.dtype == np.float64 and np.isfinite(weights).all()
    assert sel['temperature'] == 0.06221638386260307 and sel['alpha'] == 0.4
    with a.output.joinpath('readout.npz').open('xb') as f:
        np.savez(f, weight=weights, temperature=np.float64(sel['temperature']), alpha=np.float64(sel['alpha']),
                 vocabulary=np.array(names), checkpoint_sha256=np.array(CKPT_SHA))
    plan = json.loads(bound(log / '20261108_score_full/scene_plan.json', PLAN_SHA))
    rows = {e['scene']: e for e in plan['scenes'] if e['scene'] in SCENES}
    references = {}
    for arm in ('source_probability', 'linear'):
        src = log / '20261108_score_cost_v2/runs' / ('cost_v2_round1_' + arm + '_attempt1')
        seal = json.loads(src.joinpath('cost_seal.json').read_bytes())
        for scene in SCENES:
            q = f'predictions_{scene}.npz'
            j = f'checks_{scene}.json'
            pred_blob = bound(src / q, seal['files'][q])
            check = json.loads(bound(src / j, seal['files'][j]))
            assert check['reference_prediction_exact'] and check['reference_probability_sha_exact']
            with np.load(src / q, allow_pickle=False) as z:
                pred = z['pred'].reshape(-1)
                ids = z['point_id']
                assert len(pred) == rows[scene]['points'] and np.array_equal(ids, np.arange(len(pred)))
                assert pred.dtype == np.uint8 and pred.max() < 57
            label_blob = pred.tobytes()
            put(a.output / 'refs' / f'{arm}_{scene}.bin', label_blob)
            references[f'{arm}_{scene}'] = {'probability_sha256': check['probability_sha256'],
                                            'prediction_bytes': len(label_blob), 'prediction_sha256': digest(label_blob)}
    info = {'scene_plan_sha256': PLAN_SHA, 'checkpoint_sha256': CKPT_SHA, 'original_cfg_sha256': CFG_SHA,
            'generated_config_bytes': len(cfg_payload), 'generated_config_sha256': digest(cfg_payload),
            'readout_bytes': a.output.joinpath('readout.npz').stat().st_size, 'readout_sha256': digest(a.output.joinpath('readout.npz').read_bytes()),
            'geometry_for_comparison': rows, 'references': references}
    put(a.output / 'manifest.json', (json.dumps(info, indent=2, ensure_ascii=True) + '\n').encode('ascii'))
    print({k: v for k, v in info.items() if k not in {'geometry_for_comparison', 'references'}})


if __name__ == '__main__':
    main()
