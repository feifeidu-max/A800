"""Build source and label-free geometry identities in a new remote experiment root."""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil

REPO = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
EXP = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp')
COMMON_SOURCES = ['pointcept/datasets/defaults.py', 'pointcept/datasets/transform.py',
    'pointcept/datasets/utils.py', 'pointcept/models/default.py', 'pointcept/engines/test.py']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        assert not node.args and all(kw.arg for kw in node.keywords)
        return {kw.arg: literal(kw.value) for kw in node.keywords}
    if isinstance(node, ast.Dict):
        return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.Tuple, ast.List)):
        values = [literal(v) for v in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    return ast.literal_eval(node)


def config_data(path):
    values = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('data', 'model', 'k_shot', 'regis_train_list'):
                    values[target.id] = literal(node.value)
    return values


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    (ROOT / 'source_v1').mkdir(parents=True, exist_ok=False)
    (ROOT / 'plans_v1').mkdir(exist_ok=False)
    (ROOT / 'runs').mkdir(exist_ok=False)
    datasets = {}
    for dataset, name, expected in (('sc200', 'ScanNet200', 312), ('scpp', 'ScanNetpp', 50)):
        data = Path('/datasets/public') / name
        pattern = r'scene\d{4}_\d{2}' if dataset == 'sc200' else r'[0-9a-f]{10}'
        scenes = sorted(p.name for p in (data / 'val').iterdir() if p.is_dir() and re.fullmatch(pattern, p.name))
        assert len(scenes) == expected
        geometry = {}
        for index, scene in enumerate(scenes):
            geometry[scene] = {}
            for field in ('coord', 'color', 'normal'):
                path = data / 'val' / scene / (field + '.npy')
                geometry[scene][field] = dict(sha256=sha(path), bytes=path.stat().st_size)
            if (index + 1) % 25 == 0 or index + 1 == expected:
                print(json.dumps(dict(stage='geometry', dataset=dataset, completed=index+1, total=expected)), flush=True)
        sources = COMMON_SOURCES + (['pointcept/datasets/scannet.py',
            'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py'] if dataset == 'sc200' else
            ['pointcept/datasets/scannetpp.py', 'pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py'])
        source_sha = {name: sha(REPO / name) for name in sources}
        datasets[dataset] = dict(data_root=str(data.resolve()), query_scenes=scenes, query_geometry=geometry,
            query_inventory_sha256=hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            source_sha256=source_sha)
    entries = {}
    for dataset in ('sc200', 'scpp'):
        for shot in (1, 5):
            for regis in range(1, 6):
                key = '%s_k%d_r%d' % (dataset, shot, regis)
                if dataset == 'scpp':
                    experiment = EXP / 'scannetpp' / ('dualteach_pp_k%d_regis%d_bs2accum4_20260902' % (shot, regis))
                elif shot == 1:
                    experiment = EXP / 'scannet200' / ('dualteach_f2_anchor_v2a12_k1_regis%d_k1calib_20260920' % regis)
                else:
                    date = '20260902' if regis in (1, 3) else '20260828'
                    experiment = EXP / 'scannet200' / ('dualteach_f2_anchor_v2a12_k5_regis%d_%s' % (regis, date))
                original = experiment / 'config.py'
                checkpoint = experiment / ('model/regis%d_model_last.pth' % regis)
                config = config_data(original)
                assert config['k_shot'] == shot and config['regis_train_list'] == ['regis%d' % regis]
                assert config['data']['train']['dual_teacher_strict'] is True
                assert config['data']['train']['type'] == ('ScanNet200Dataset_DualTeacherAnchorTrain' if dataset == 'sc200' else 'ScanNetPPDataset_DualTeacherAnchorTrain')
                assert config['model']['type'] == 'RegisTrainSegmentor' and config['model']['num_base_classes'] == 12
                assert config['model']['num_novel_classes'] == (45 if dataset == 'sc200' else 18)
                controlled = ROOT / 'source_v1' / (key + '_config.py')
                with controlled.open('xb') as stream:
                    stream.write(original.read_bytes())
                support = Path(datasets[dataset]['data_root']) / ('%s_regis_%d_%d.txt' % ('sc200' if dataset == 'sc200' else 'scpp', shot, regis*10))
                assert len(support.read_text().splitlines()) == shot * (45 if dataset == 'sc200' else 18)
                entry = dict(datasets[dataset], dataset=dataset, shot=shot, regis=regis, num_base=12,
                    num_classes=57 if dataset == 'sc200' else 30, config_path=str(controlled),
                    config_sha256=sha(controlled), original_config_path=str(original),
                    checkpoint_path=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                    checkpoint_bytes=checkpoint.stat().st_size, support_path=str(support), support_sha256=sha(support),
                    already_completed=(dataset == 'sc200' and shot == 5),
                    training_type=config['data']['train']['type'], dual_teacher_strict=True,
                    anchor_path=config['data']['train'].get('dual_teacher_target_dir'))
                assert entry['config_sha256'] == sha(original)
                entries[key] = entry
                print(json.dumps(dict(stage='source', key=key, sha256=entry['checkpoint_sha256'])), flush=True)
    ledger = dict(schema_version=1, entries=entries, excluded_sc200_k1_original='5-shot anchor calibration violates 1-shot label budget',
                  query_gt_read=False, checkpoint_tensors_loaded=False)
    write(ROOT / 'plans_v1/source_ledger.json', ledger)
    print(json.dumps(dict(status='complete', ledger_sha256=sha(ROOT/'plans_v1/source_ledger.json'), entries=len(entries))), flush=True)


if __name__ == '__main__':
    main()
