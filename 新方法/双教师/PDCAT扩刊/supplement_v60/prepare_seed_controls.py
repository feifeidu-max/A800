#!/usr/bin/env python3
"""Prepare, but do not run, fixed-support PDCAT v60 seed controls.

The input configs are parsed as literals.  No training framework is imported,
no jobs are launched, and existing output files are never overwritten.
"""

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import sys

# Importing the existing stdlib-only parser must not create files beside it.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_delivery_snapshot import map_data_roots, parse_config

ROOT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')
DATA_ROOTS = {
    'sc200': Path('/chencen005/server_management/datasets/public/ScanNet200'),
    'scpp': Path('/chencen005/server_management/datasets/public/ScanNetpp'),
}
PP_MODULE = Path(__file__).resolve().with_name('gfs_class_space_pp.py')
SEEDS = (20261127, 20261128, 20261129)
METHODS = ('original_dual_teacher', 'baseline_hop3d_control')
SETTINGS = tuple((dataset, shot) for dataset in ('sc200', 'scpp') for shot in (1, 5))
ANCHOR_KEYS = frozenset(('anchor_conf', 'anchor_teacher', 'anchor_mask', 'anchor_weight'))
PP_TABLE_SHA256 = 'bfd16a9bccbb0e652741913ba6e891b3dd5b5daf69e5c1587849015f13b4f4f9'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)
    return digest_bytes(text.encode('utf-8'))


def fingerprint(path, cache):
    path = Path(path)
    if path not in cache:
        digest = hashlib.sha256()
        size = 0
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                size += len(block)
                digest.update(block)
        cache[path] = {'path': str(path), 'bytes': size, 'sha256': digest.hexdigest()}
    return dict(cache[path])


def source_contract(cfg, dataset, shot):
    name = 'ScanNet200Dataset' if dataset == 'sc200' else 'ScanNetPPDataset'
    require(cfg['k_shot'] == shot and cfg['data']['regis2']['k_shot'] == shot,
            'original shot does not match setting')
    require(cfg['data']['regis2']['seed'] == 20 and cfg['regis_train_list'] == ['regis2'],
            'original fixed support must be regis2/seed 20')
    require(cfg['train']['type'] == 'GFS_VL_DualTeacherAccum_Trainer',
            'unexpected original trainer')
    require(cfg['data']['train']['type'] == name + '_DualTeacherAnchorTrain',
            'unexpected original training dataset')
    require(cfg['custom_imports'] == {'imports': ['dual_teacher_v4.hop3d_extensions'],
                                      'allow_failed_imports': False},
            'unexpected extension import')
    require(cfg['batch_size'] == 2 and cfg['dual_teacher_accum_steps'] == 4
            and cfg.get('dual_teacher_expected_micro_batch', 2) == 2,
            'original microbatch/accumulation differs from 2/4')
    require(cfg['epoch'] == 80 and cfg['eval_epoch'] == 80,
            'original training schedule is not 80 epochs')
    require(type(cfg['num_worker']) is int and cfg['num_worker'] > 0,
            'invalid original worker count')
    require(cfg['data'].get('val') is not None, 'original validation data missing')
    hooks = cfg['hooks']
    saver = [hook for hook in hooks if hook.get('type') == 'CheckpointSaver_MultiRegis']
    evaluator = [hook for hook in hooks if hook.get('type') == 'GFS_MultiregTrain_PreciseEvaluator']
    require(len(saver) == len(evaluator) == 1 and saver[0].get('save_freq') is None
            and evaluator[0].get('test_last') is True,
            'unexpected original checkpoint or precise evaluator rule')
    train = cfg['data']['train']
    require(Path(train['dual_teacher_manifest']).is_absolute()
            and Path(train['dual_teacher_target_dir']).is_absolute(),
            'original teacher bank paths must be absolute')
    collect = [step for step in train['transform'] if step.get('type') == 'Collect']
    require(len(collect) == 1 and {'anchor_conf', 'anchor_teacher', 'anchor_mask'}
            <= set(collect[0]['keys']), 'unexpected original anchor collection')


def make_baseline(original, dataset):
    cfg = copy.deepcopy(original)
    train = cfg['data']['train']
    train['type'] = ('ScanNet200Dataset_REGISTrain' if dataset == 'sc200'
                     else 'ScanNetPPDataset_REGISTrain')
    for key in list(train):
        if key.startswith('dual_teacher_'):
            del train[key]
    for transform in train['transform']:
        if transform.get('type') == 'Collect':
            keys = transform['keys']
            remaining = [key for key in keys if key not in ANCHOR_KEYS]
            transform['keys'] = tuple(remaining) if isinstance(keys, tuple) else remaining
    cfg['class_weight'] = None
    cfg['anchor_w_alpha'] = 0
    cfg['noise_class_ids'] = []
    cfg['noise_weight'] = 1
    return cfg


def config_text(cfg):
    text = '\n'.join('{} = {}'.format(key, pprint.pformat(value, width=100, sort_dicts=False))
                     for key, value in cfg.items()) + '\n'
    require(parse_config(text) == cfg, 'generated config does not round-trip as literals')
    return text


def pp_class_table(cfg, module_path, bank_manifest):
    # Read the trusted reconstructed module as text: importing it would require numpy.
    tree = ast.parse(Path(module_path).read_text(encoding='utf-8'))
    lists = [ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id == 'GFS30_INTERLEAVED']
    require(len(lists) == 1, 'ScanNet++ class table missing or ambiguous')
    names = lists[0]
    bases = list(cfg['CLASS_LABELS_BASE'])
    require(names == list(cfg['CLASS_LABELS_BASE_NOVEL']) and bases == names[:12]
            and len(names) == 30, 'ScanNet++ module and config class names differ')
    table_sha = digest_bytes(('\n'.join(names) + '##' + ','.join(bases)).encode('utf-8'))
    require(table_sha == PP_TABLE_SHA256, 'reconstructed ScanNet++ class table changed')
    bank = json.loads(Path(bank_manifest).read_text(encoding='utf-8'))
    require(bank.get('class_space', {}).get('table_sha256') == table_sha,
            'ScanNet++ bank and reconstructed class table differ')
    return table_sha


def prepare(output_dir, root=ROOT, data_roots=None, pp_module=PP_MODULE):
    """Validate all inputs, then exclusively create 24 config/protocol pairs."""
    root = Path(root)
    data_roots = DATA_ROOTS if data_roots is None else data_roots
    pp_module = Path(pp_module)
    output_dir = Path(output_dir).absolute()
    repo = root / 'repo'
    manifest_path = root / 'p0' / 'original_configs_manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    require(manifest.get('complete') is True, 'original config manifest is not complete')
    cache = {manifest_path: {'path': str(manifest_path), 'bytes': len(manifest_bytes),
                             'sha256': digest_bytes(manifest_bytes)}}

    # Check all four sources before hashing large inputs or writing anything.
    originals = {}
    for dataset, shot in SETTINGS:
        setting = '{}_k{}_r2'.format(dataset, shot)
        source_path = repo / 'ext_train' / 'original_configs' / (setting + '.py')
        source = source_path.read_bytes()
        source_sha = digest_bytes(source)
        entry = manifest['entries'][setting]
        require(source_sha == entry['sha256'], 'source SHA256 mismatch: ' + setting)
        cfg = parse_config(source.decode('utf-8'))
        source_contract(cfg, dataset, shot)
        cache[source_path] = {'path': str(source_path), 'bytes': len(source), 'sha256': source_sha}
        originals[setting] = (cfg, source_path, entry)

    generated = []
    for dataset, shot in SETTINGS:
        setting = '{}_k{}_r2'.format(dataset, shot)
        original, source_path, entry = originals[setting]
        data_root = Path(data_roots[dataset])
        backbone_dir = root / 'assets' / ('phase1_' + dataset)
        bank_dir = original['data']['train']['dual_teacher_target_dir']
        bank_manifest = original['data']['train']['dual_teacher_manifest']
        class_module = repo / 'dual_teacher_v4' / 'gfs_class_space_v4.py' if dataset == 'sc200' else pp_module
        files = {
            'source_config': fingerprint(source_path, cache),
            'source_manifest': fingerprint(manifest_path, cache),
            'runtime_extension': fingerprint(repo / 'dual_teacher_v4' / 'hop3d_extensions.py', cache),
            'pointcept_trainer': fingerprint(repo / 'pointcept' / 'engines' / 'train.py', cache),
            'pointcept_dataset': fingerprint(repo / 'pointcept' / 'datasets' /
                                             ('scannet.py' if dataset == 'sc200' else 'scannetpp.py'), cache),
            'pointcept_transforms': fingerprint(repo / 'pointcept' / 'datasets' / 'transform.py', cache),
            'checkpoint_hook': fingerprint(repo / 'pointcept' / 'engines' / 'hooks' / 'misc.py', cache),
            'evaluation_hook': fingerprint(repo / 'pointcept' / 'engines' / 'hooks' / 'evaluator.py', cache),
            'class_space_module': fingerprint(class_module, cache),
            'phase1_checkpoint': fingerprint(backbone_dir / 'model_best.pth', cache),
            'phase1_gradient_basis': fingerprint(backbone_dir / 'gradient_basis.pth', cache),
            'vlm_checkpoint': fingerprint(repo / 'pretrain_weights' / 'sparseunet32_636.pth', cache),
            'clip_checkpoint': fingerprint(root / 'assets' / 'clip' / 'ViT-B-32.pt', cache),
            'teacher_bank_manifest': fingerprint(bank_manifest, cache),
            'constructor_support_5shot_seed10': fingerprint(data_root / (dataset + '_regis_5_10.txt'), cache),
            'regis2_support': fingerprint(data_root / ('{}_regis_{}_20.txt'.format(dataset, shot)), cache),
        }
        require(files['regis2_support']['sha256'] == entry['support_sha256'],
                'support SHA256 mismatch: ' + setting)
        for file_name, key in (('model_best.pth', 'phase1_checkpoint'),
                               ('gradient_basis.pth', 'phase1_gradient_basis')):
            expected = manifest.get('initial_weights', {}).get(dataset, {}).get(file_name, {}).get('sha256')
            if expected is not None:
                require(files[key]['sha256'] == expected, 'phase1 SHA256 mismatch: ' + setting + '/' + file_name)
        pp_table_sha = pp_class_table(original, pp_module, bank_manifest) if dataset == 'scpp' else None

        mapped = copy.deepcopy(original)
        old_root = mapped['data_root']
        map_data_roots(mapped, old_root, data_root)
        mapped['backbone_weight'] = str(backbone_dir / 'model_best.pth')
        mapped['vlm_3d_weight'] = str(repo / 'pretrain_weights' / 'sparseunet32_636.pth')
        core_fields = ('model', 'optimizer', 'scheduler', 'param_dicts')
        core_hashes = {key: canonical_hash(mapped[key]) for key in core_fields}

        for seed in SEEDS:
            variants = {}
            for method in METHODS:
                cfg = copy.deepcopy(mapped) if method == METHODS[0] else make_baseline(mapped, dataset)
                cfg['seed'] = seed
                cfg['save_path'] = str(root / 'supplement_v60' / 'runs' / 'seed_controls_v1' /
                                       setting / method / ('seed_' + str(seed)))
                require({key: canonical_hash(cfg[key]) for key in core_fields} == core_hashes,
                        'paired core model/optimizer/scheduler mismatch')
                variants[method] = cfg

            for method, cfg in variants.items():
                pair_dir = output_dir / setting / method / ('seed_' + str(seed))
                text = config_text(cfg)
                protocol = {
                    'schema': 'pdcat_v60_fixed_support_seed_controls_v1',
                    'setting': setting, 'dataset': dataset, 'shot': shot,
                    'method': method, 'training_seed': seed, 'all_training_seeds': list(SEEDS),
                    'ready': False, 'training_started': False, 'inference_changed': False,
                    'main_result_replaced': False,
                    'annotation_scope': 'original dataset protocol; not strict-K',
                    'method_identity': ('original dual-teacher configuration' if method == METHODS[0] else
                                        'newly reconstructed HOP3D control; not a published HOP3D checkpoint'),
                    'baseline_loss_equivalence': 'not yet verified; a genuine training run is still required',
                    'execution_gate': {'status': 'blocked', 'requirements': [
                        'Verify equivalence to the original unweighted loss for the baseline.',
                        'Smoke-test the original validation and post-training evaluation entry points.',
                        'Verify the runtime resolves the stated class module and input files.',
                        'Review the generated configuration and ensure the run directory is unused.',
                    ]},
                    'config_file': str(pair_dir / 'config.py'),
                    'config_sha256': digest_bytes(text.encode('utf-8')),
                    'save_path': cfg['save_path'],
                    'source_config_sha256': files['source_config']['sha256'],
                    'inputs': files,
                    'teacher_bank': {'target_dir': bank_dir, 'manifest': bank_manifest,
                                     'used_by_this_method': method == METHODS[0],
                                     'note': 'Manifest hashed; per-scene bank files not individually rehashed.'},
                    'fixed_support': {'registration': 'regis2', 'shot': shot, 'seed': 20,
                                      'target_file': files['regis2_support'],
                                      'train_constructor_first_reads': {'shot': 5, 'seed': 10,
                                          'file': files['constructor_support_5shot_seed10']},
                                      'target_shot_injected_into_train_constructor': False},
                    'core_hashes': core_hashes,
                    'paired_core_hashes_equal': True,
                    'training': {'batch_size': cfg['batch_size'],
                                 'accumulation_steps': cfg['dual_teacher_accum_steps'],
                                 'epoch': cfg['epoch'], 'eval_epoch': cfg['eval_epoch'],
                                 'num_worker': cfg['num_worker'], 'trainer': cfg['train']['type']},
                    'original_evaluation': {'evaluate': original['evaluate'],
                                            'test_only': original['test_only'],
                                            'val_config_sha256': canonical_hash(original['data']['val']),
                                            'hooks': original['hooks'], 'test': original['test']},
                    'checkpoint_rule': {
                        'saver': 'CheckpointSaver_MultiRegis', 'save_freq': None,
                        'last_checkpoint': 'model/{regis_str}_model_last.pth',
                        'precise_evaluator': 'GFS_MultiregTrain_PreciseEvaluator',
                        'test_last': True,
                        'evaluation_model': 'final in-memory model after training',
                        'seed_selection': 'Use all three prespecified seeds; do not select the best seed.',
                    },
                    'runtime_requirements': {
                        'working_directory': str(repo),
                        'DUAL_TEACHER_CLASS_SPACE': ('gfs_class_space_v4' if dataset == 'sc200'
                                                     else 'gfs_class_space_pp'),
                        'pythonpath_prepend_in_order': [str(pp_module.parent), str(repo),
                            str(repo / 'pointcept' / 'models' / 'PLA'), str(repo / 'dual_teacher_v4')],
                        'pp_class_table_sha256': pp_table_sha,
                        'pp_bank_table_matches': True if dataset == 'scpp' else None,
                    },
                }
                generated.append((pair_dir, text, protocol))

    require(len(generated) == 24, 'expected 24 configurations')
    targets = [directory / filename for directory, _, _ in generated
               for filename in ('config.py', 'protocol.json')]
    require(len(set(targets)) == 48, 'output paths are not unique')
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError('refusing to overwrite: {}'.format(target))
    for directory, text, protocol in generated:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'config.py').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
        with (directory / 'protocol.json').open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(protocol, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    return len(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'supplement_v60' / 'configs' / 'seed_controls_v1')
    args = parser.parse_args()
    count = prepare(args.output_dir)
    print('Prepared {} config/protocol pairs in {}; all remain blocked.'.format(count, args.output_dir))


if __name__ == '__main__':
    main()
