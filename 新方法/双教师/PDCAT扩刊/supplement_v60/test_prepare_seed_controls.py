#!/usr/bin/env python3
"""CPU-only tests using disposable mock inputs; no training dependencies."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_seed_controls as controls
from run_delivery_snapshot import map_data_roots, parse_config


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents if isinstance(contents, bytes) else contents.encode('utf-8'))
    return path


def fake_config(dataset, shot, bank_dir, pp_names):
    family = 'ScanNet200Dataset' if dataset == 'sc200' else 'ScanNetPPDataset'
    root = 'data/ScanNet200' if dataset == 'sc200' else 'data/ScanNetpp'
    data = {
        'train': {'type': family + '_DualTeacherAnchorTrain', 'split': 'train',
                  'data_root': root, 'transform': [
                      {'type': 'ToTensor'},
                      {'type': 'Collect', 'keys': ('coord', 'segment', 'mask', 'anchor_conf',
                                                  'anchor_teacher', 'anchor_mask', 'anchor_weight'),
                       'feat_keys': ('color', 'normal')}],
                  'dual_teacher_target_dir': str(bank_dir),
                  'dual_teacher_manifest': str(bank_dir / 'manifest.json'),
                  'dual_teacher_strict': True, 'dual_teacher_anchor_cache_size': 8,
                  'test_mode': False, 'loop': 1},
        'val': {'type': family + '_TEST', 'data_root': root, 'split': 'val'},
        'test': {'type': family + '_TEST', 'data_root': root, 'split': 'test'},
    }
    for i in range(1, 6):
        data['regis' + str(i)] = {'type': family + '_REGIS', 'data_root': root,
                                   'k_shot': shot, 'seed': 10 * i}
    cfg = {
        'weight': '', 'resume': False, 'evaluate': shot == 5, 'test_only': False,
        'seed': 42, 'save_path': './old', 'num_worker': 3 if dataset == 'sc200' else 15,
        'batch_size': 2, 'epoch': 80, 'eval_epoch': 80,
        'hooks': [{'type': 'BackboneLoader', 'strict': False},
                  {'type': 'CheckpointSaver_MultiRegis', 'save_freq': None},
                  {'type': 'GFS_MultiregTrain_PreciseEvaluator', 'test_last': True}],
        'train': {'type': 'GFS_VL_DualTeacherAccum_Trainer'},
        'test': {'type': 'GFSSemSegTester', 'verbose': True},
        'custom_imports': {'imports': ['dual_teacher_v4.hop3d_extensions'],
                           'allow_failed_imports': False},
        'dual_teacher_accum_steps': 4, 'w_orth': 0.1 if dataset == 'sc200' else 1.0,
        'enable_ogd': True, 'w_me': 0.2,
        'model': {'type': 'RegisTrainSegmentor', 'backbone': {'type': 'PT-v3m1'},
                  'criteria': [{'type': 'CrossEntropyLoss'}]},
        'optimizer': {'type': 'Adam', 'lr': 0.001},
        'scheduler': {'type': 'MultiStepLR', 'milestones': [50, 100]},
        'param_dicts': [{'keyword': 'backbone', 'lr': 0.00005}],
        'data_root': root, 'k_shot': shot, 'regis_train_list': ['regis2'], 'data': data,
        'backbone_weight': './phase1/model.pth', 'vlm_3d_weight': './vlm.pth',
        'noise_class_ids': [1, 2], 'noise_weight': 0.4,
    }
    if dataset == 'sc200':
        cfg.update({'anchor_w_alpha': 3.0, 'class_weight': {'1': 1.5},
                    'dual_teacher_expected_micro_batch': 2})
    else:
        # The real PP configs rely on trainer defaults for these fields.
        cfg['CLASS_LABELS_BASE_NOVEL'] = pp_names
        cfg['CLASS_LABELS_BASE'] = pp_names[:12]
    return cfg


class SeedControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'root'
        self.repo = self.root / 'repo'
        self.data_roots = {'sc200': self.base / 'public' / 'ScanNet200',
                           'scpp': self.base / 'public' / 'ScanNetpp'}
        self.output = self.base / 'output'
        tree = ast.parse(controls.PP_MODULE.read_text(encoding='utf-8'))
        pp_names = next(ast.literal_eval(n.value) for n in tree.body
                        if isinstance(n, ast.Assign) and len(n.targets) == 1
                        and isinstance(n.targets[0], ast.Name)
                        and n.targets[0].id == 'GFS30_INTERLEAVED')
        for relative in ('dual_teacher_v4/hop3d_extensions.py',
                         'dual_teacher_v4/gfs_class_space_v4.py',
                         'pointcept/engines/train.py', 'pointcept/engines/hooks/misc.py',
                         'pointcept/engines/hooks/evaluator.py', 'pointcept/datasets/scannet.py',
                         'pointcept/datasets/scannetpp.py', 'pointcept/datasets/transform.py',
                         'pretrain_weights/sparseunet32_636.pth'):
            write(self.repo / relative, 'mock ' + relative)
        write(self.root / 'assets/clip/ViT-B-32.pt', 'mock clip')
        entries, initial, self.originals = {}, {}, {}
        for dataset in ('sc200', 'scpp'):
            initial[dataset] = {}
            for filename in ('model_best.pth', 'gradient_basis.pth'):
                path = write(self.root / 'assets' / ('phase1_' + dataset) / filename,
                             dataset + filename)
                initial[dataset][filename] = {'sha256': sha(path.read_bytes())}
            write(self.data_roots[dataset] / (dataset + '_regis_5_10.txt'), dataset + 'default')
            for shot in (1, 5):
                setting = '{}_k{}_r2'.format(dataset, shot)
                bank_dir = self.base / 'banks' / setting
                write(bank_dir / 'manifest.json', json.dumps({'class_space': {
                    'table_sha256': controls.PP_TABLE_SHA256 if dataset == 'scpp' else 'sc200'}}))
                support = write(self.data_roots[dataset] / ('{}_regis_{}_20.txt'.format(dataset, shot)),
                                setting + 'support')
                cfg = fake_config(dataset, shot, bank_dir, pp_names)
                self.originals[setting] = cfg
                text = '\n'.join('{} = {}'.format(k, pprint.pformat(v)) for k, v in cfg.items()) + '\n'
                source = write(self.repo / 'ext_train/original_configs' / (setting + '.py'), text)
                entries[setting] = {'sha256': sha(source.read_bytes()), 'support_sha256': sha(support.read_bytes())}
        write(self.root / 'p0/original_configs_manifest.json', json.dumps({
            'complete': True, 'entries': entries, 'initial_weights': initial}))

    def prepare(self):
        return controls.prepare(self.output, root=self.root, data_roots=self.data_roots,
                                pp_module=controls.PP_MODULE)

    def test_24_pairs_exact_changes_and_protocol(self):
        self.assertEqual(self.prepare(), 24)
        paths = list(self.output.rglob('config.py'))
        self.assertEqual(len(paths), 24)
        self.assertEqual(len(list(self.output.rglob('protocol.json'))), 24)
        seen = set()
        for dataset, shot in controls.SETTINGS:
            setting = '{}_k{}_r2'.format(dataset, shot)
            original = self.originals[setting]
            expected = copy.deepcopy(original)
            map_data_roots(expected, expected['data_root'], self.data_roots[dataset])
            expected['backbone_weight'] = str(self.root / 'assets' / ('phase1_' + dataset) / 'model_best.pth')
            expected['vlm_3d_weight'] = str(self.repo / 'pretrain_weights/sparseunet32_636.pth')
            for seed in controls.SEEDS:
                pair = {}
                for method in controls.METHODS:
                    directory = self.output / setting / method / ('seed_' + str(seed))
                    raw = (directory / 'config.py').read_bytes()
                    cfg = parse_config(raw.decode('utf-8'))
                    protocol = json.loads((directory / 'protocol.json').read_text(encoding='utf-8'))
                    seen.add((setting, method, cfg['seed']))
                    pair[method] = (cfg, protocol)
                    self.assertEqual(protocol['config_sha256'], sha(raw))
                    self.assertEqual(protocol['training_seed'], seed)
                    self.assertEqual(protocol['annotation_scope'], 'original dataset protocol; not strict-K')
                    for field in ('ready', 'training_started', 'inference_changed', 'main_result_replaced'):
                        self.assertIs(protocol[field], False)
                    self.assertEqual(protocol['execution_gate']['status'], 'blocked')
                    self.assertEqual(cfg['data']['regis2']['seed'], 20)
                    self.assertEqual(cfg['data']['regis2']['k_shot'], shot)
                    self.assertEqual(cfg['regis_train_list'], ['regis2'])
                    self.assertEqual(cfg['epoch'], 80)
                    self.assertEqual(cfg['num_worker'], original['num_worker'])
                    self.assertEqual(cfg['evaluate'], original['evaluate'])
                    self.assertEqual(cfg['hooks'], original['hooks'])
                    self.assertEqual(cfg['data']['val'], expected['data']['val'])
                    self.assertEqual(protocol['fixed_support']['train_constructor_first_reads']['seed'], 10)
                    self.assertEqual(protocol['fixed_support']['train_constructor_first_reads']['shot'], 5)
                    self.assertFalse(protocol['fixed_support']['target_shot_injected_into_train_constructor'])
                    self.assertEqual(cfg['save_path'], str(self.root / 'supplement_v60/runs/seed_controls_v1' /
                                                          setting / method / ('seed_' + str(seed))))
                actual_original = pair[controls.METHODS[0]][0]
                wanted_original = copy.deepcopy(expected)
                wanted_original['seed'] = seed
                wanted_original['save_path'] = actual_original['save_path']
                self.assertEqual(actual_original, wanted_original)
                actual_baseline, baseline_protocol = pair[controls.METHODS[1]]
                wanted_baseline = copy.deepcopy(wanted_original)
                wanted_baseline['save_path'] = actual_baseline['save_path']
                train = wanted_baseline['data']['train']
                train['type'] = ('ScanNet200Dataset_REGISTrain' if dataset == 'sc200'
                                 else 'ScanNetPPDataset_REGISTrain')
                for key in list(train):
                    if key.startswith('dual_teacher_'):
                        del train[key]
                train['transform'][-1]['keys'] = ('coord', 'segment', 'mask')
                wanted_baseline.update(class_weight=None, anchor_w_alpha=0, noise_class_ids=[], noise_weight=1)
                self.assertEqual(actual_baseline, wanted_baseline)
                self.assertEqual(pair[controls.METHODS[0]][1]['core_hashes'], baseline_protocol['core_hashes'])
                self.assertFalse(baseline_protocol['teacher_bank']['used_by_this_method'])
                if dataset == 'scpp':
                    self.assertTrue(baseline_protocol['runtime_requirements']['pp_bank_table_matches'])
        self.assertEqual(len(seen), 24)

    def test_changed_source_rejected_before_output(self):
        source = self.repo / 'ext_train/original_configs/scpp_k5_r2.py'
        source.write_bytes(source.read_bytes() + b'\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'source SHA256 mismatch'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_changed_support_rejected_before_output(self):
        write(self.data_roots['sc200'] / 'sc200_regis_1_20.txt', 'changed')
        with self.assertRaisesRegex(ValueError, 'support SHA256 mismatch'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_pp_bank_class_table_mismatch_rejected_before_output(self):
        write(self.base / 'banks/scpp_k5_r2/manifest.json', '{"class_space": {"table_sha256": "bad"}}')
        with self.assertRaisesRegex(ValueError, 'bank and reconstructed class table differ'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_existing_outputs_not_overwritten(self):
        self.prepare()
        target = next(self.output.rglob('config.py'))
        before = target.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(target.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
