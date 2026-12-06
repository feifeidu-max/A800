"""Prepare the original-method CSR gate/noise by RAR factorial, without training."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import pprint
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_delivery_snapshot import canonical_hash, parse_config, sha256_file

ROOT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')


def require(value, message):
    if not value:
        raise ValueError(message)


def variant_config(full, csr, rar, counterfactual_dir=None):
    cfg = copy.deepcopy(full)
    if not csr:
        require(counterfactual_dir is not None, 'CSR-off requires the verified ungated bank')
        cfg['data']['train']['dual_teacher_target_dir'] = str(counterfactual_dir)
        cfg['data']['train']['dual_teacher_manifest'] = str(Path(counterfactual_dir) / 'manifest.json')
        cfg['noise_class_ids'] = []
        cfg['noise_weight'] = 1.0
    if not rar:
        cfg['anchor_w_alpha'] = 0.0
        cfg['class_weight'] = None
    return cfg


def fp(path):
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


def prepare(root=ROOT):
    root = Path(root)
    output = root / 'supplement_v60/configs/factorial_v1'
    require(not output.exists(), 'factorial preparation already exists')
    rows = []
    for shot in (1, 5):
        setting = 'sc200_k%d_r2' % shot
        shared = root / 'supplement_v60/configs/seed_controls_v1' / setting / 'original_dual_teacher/seed_20261127'
        shared_protocol = json.loads((shared / 'protocol.json').read_bytes())
        require(sha256_file(shared / 'config.py') == shared_protocol['config_sha256'], 'shared full config changed')
        full = parse_config((shared / 'config.py').read_text())
        require(full['epoch'] == full['eval_epoch'] == 80 and full['seed'] == 20261127
                and full['data']['regis2']['seed'] == 20 and full['k_shot'] == shot,
                'shared schedule or support identity differs')
        counterfactual = root / 'supplement_v60/banks' / ('csr_off_sc200_k%d_r2_v1' % shot)
        manifest_path = counterfactual / 'manifest.json'
        m = json.loads(manifest_path.read_bytes())
        progress_path = counterfactual / 'progress.json'
        progress = json.loads(progress_path.read_bytes())
        require(progress['status'] == 'completed' and progress['complete'] is True
                and progress['labels_exact_scenes'] == progress['scenes_total'] == 1201,
                'CSR-off input has not passed complete original label replay')
        require(m['supplement']['class_gate_enabled'] is False
                and m['supplement']['confidence_calibration_held_fixed'] is True
                and m['supplement']['ground_truth_read_by_this_builder'] is False,
                'unexpected CSR-off input definition')
        original_manifest = json.loads(Path(full['data']['train']['dual_teacher_manifest']).read_bytes())
        for key in ('scene_set_sha256', 'n_scenes', 'class_space', 'total_points', 'calibration_sha256'):
            require(m[key] == original_manifest[key], 'bank identity differs: ' + key)
        if shot == 5:
            require(progress['confidence_exact_scenes'] == 1201, 'old confidence replay did not fully pass')
        core = {key: canonical_hash(full[key]) for key in ('model', 'optimizer', 'scheduler', 'param_dicts')}
        for csr, rar in ((False, False), (True, False), (False, True), (True, True)):
            name = 'CSR%d_RAR%d' % (csr, rar)
            cfg = variant_config(full, csr, rar, counterfactual)
            shared_result = csr and rar
            directory = output / setting / name
            if shared_result:
                config_path = shared / 'config.py'
                require(cfg == full, 'full factorial cell must share the exact original seed-control config')
                config_hash = sha256_file(config_path)
                text = None
            else:
                cfg['save_path'] = str(root / 'supplement_v60/runs/factorial_v1' / setting / name)
                config_path = directory / 'config.py'
                text = '\n'.join(k + ' = ' + pprint.pformat(v, width=100, sort_dicts=False)
                                 for k, v in cfg.items()) + '\n'
                require(parse_config(text) == cfg, 'factorial config is not literal round-trip safe')
                config_hash = hashlib.sha256(text.encode()).hexdigest()
            require({key: canonical_hash(cfg[key]) for key in core} == core, 'model or training optimizer changed')
            inputs = copy.deepcopy(shared_protocol['inputs'])
            inputs['teacher_bank_manifest'] = fp(cfg['data']['train']['dual_teacher_manifest'])
            inputs['CSR_off_preparation_evidence'] = fp(progress_path)
            protocol = {'schema': 'pdcat_v60_CSR_RAR_factorial_v1', 'setting': setting,
                        'CSR': csr, 'RAR': rar, 'training_seed': 20261127, 'support_seed': 20,
                        'ready': False, 'training_started': False, 'inference_changed': False,
                        'main_result_replaced': False, 'config_file': str(config_path), 'config_sha256': config_hash,
                        'save_path': cfg['save_path'], 'epochs': 80, 'core_hashes': core, 'inputs': inputs,
                        'definition': {'CSR': 'class-wise anchor gate and online noisy-class suppression',
                                       'RAR': 'anchor confidence and class scarcity weighting',
                                       'confidence_calibration': 'same frozen tables across the CSR levels',
                                       'global_semantic_score_margin_filters': 'held fixed as stored historically',
                                       'score_field_is_not_reinterpreted_as_max_softmax': True,
                                       'class_and_instance_caps': 'held fixed',
                                       '1shot_confidence_absent_fallback': 'preserve the original unit confidence factor'},
                        'shared_full_cell': {'reuse_existing_seed_control': shared_result,
                                             'protocol': str(shared / 'protocol.json') if shared_result else None},
                        'historical_sequential_ablation_row_reused_as_new_result': False,
                        'annotation_scope': 'original full support-scene calibration and training audit; not strict-K',
                        'execution_gate': 'requires original-loader real-batch smoke and separate valid reservation admission'}
            rows.append((directory, text, protocol))
    output.mkdir(parents=True)
    for directory, text, protocol in rows:
        directory.mkdir(parents=True)
        if text is not None:
            with (directory / 'config.py').open('x') as stream:
                stream.write(text)
        with (directory / 'protocol.json').open('x') as stream:
            json.dump(protocol, stream, indent=2, allow_nan=False)
    return output, len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    folder, count = prepare()
    print('Prepared %d factorial cells in %s; no training started.' % (count, folder))
