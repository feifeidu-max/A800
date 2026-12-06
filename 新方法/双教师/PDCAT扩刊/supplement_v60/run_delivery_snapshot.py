#!/usr/bin/env python3
"""Original PDCAT v60 ScanNet200/ScanNet++ delivery diagnostic; no updates.

Run only in the existing env_pointcept environment on the authorized host.  This
entry point reads the frozen configuration as data and uses the original runtime.
It intentionally does not call trainer.train() or change model source files.
"""

import argparse
import ast
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import traceback
from datetime import datetime, timedelta, timezone


ROOT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')
REPO = ROOT / 'repo'
DATA_ROOTS = {
    'sc200': Path('/chencen005/server_management/datasets/public/ScanNet200'),
    'scpp': Path('/chencen005/server_management/datasets/public/ScanNetpp'),
}
RUNS_ROOT = ROOT / 'supplement_v60' / 'runs'
MANIFEST = ROOT / 'p0' / 'original_configs_manifest.json'
EXTENSION = REPO / 'dual_teacher_v4' / 'hop3d_extensions.py'
VLM_WEIGHT = REPO / 'pretrain_weights' / 'sparseunet32_636.pth'
BEIJING = timezone(timedelta(hours=8))
RESERVATION_GPUS = {12: 2, 14: 0, 36: 7}


def now_text():
    return datetime.now(BEIJING).isoformat(timespec='seconds')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('required file missing: {}'.format(path))
    return {'path': str(path), 'bytes': path.stat().st_size,
            'sha256': sha256_file(path)}


def canonical_hash(value):
    content = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _literal(node):
    """Interpret the small, non-executable subset used by these configs."""
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(node.value, (str, int, float, bool)):
            return node.value
        raise ValueError('unsupported constant')
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_literal(item) for item in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            raise ValueError('dictionary expansion is not allowed')
        return {_literal(key): _literal(value)
                for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('invalid numeric unary expression')
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        if len(node.args) > 1 or any(keyword.arg is None for keyword in node.keywords):
            raise ValueError('unsupported dict call')
        args = [_literal(item) for item in node.args]
        if args and not isinstance(args[0], (dict, list, tuple)):
            raise ValueError('unsupported dict positional argument')
        keywords = {item.arg: _literal(item.value) for item in node.keywords}
        return dict(*args, **keywords)
    raise ValueError('non-literal configuration expression: {}'.format(type(node).__name__))


def parse_config(source):
    tree = ast.parse(source, mode='exec')
    result = {}
    for statement in tree.body:
        if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)):
            continue
        if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)):
            raise ValueError('configuration must contain only literal assignments')
        name = statement.targets[0].id
        if name in result:
            raise ValueError('duplicate configuration key: {}'.format(name))
        result[name] = _literal(statement.value)
    return result


def _parse_book_time(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=BEIJING)
    return parsed.astimezone(BEIJING)


def _book(command):
    executable = Path.home() / '.local' / 'bin' / 'gpu-book'
    proc = subprocess.run([str(executable), command], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True,
                          timeout=30, check=False)
    if proc.returncode != 0:
        raise RuntimeError('gpu-book {} failed: {}'.format(command, proc.stderr.strip()))
    payload = json.loads(proc.stdout)
    if not isinstance(payload, dict) or payload.get('ok') is not True:
        raise RuntimeError('gpu-book {} returned an error'.format(command))
    return payload


def check_reservation(gpu, reservation_id):
    # This function must complete before importing numpy, torch or Pointcept.
    if reservation_id not in RESERVATION_GPUS or RESERVATION_GPUS[reservation_id] != gpu:
        raise ValueError('GPU does not match an approved diagnostic reservation')
    mine = _book('mine')
    usage = _book('gpus')
    matches = [r for r in mine.get('reservations', []) if r.get('id') == reservation_id]
    if len(matches) != 1:
        raise RuntimeError('reservation is not uniquely present in gpu-book mine')
    row = matches[0]
    if row.get('user') != 'duqifei' or row.get('status') not in ('pending', 'active', 'confirmed'):
        raise RuntimeError('reservation owner or status is not eligible')
    if gpu not in row.get('gpus', []):
        raise RuntimeError('reservation does not include the requested GPU')
    start, end = _parse_book_time(row['start']), _parse_book_time(row['end'])
    now = datetime.now(BEIJING)
    if not (start <= now < end and end - now >= timedelta(minutes=20)):
        raise RuntimeError('reservation must be active with at least 20 minutes remaining')
    if usage.get('stale') is not False:
        raise RuntimeError('GPU usage sample is stale or unavailable')
    cards = [g for g in usage.get('gpus', []) if g.get('gpu') == gpu]
    if len(cards) != 1:
        raise RuntimeError('GPU not uniquely present in usage sample')
    count = cards[0].get('process_count')
    if type(count) is not int or count != 0 or cards[0].get('available') is not True:
        raise RuntimeError('GPU is unavailable or has a running process')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible != str(gpu):
        raise RuntimeError('CUDA_VISIBLE_DEVICES must exactly match the selected GPU')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return {'reservation': row, 'gpu_sample': cards[0],
            'sampled_at': usage.get('sampled_at'), 'checked_at': now.isoformat(),
            'remaining_seconds': (end - now).total_seconds(),
            'cuda_visible_devices': str(gpu), 'cuda_device_order': 'PCI_BUS_ID'}


def map_data_roots(value, old_root, data_root):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'data_root':
                if item != old_root:
                    raise ValueError('unexpected original data_root: {}'.format(item))
                value[key] = str(data_root)
            else:
                map_data_roots(item, old_root, data_root)
    elif isinstance(value, (list, tuple)):
        for item in value:
            map_data_roots(item, old_root, data_root)


def load_original_config(dataset, shot, run_dir):
    data_root = DATA_ROOTS[dataset]
    backbone = ROOT / 'assets' / ('phase1_' + dataset) / 'model_best.pth'
    class_space = 'gfs_class_space_v4' if dataset == 'sc200' else 'gfs_class_space_pp'
    class_space_file = (REPO / 'dual_teacher_v4' / (class_space + '.py')
                        if dataset == 'sc200' else
                        Path(__file__).resolve().with_name(class_space + '.py'))
    key = '{}_k{}_r2'.format(dataset, shot)
    config_path = REPO / 'ext_train' / 'original_configs' / (key + '.py')
    source = config_path.read_bytes()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    entry = manifest['entries'][key]
    config_hash = hashlib.sha256(source).hexdigest()
    if config_hash != entry['sha256']:
        raise RuntimeError('original config SHA256 disagrees with manifest')
    cfg = parse_config(source.decode('utf-8'))
    if (cfg['k_shot'] != shot or cfg['data']['regis2']['seed'] != 20
            or cfg['data']['regis2']['k_shot'] != shot
            or cfg['train']['type'] != 'GFS_VL_DualTeacherAccum_Trainer'
            or cfg['custom_imports'] != {'imports': ['dual_teacher_v4.hop3d_extensions'],
                                        'allow_failed_imports': False}
            or cfg['dual_teacher_accum_steps'] != 4
            or cfg['weight'] != ''):
        raise RuntimeError('unexpected original configuration contract')
    if dataset == 'scpp':
        os.environ['DUAL_TEACHER_CLASS_SPACE'] = class_space
    elif os.environ.get('DUAL_TEACHER_CLASS_SPACE', class_space) != class_space:
        raise RuntimeError('{} requires {}'.format(dataset, class_space))
    original = copy.deepcopy(cfg)
    old_root = cfg['data_root']
    map_data_roots(cfg, old_root, data_root)
    cfg['backbone_weight'] = str(backbone)
    cfg['vlm_3d_weight'] = str(VLM_WEIGHT)
    cfg['save_path'] = str(run_dir)
    cfg['evaluate'] = False
    cfg['test_only'] = False
    cfg['data']['val'] = None
    hooks = [hook for hook in cfg['hooks'] if hook.get('type') == 'BackboneLoader']
    if len(hooks) != 1:
        raise RuntimeError('expected exactly one original BackboneLoader')
    cfg['hooks'] = hooks

    # The original REGIS dataset otherwise creates missing files in the shared
    # dataset root. The constructor first reads 5-shot/seed-10 before regis2.
    default_support = data_root / '{}_regis_5_10.txt'.format(dataset)
    target_support = data_root / '{}_regis_{}_20.txt'.format(dataset, shot)
    default_fp, support_fp = file_fingerprint(default_support), file_fingerprint(target_support)
    if support_fp['sha256'] != entry['support_sha256']:
        raise RuntimeError('target support SHA256 disagrees with manifest')
    teacher_manifest = Path(cfg['data']['train']['dual_teacher_manifest'])
    files = {
        'original_config': {'path': str(config_path), 'bytes': len(source), 'sha256': config_hash},
        'original_configs_manifest': file_fingerprint(MANIFEST),
        'runtime_extension': file_fingerprint(EXTENSION),
        'pointcept_trainer': file_fingerprint(REPO / 'pointcept/engines/train.py'),
        'pointcept_dataset': file_fingerprint(REPO / 'pointcept/datasets' /
                                             ('scannet.py' if dataset == 'sc200' else 'scannetpp.py')),
        'pointcept_transforms': file_fingerprint(REPO / 'pointcept/datasets/transform.py'),
        'class_space': file_fingerprint(class_space_file),
        'phase1_checkpoint': file_fingerprint(backbone),
        'phase1_gradient_basis': file_fingerprint(backbone.parent / 'gradient_basis.pth'),
        'vlm_checkpoint': file_fingerprint(VLM_WEIGHT),
        'clip_checkpoint': file_fingerprint(ROOT / 'assets/clip/ViT-B-32.pt'),
        'teacher_manifest': file_fingerprint(teacher_manifest),
        'default_support_5shot_seed10': default_fp,
        'regis2_support': support_fp,
        'delivery_metrics': file_fingerprint(Path(__file__).resolve().with_name('delivery_metrics.py')),
    }
    expected_backbone = manifest.get('initial_weights', {}).get(dataset, {}).get('model_best.pth', {}).get('sha256')
    if expected_backbone and files['phase1_checkpoint']['sha256'] != expected_backbone:
        raise RuntimeError('phase1 checkpoint SHA256 disagrees with manifest')
    metadata = {
        'protocol': ('original_pdcat_v60_scannet200_regis2_zero_update' if dataset == 'sc200'
                     else 'original_pdcat_v60_scannetpp_regis2_zero_update'),
        'dataset': dataset,
        'limitation': ('Initial-checkpoint real-batch diagnostic only. The base runtime has not '
                       'been proven byte-identical to historical training; no 45.98 reproduction is claimed.'),
        'config_manifest_entry': entry,
        'files': files,
        'dataset_root': str(data_root),
        'dataset_train_config_sha256': canonical_hash(original['data']['train']),
        'dataset_regis2_config_sha256': canonical_hash(original['data']['regis2']),
        'train_transform_sha256': canonical_hash(original['data']['train']['transform']),
        'support_transform_sha256': canonical_hash(original['data']['regis2']['transform']),
        'original_train_transform': original['data']['train']['transform'],
        'original_support_transform': original['data']['regis2']['transform'],
        'original_and_mapped_data_root': [old_root, str(data_root)],
        'original_seed': original['seed'],
        'initial_train_loader_support': {'shot': 5, 'seed': 10},
        'active_train_loader_support': {'shot': shot, 'seed': 20},
        'config_overrides': ['data_root mapping', 'backbone_weight', 'vlm_3d_weight',
                             'save_path', 'evaluate=false', 'test_only=false',
                             'data.val=null', 'only original BackboneLoader hook'],
    }
    return cfg, metadata


def json_finite(value, path='$', bad=None):
    if bad is None:
        bad = []
    if isinstance(value, float) and not math.isfinite(value):
        bad.append(path)
        return None
    if isinstance(value, dict):
        return {str(k): json_finite(v, path + '.' + str(k), bad) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(v, path + '[' + str(i) + ']', bad) for i, v in enumerate(value)]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('unsupported JSON value at {}: {}'.format(path, type(value).__name__))


def write_json(path, value):
    # A run directory is exclusively created; atomic replacement only updates
    # files belonging to this run, never a pre-existing run.
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    temp = Path(str(path) + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(text)
    os.replace(str(temp), str(path))


class State:
    def __init__(self, run_dir, args):
        self.path = run_dir / 'state.json'
        self.value = {'status': 'init', 'batches_done': 0, 'batches_total': args.batches,
                      'pid': os.getpid(), 'gpu': args.gpu, 'dataset': args.dataset, 'shot': args.shot,
                      'reservation_id': args.reservation_id, 'run_dir': str(run_dir),
                      'method': args.method, 'eval_smoke_requested': args.eval_smoke,
                      'started_at': now_text(), 'updated_at': now_text()}
        self.update('init')

    def update(self, status, **fields):
        self.value.update(fields)
        self.value['status'] = status
        self.value['updated_at'] = now_text()
        write_json(self.path, self.value)


def snapshot_rng(torch, np):
    return (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone(),
            [state.clone() for state in torch.cuda.get_rng_state_all()])


def restore_rng(saved, torch, np):
    random.setstate(saved[0])
    np.random.set_state(saved[1])
    torch.random.set_rng_state(saved[2])
    torch.cuda.set_rng_state_all(saved[3])


def model_snapshot(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def same_state(left, right, torch, np):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_state(left[k], right[k], torch, np) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(same_state(a, b, torch, np) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


@contextlib.contextmanager
def prohibit_updates(trainer, counters):
    patched = []
    def install(obj, name, key):
        if obj is None:
            return
        original = getattr(obj, name)
        had_instance_attribute = name in vars(obj)
        def forbidden(*args, **kwargs):
            counters[key] += 1
            raise RuntimeError('{} was called in a zero-update diagnostic'.format(key))
        setattr(obj, name, forbidden)
        patched.append((obj, name, original, had_instance_attribute))
    try:
        install(trainer.optimizer, 'step', 'optimizer_step_attempts')
        install(trainer.scheduler, 'step', 'scheduler_step_attempts')
        install(trainer.scaler, 'step', 'scaler_step_attempts')
        install(trainer.scaler, 'update', 'scaler_update_attempts')
        yield
    finally:
        for obj, name, original, had_instance_attribute in reversed(patched):
            if had_instance_attribute:
                setattr(obj, name, original)
            else:
                delattr(obj, name)


def audit_batch(trainer, batch, index, torch, np, summarize_delivery, counters):
    saved_model = model_snapshot(trainer.model)
    saved_rng = snapshot_rng(torch, np)
    saved_optimizer = copy.deepcopy(trainer.optimizer.state_dict())
    saved_scheduler = copy.deepcopy(trainer.scheduler.state_dict())
    saved_scaler = copy.deepcopy(trainer.scaler.state_dict()) if trainer.scaler is not None else None
    captured = {}
    original_calibrate = trainer.target_calibrate

    def capture_calibrate(input_dict):
        result = original_calibrate(input_dict)
        captured['target'] = result[0].detach().cpu().clone()
        captured['pseudo'] = result[1].detach().cpu().clone()
        return result

    def capture_forward(module, inputs, output):
        if 'logits' in captured:
            raise RuntimeError('original run_step invoked the segmentation model more than once')
        captured['logits'] = output['seg_logits'].detach().cpu().clone()

    handle = None
    try:
        trainer._dt_micro_count = 0
        trainer.comm_info['iter'] = index
        trainer.comm_info['input_dict'] = copy.deepcopy(batch)
        trainer.target_calibrate = capture_calibrate
        handle = trainer.model.register_forward_hook(capture_forward)
        try:
            trainer.run_step()
        finally:
            handle.remove()
            handle = None
            trainer.target_calibrate = original_calibrate
        if trainer._dt_micro_count != 1:
            raise RuntimeError('original run_step did not execute exactly one microbatch')
        output = trainer.comm_info['model_output_dict']
        original_scalars = {name: float(value.detach().item()) for name, value in output.items()
                            if isinstance(value, torch.Tensor) and value.numel() == 1}
        if 'seg_loss' not in original_scalars:
            raise RuntimeError('original run_step did not report seg_loss')
        trainer.comm_info.pop('model_output_dict', None)
        trainer.comm_info.pop('input_dict', None)
        trainer.model.zero_grad(set_to_none=True)
        trainer.model.load_state_dict(saved_model, strict=True)
        restore_rng(saved_rng, torch, np)
        trainer._dt_micro_count = 0

        audit_input = copy.deepcopy(batch)
        for key, value in audit_input.items():
            if isinstance(value, torch.Tensor):
                audit_input[key] = value.cuda(non_blocking=True)
        input_segment = audit_input['segment'].clone()
        native_mask = audit_input['mask'].clone()
        target, pseudo_mask, _ = trainer.target_calibrate(audit_input)
        with torch.cuda.amp.autocast(enabled=trainer.cfg.enable_amp):
            audit_output = trainer.model(audit_input)
            logits = audit_output['seg_logits']
            summary, audit_loss = summarize_delivery(
                logits, input_segment, target, pseudo_mask, native_mask,
                anchor_conf=audit_input.get('anchor_conf'),
                anchor_mask=audit_input.get('anchor_mask'),
                class_weights=trainer._dt_class_weight_t,
                noise_class_ids=trainer._dt_noise_ids or (),
                noise_weight=trainer._dt_noise_weight,
                alpha=trainer._dt_anchor_w_alpha, tau=trainer._dt_anchor_w_tau)
            no_rar_summary, no_rar_loss = summarize_delivery(
                logits, input_segment, target, pseudo_mask, native_mask,
                anchor_conf=audit_input.get('anchor_conf'),
                anchor_mask=audit_input.get('anchor_mask'),
                class_weights=None,
                noise_class_ids=trainer._dt_noise_ids or (),
                noise_weight=trainer._dt_noise_weight,
                alpha=0.0, tau=trainer._dt_anchor_w_tau)
        original_loss = original_scalars['seg_loss']
        replay_loss = float(audit_loss.detach().item())
        loss_diff = abs(replay_loss - original_loss)
        relative_diff = loss_diff / max(abs(original_loss), abs(replay_loss), 1e-30)
        targets_equal = torch.equal(captured['target'], target.detach().cpu())
        pseudo_equal = torch.equal(captured['pseudo'], pseudo_mask.detach().cpu())
        replay_logits = logits.detach().cpu()
        if captured['logits'].shape != replay_logits.shape:
            raise RuntimeError('original and audit logits shapes differ')
        max_logit_diff = (float((captured['logits'].float() - replay_logits.float()).abs().max().item())
                          if replay_logits.numel() else 0.0)
        flags = []
        if summary['weight_flags']['weight_path'] != 'weighted':
            flags.append(summary['weight_flags']['weight_path'])
        if not targets_equal:
            flags.append('target_replay_mismatch')
        if not pseudo_equal:
            flags.append('pseudo_mask_replay_mismatch')
        if not math.isfinite(relative_diff) or relative_diff > 1e-4:
            flags.append('seg_loss_relative_difference_exceeds_1e-4')
        if not math.isfinite(max_logit_diff):
            flags.append('nonfinite_logit_difference')
        elif max_logit_diff > 0:
            flags.append('logit_replay_not_bitwise_equal')
        def trace_value(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if isinstance(value, dict):
                return {key: trace_value(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [trace_value(item) for item in value]
            return value

        result = {
            'batch_index': index, 'original_scalars': original_scalars,
            'pre_sampling_trace': trace_value(batch.get('_delivery_pre_sampling')),
            'matched_teacher_reports': [json.loads(value) for value in batch.get('_matched_teacher_report', [])],
            'original_seg_loss': original_loss, 'audit_seg_loss': replay_loss,
            'max_loss_difference': loss_diff, 'relative_loss_difference': relative_diff,
            'loss_relative_tolerance': 1e-4,
            'loss_agrees': math.isfinite(relative_diff) and relative_diff <= 1e-4,
            'max_logit_difference': max_logit_diff,
            'target_replay_equal': targets_equal, 'pseudo_mask_replay_equal': pseudo_equal,
            'anomaly_flags': flags, 'delivery': summary,
            'RAR_off_same_logits': {
                'scope': 'fixed_predictions_loss_reweighting_only_not_retrained_student',
                'CSR_online_suppression_preserved': True,
                'seg_loss': float(no_rar_loss.detach().item()),
                'delivery': no_rar_summary,
            },
            'weighted_ce_is_gradient_fraction': False,
            'optimizer_updates': 0,
        }
    finally:
        if handle is not None:
            handle.remove()
        trainer.target_calibrate = original_calibrate
        trainer.comm_info.pop('model_output_dict', None)
        trainer.comm_info.pop('input_dict', None)
        trainer.model.zero_grad(set_to_none=True)
        trainer.model.load_state_dict(saved_model, strict=True)
        restore_rng(saved_rng, torch, np)
        trainer._dt_micro_count = 0

    checks = {
        'model_state_identical': same_state(saved_model, trainer.model.state_dict(), torch, np),
        'optimizer_state_identical': same_state(saved_optimizer, trainer.optimizer.state_dict(), torch, np),
        'scheduler_state_identical': same_state(saved_scheduler, trainer.scheduler.state_dict(), torch, np),
        'scaler_state_identical': same_state(saved_scaler,
            trainer.scaler.state_dict() if trainer.scaler is not None else None, torch, np),
        'all_parameter_grads_cleared': all(p.grad is None for p in trainer.model.parameters()),
        'micro_count_reset': trainer._dt_micro_count == 0,
        'no_step_attempts': all(value == 0 for value in counters.values()),
    }
    result['zero_update_checks'] = checks
    if not all(checks.values()):
        raise RuntimeError('zero-update state verification failed: {}'.format(checks))
    bad = []
    result = json_finite(result, bad=bad)
    if bad:
        result['anomaly_flags'].append('nonfinite_values_replaced_with_null')
        result['nonfinite_json_paths'] = bad
    return result


def evaluate_entry_smoke(trainer, run_dir, state, torch, np):
    """Run the unmodified tester on one predefined scene for runtime validation."""
    from pointcept.engines.test import TESTERS
    state.update('evaluation_smoke')
    cfg = copy.deepcopy(trainer.cfg)
    folder = run_dir / 'evaluation_smoke'
    folder.mkdir(exist_ok=False)
    cfg.save_path = str(folder)
    cfg.resume = False
    saved = model_snapshot(trainer.model)
    flags = [(module, module.training) for module in trainer.model.modules()]
    rng = snapshot_rng(torch, np)
    try:
        tester = TESTERS.build(dict(type=cfg.test.type, cfg=cfg, model=trainer.model))
        dataset = tester.test_loader.dataset
        population = len(dataset)
        if population < 1 or not hasattr(dataset, 'data_list'):
            raise RuntimeError('original tester has no enumerable scene inventory')
        first = sorted(list(dataset.data_list), key=str)[0]
        dataset.data_list = [first]
        dataset.loop = 1
        if len(dataset) != 1:
            raise RuntimeError('test-entry smoke must evaluate exactly one predefined scene')
        result = tester.test()
        finite = (result is not None and len(result) == 18 and
                  all(math.isfinite(float(value)) for value in result[:15]))
        if not finite:
            raise RuntimeError('original tester did not return the expected finite metric tuple')
    finally:
        trainer.model.load_state_dict(saved, strict=True)
        for module, mode in flags:
            module.training = mode
        restore_rng(rng, torch, np)
    unchanged = same_state(saved, trainer.model.state_dict(), torch, np)
    if not unchanged:
        raise RuntimeError('single-scene evaluator changed persistent model state')
    write_json(folder / 'verification.json', {
        'scope': 'one_predefined_scene_runtime_smoke_at_initialization',
        'tester': cfg.test.type, 'full_scene_population': population,
        'selected_scene': str(first), 'scenes_evaluated': 1,
        'expected_tuple_length': 18, 'core_metrics_finite': finite,
        'model_state_restored': unchanged,
        'official_validation_used_for_runtime_smoke': True,
        'hyperparameters_selected': False, 'benchmark_score_eligible': False,
    })


def run_diagnostic(args, run_dir, state):
    reservation = check_reservation(args.gpu, args.reservation_id)
    cfg_dict, metadata = load_original_config(args.dataset, args.shot, run_dir)
    if args.method == 'baseline_hop3d_control':
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from prepare_seed_controls import make_baseline
        cfg_dict = make_baseline(cfg_dict, args.dataset)
        metadata['config_overrides'].append('reconstructed native-dataset unweighted HOP3D control')
    if args.csr_off_bank is not None:
        if args.method != 'original_dual_teacher':
            raise RuntimeError('CSR-off input is only valid for the consensus-anchor factorial')
        bank = args.csr_off_bank.resolve(strict=True)
        allowed = (ROOT / 'supplement_v60/banks').resolve()
        if allowed not in bank.parents:
            raise RuntimeError('counterfactual bank must stay in the supplement namespace')
        manifest_path = bank / 'manifest.json'
        counterfactual = json.loads(manifest_path.read_bytes())
        description = counterfactual.get('supplement', {})
        if (description.get('class_gate_enabled') is not False or
                description.get('original_all_labels_exact') is not True or
                description.get('parent_manifest_sha256') != metadata['files']['teacher_manifest']['sha256']):
            raise RuntimeError('counterfactual bank lacks verified original lineage')
        cfg_dict['data']['train']['dual_teacher_target_dir'] = str(bank)
        cfg_dict['data']['train']['dual_teacher_manifest'] = str(manifest_path)
        cfg_dict['noise_class_ids'] = []
        cfg_dict['noise_weight'] = 1.0
        metadata['files']['counterfactual_teacher_manifest'] = file_fingerprint(manifest_path)
        metadata['config_overrides'].append('CSR class gate and online noisy-class suppression disabled')
    if args.rar_off:
        cfg_dict['anchor_w_alpha'] = 0.0
        cfg_dict['class_weight'] = None
        metadata['config_overrides'].append('RAR confidence and scarcity weights disabled')
    if args.matched_teacher_mode is not None:
        if args.dataset != 'sc200' or args.method != 'original_dual_teacher' or args.csr_off_bank is not None:
            raise RuntimeError('matched-teacher input is a separate ScanNet200 controlled study')
        train = cfg_dict['data']['train']
        for key in list(train):
            if key.startswith('dual_teacher_'):
                del train[key]
        train['type'] = 'ScanNet200Dataset_MatchedTeacherControl'
        train['mode'] = args.matched_teacher_mode
        cfg_dict['custom_imports']['imports'].append('matched_teacher_dataset')
        cfg_dict['anchor_w_alpha'] = 0.0
        cfg_dict['class_weight'] = None
        cfg_dict['noise_class_ids'] = []
        cfg_dict['noise_weight'] = 1.0
        metadata['matched_teacher_mode'] = args.matched_teacher_mode
        metadata['files']['matched_teacher_dataset'] = file_fingerprint(Path(__file__).with_name('matched_teacher_dataset.py'))
        metadata['files']['matched_teacher_selection'] = file_fingerprint(Path(__file__).with_name('matched_teacher_selection.py'))
        metadata['config_overrides'].append('E1 common post-transform pool and equal injected class/scene quotas; unified anchor weights')
    metadata['method'] = args.method
    metadata['CSR_class_gate_enabled'] = args.csr_off_bank is None and args.method == 'original_dual_teacher' and args.matched_teacher_mode is None
    metadata['RAR_enabled'] = not args.rar_off and args.method == 'original_dual_teacher' and args.matched_teacher_mode is None
    metadata['actual_train_transform_sha256'] = canonical_hash(cfg_dict['data']['train']['transform'])
    metadata['reservation'] = reservation
    write_json(run_dir / 'metadata.json', metadata)

    # The VLM uses repo-relative YAML paths. These are the original imports and
    # registration name; importing the extension under a second name conflicts.
    os.chdir(str(REPO))
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for path in (REPO / 'dual_teacher_v4', REPO / 'pointcept/models/PLA', REPO,
                 Path(__file__).resolve().parent):
        sys.path.insert(0, str(path))
    import numpy as np
    import torch
    from pointcept.utils.config import Config
    from pointcept.utils.misc import import_modules_from_strings
    from pointcept.engines.defaults import default_setup
    from pointcept.engines.train import TRAINERS
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.utils.events import EventStorage
    import pointcept
    import delivery_metrics

    if Path(pointcept.__file__).resolve() != (REPO / 'pointcept/__init__.py').resolve():
        raise RuntimeError('Pointcept imported from an unexpected location')
    if Path(delivery_metrics.__file__).resolve() != Path(__file__).resolve().with_name('delivery_metrics.py'):
        raise RuntimeError('delivery_metrics imported from an unexpected location')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one CUDA device must be visible')
    cfg = Config(cfg_dict)
    import_modules_from_strings(**cfg.custom_imports)
    extension = sys.modules['dual_teacher_v4.hop3d_extensions']
    if Path(extension.__file__).resolve() != EXTENSION.resolve():
        raise RuntimeError('original dual-teacher extension imported from an unexpected location')
    if (args.dataset == 'scpp' and Path(extension._cs.__file__).resolve() !=
            Path(metadata['files']['class_space']['path']).resolve()):
        raise RuntimeError('ScanNet++ class space imported from an unexpected location')
    cfg = default_setup(cfg)
    if cfg.num_worker_per_gpu != cfg.num_worker or cfg.batch_size_per_gpu != 2:
        raise RuntimeError('unexpected worker or microbatch settings after default_setup')
    metadata['runtime'] = {'python': sys.version, 'torch': torch.__version__,
                           'numpy': np.__version__, 'torch_cuda': torch.version.cuda,
                           'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                           'default_setup_global_seed': cfg.seed * cfg.num_worker_per_gpu,
                           'pointcept_path': str(Path(pointcept.__file__).resolve()),
                           'extension_path': str(Path(extension.__file__).resolve())}
    write_json(run_dir / 'metadata.json', metadata)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    try:
        state.update('support_prototypes')
        trainer.regis_str = 'regis2'
        support_cfg = cfg.data.regis2
        support = build_dataset(support_cfg)
        support_loader = torch.utils.data.DataLoader(
            support, batch_size=1, shuffle=False, num_workers=cfg.num_worker_per_gpu,
            pin_memory=True, sampler=None, collate_fn=collate_fn)
        trainer.vlm_novel_proto = trainer.extract_3d_vlm_proto(support_loader)
        cfg.data.train.k_shot = cfg.k_shot
        cfg.data.train.seed = support_cfg.seed
        cfg.data.train.nb_mix_blks = cfg.nb_mix_blks
        trainer.train_loader = trainer.build_train_loader()
        from delivery_stage_trace import DeliveryStageDataset
        if args.dataset == 'sc200':
            from pointcept.datasets.scannet import ScanNet200Dataset_REGISTrain as ParentDataset
        else:
            from pointcept.datasets.scannetpp import ScanNetPPDataset_REGISTrain as ParentDataset
        old_loader = trainer.train_loader
        if args.method == 'original_dual_teacher' and args.matched_teacher_mode is None:
            loader_kwargs = dict(
                dataset=DeliveryStageDataset(old_loader.dataset, ParentDataset.get_data),
                batch_size=old_loader.batch_size, sampler=old_loader.sampler,
                num_workers=old_loader.num_workers, collate_fn=old_loader.collate_fn,
                pin_memory=old_loader.pin_memory, drop_last=old_loader.drop_last,
                timeout=old_loader.timeout, worker_init_fn=old_loader.worker_init_fn,
                generator=old_loader.generator, persistent_workers=old_loader.persistent_workers)
            if old_loader.num_workers:
                loader_kwargs.update(prefetch_factor=old_loader.prefetch_factor,
                                     multiprocessing_context=old_loader.multiprocessing_context)
            trainer.train_loader = torch.utils.data.DataLoader(**loader_kwargs)
            metadata['runtime']['stage_observer'] = file_fingerprint(
                Path(__file__).resolve().with_name('delivery_stage_trace.py'))
        metadata['runtime']['train_dataset_size'] = len(trainer.train_loader.dataset)
        metadata['runtime']['train_loader_batches'] = len(trainer.train_loader)
        metadata['runtime']['support_dataset_size'] = len(support)
        metadata['runtime']['train_scene_list_sha256'] = canonical_hash(
            sorted(str(p) for p in trainer.train_loader.dataset.data_list))
        write_json(run_dir / 'metadata.json', metadata)
        counters = {'optimizer_step_attempts': 0, 'scheduler_step_attempts': 0,
                    'scaler_step_attempts': 0, 'scaler_update_attempts': 0}
        with EventStorage() as trainer.storage:
            trainer.before_train()
            trainer.epoch = 0
            trainer.model.train()
            trainer.data_iterator = enumerate(trainer.train_loader)
            trainer.before_epoch()
            baseline_model = model_snapshot(trainer.model)
            baseline_optimizer = copy.deepcopy(trainer.optimizer.state_dict())
            baseline_scheduler = copy.deepcopy(trainer.scheduler.state_dict())
            baseline_scaler = copy.deepcopy(trainer.scaler.state_dict()) if trainer.scaler is not None else None
            with prohibit_updates(trainer, counters):
                for expected_index in range(args.batches):
                    state.update('loading_batch')
                    index, batch = next(trainer.data_iterator)
                    if index != expected_index:
                        raise RuntimeError('unexpected training batch index')
                    state.update('auditing', current_batch=index)
                    result = audit_batch(trainer, batch, index, torch, np,
                                         delivery_metrics.summarize_delivery, counters)
                    write_json(run_dir / 'batch_{:02d}.json'.format(index + 1), result)
                    state.update('auditing', batches_done=index + 1, current_batch=index)
            final_checks = {
                'model_state_identical': same_state(baseline_model, trainer.model.state_dict(), torch, np),
                'optimizer_state_identical': same_state(baseline_optimizer, trainer.optimizer.state_dict(), torch, np),
                'scheduler_state_identical': same_state(baseline_scheduler, trainer.scheduler.state_dict(), torch, np),
                'scaler_state_identical': same_state(baseline_scaler,
                    trainer.scaler.state_dict() if trainer.scaler is not None else None, torch, np),
                'all_parameter_grads_cleared': all(p.grad is None for p in trainer.model.parameters()),
                'micro_count_reset': trainer._dt_micro_count == 0,
                'no_step_attempts': all(value == 0 for value in counters.values()),
            }
            if not all(final_checks.values()):
                raise RuntimeError('final zero-update state verification failed: {}'.format(final_checks))
            write_json(run_dir / 'verification.json', {'checks': final_checks,
                       'step_attempts': counters, 'optimizer_updates': 0})
        if args.eval_smoke:
            torch.cuda.empty_cache()
            evaluate_entry_smoke(trainer, run_dir, state, torch, np)
        state.update('completed', finished_at=now_text())
    finally:
        if getattr(trainer, 'writer', None) is not None:
            trainer.writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Original PDCAT v60 zero-update delivery audit')
    parser.add_argument('--dataset', choices=('sc200', 'scpp'), default='sc200')
    parser.add_argument('--shot', type=int, choices=(1, 5), required=True)
    parser.add_argument('--gpu', type=int, choices=sorted(RESERVATION_GPUS.values()), required=True)
    parser.add_argument('--reservation-id', type=int, choices=sorted(RESERVATION_GPUS), required=True)
    parser.add_argument('--batches', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--method', choices=('original_dual_teacher', 'baseline_hop3d_control'),
                        default='original_dual_teacher')
    parser.add_argument('--matched-teacher-mode', choices=('semantic', 'instance', 'consensus', 'no_offline_anchors'))
    parser.add_argument('--csr-off-bank', type=Path)
    parser.add_argument('--rar-off', action='store_true')
    parser.add_argument('--eval-smoke', action='store_true')
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args(argv)
    if RESERVATION_GPUS[args.reservation_id] != args.gpu:
        parser.error('--gpu does not match --reservation-id')
    if args.reservation_id == 36 and args.matched_teacher_mode is None:
        parser.error('reservation 36 is reserved for the matched-teacher diagnostic after training')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run_name):
        parser.error('--run-name must be a safe ASCII name, at most 64 characters')
    run_dir = RUNS_ROOT / 'delivery_{}_k{}_r2_{}'.format(args.dataset, args.shot, args.run_name)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    state = State(run_dir, args)
    try:
        with (run_dir / 'runtime.log').open('x', encoding='utf-8', buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                run_diagnostic(args, run_dir, state)
    except BaseException as exc:
        error = traceback.format_exc()
        with (run_dir / 'traceback.txt').open('x', encoding='utf-8') as stream:
            stream.write(error)
        state.update('failed', finished_at=now_text(), error_type=type(exc).__name__,
                     error=str(exc), traceback_file=str(run_dir / 'traceback.txt'))
        print('Diagnostic failed; see {}'.format(run_dir), file=sys.stderr)
        return 1
    print('Diagnostic completed; see {}'.format(run_dir))
    return 0


if __name__ == '__main__':
    sys.exit(main())
