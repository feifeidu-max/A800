#!/usr/bin/env python3
"""E4 fixed-support controller; importing this module requires only the stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

sys.dont_write_bytecode = True
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN))  # Also required under python -I.
from prepare_seed_controls import DATA_ROOTS, make_baseline, source_contract
from run_delivery_snapshot import canonical_hash, map_data_roots, parse_config

ROOT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')
TZ = timezone(timedelta(hours=8))
EARLIEST = datetime(2026, 11, 29, tzinfo=TZ)
METHODS = ('baseline_hop3d_control', 'original_dual_teacher')
RESOURCES = {'baseline_hop3d_control': (5, 35), 'original_dual_teacher': (7, 36)}
RECOVERY_RESOURCE = (6, 57)
RESERVATION_IDS = dict((*RESOURCES.values(), RECOVERY_RESOURCE))
RECOVERY_EPOCH = 54
RECOVERY_HOURS = 16
RECOVERY_SHA256 = 'dc2177164d5370b5ab9585ff36cbf744733022afaa684e783b873f6ae899895c'
INPUT_NAMES = frozenset(('source_config', 'source_manifest', 'runtime_extension',
    'pointcept_trainer', 'pointcept_dataset', 'pointcept_transforms', 'checkpoint_hook',
    'evaluation_hook', 'class_space_module', 'phase1_checkpoint', 'phase1_gradient_basis',
    'vlm_checkpoint', 'clip_checkpoint', 'teacher_bank_manifest',
    'constructor_support_5shot_seed10', 'regis2_support'))
TRAIN = re.compile(r'Train:\s*\[\s*(\d+)\s*/\s*(\d+)\s*\]\s*\[\s*(\d+)\s*/\s*(\d+)\s*\]', re.I)
LOSS = re.compile(r'\bloss\s*[:=]?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', re.I)
NUMBER = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'
FINAL_EVAL = re.compile(r'Eval result:\s*Final mIoU:\s*(' + NUMBER +
                        r'),\s*BASE_IoU:\s*(' + NUMBER + r'),\s*NOVEL_IoU:\s*(' + NUMBER +
                        r'),\s*HM_IoU:\s*(' + NUMBER + r')')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(TZ)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(entry):
    require(isinstance(entry, dict) and isinstance(entry.get('path'), str), 'invalid fingerprint')
    path = Path(entry['path'])
    require(path.is_absolute() and path.is_file(), 'fingerprint file missing or not absolute')
    require(type(entry.get('bytes')) is int and path.stat().st_size == entry['bytes'], 'fingerprint size mismatch: ' + str(path))
    require(re.fullmatch(r'[0-9a-f]{64}', str(entry.get('sha256', ''))) is not None
            and digest(path) == entry['sha256'], 'fingerprint SHA256 mismatch: ' + str(path))


def contained(path, directory):
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def load_contract(protocol_path, gate_path):
    """Verify the immutable protocol, external gate, all inputs and original config."""
    supplement = (ROOT / 'supplement_v60').resolve()
    require(protocol_path.is_absolute() and gate_path.is_absolute(), 'protocol and gate must be absolute paths')
    protocol_path, gate_path = protocol_path.resolve(strict=True), gate_path.resolve(strict=True)
    require(contained(protocol_path, supplement / 'configs') and protocol_path.name == 'protocol.json', 'protocol outside configs')
    require(gate_path.parent == protocol_path.parent or contained(gate_path, supplement / 'gates'), 'gate outside allowed directories')
    p = json.loads(protocol_path.read_text(encoding='utf-8'))
    g = json.loads(gate_path.read_text(encoding='utf-8'))
    require(p.get('schema') == 'pdcat_v60_fixed_support_seed_controls_v1', 'invalid protocol schema')
    require(all(p.get(k) is False for k in ('ready', 'training_started', 'inference_changed', 'main_result_replaced'))
            and p.get('execution_gate', {}).get('status') == 'blocked', 'immutable preparation flags changed')
    require(p.get('setting') == 'sc200_k5_r2' and p.get('dataset') == 'sc200' and p.get('shot') == 5
            and p.get('training_seed') == 20261127 and p.get('method') in METHODS
            and p.get('annotation_scope') == 'original dataset protocol; not strict-K'
            and p.get('teacher_bank', {}).get('used_by_this_method') is (p.get('method') == 'original_dual_teacher'),
            'not the preregistered E4 pair')
    expected_dir = supplement / 'configs/seed_controls_v1/sc200_k5_r2' / p['method'] / 'seed_20261127'
    require(protocol_path.parent == expected_dir, 'unexpected protocol location')
    config_path = protocol_path.parent / 'config.py'
    require(config_path.is_file() and config_path.resolve() == config_path
            and p.get('config_file') == str(config_path), 'unexpected config location')
    binding = {'protocol_sha256': digest(protocol_path), 'config_sha256': digest(config_path), 'gate_sha256': digest(gate_path)}
    require(g.get('schema') == 'pdcat_v60_execution_gate_v1' and g.get('ready') is True
            and g.get('authorized_experiment') == 'E4_fixed_support_seed_controls', 'execution gate not authorized')
    require(g.get('protocol_sha256') == binding['protocol_sha256'] and g.get('config_sha256') == binding['config_sha256']
            and p.get('config_sha256') == binding['config_sha256'], 'protocol/config hash mismatch')
    inputs = p.get('inputs')
    require(isinstance(inputs, dict) and set(inputs) == INPUT_NAMES and g.get('inputs') == inputs, 'gate input fingerprints differ')
    for entry in inputs.values():
        fingerprint(entry)
    evidence = g.get('evidence')
    require(isinstance(evidence, dict) and {'p0_real_loss', 'eval_1scene'} <= set(evidence), 'required evidence missing')
    for name, item in evidence.items():
        require(isinstance(item, dict) and item.get('passed') is True
                and isinstance(item.get('files'), list) and bool(item['files']), 'missing passed evidence: ' + name)
        for entry in item['files']:
            fingerprint(entry)
    require(Path(inputs['source_config']['path']) == ROOT / 'repo/ext_train/original_configs/sc200_k5_r2.py'
            and p.get('source_config_sha256') == inputs['source_config']['sha256'], 'unexpected original source')
    original = parse_config(Path(inputs['source_config']['path']).read_text(encoding='utf-8'))
    source_contract(original, 'sc200', 5)
    require(original.get('evaluate') is False and original.get('test_only') is False, 'original evaluation flags changed')
    expected = original if p['method'] == 'original_dual_teacher' else make_baseline(original, 'sc200')
    map_data_roots(expected, expected['data_root'], DATA_ROOTS['sc200'])
    expected['backbone_weight'] = str(ROOT / 'assets/phase1_sc200/model_best.pth')
    expected['vlm_3d_weight'] = str(ROOT / 'repo/pretrain_weights/sparseunet32_636.pth')
    expected['seed'] = 20261127
    expected['save_path'] = str(supplement / 'runs/seed_controls_v1/sc200_k5_r2' / p['method'] / 'seed_20261127')
    cfg = parse_config(config_path.read_text(encoding='utf-8'))
    require(cfg == expected and p.get('save_path') == cfg['save_path'], 'config differs from the original fixed-support contract')
    require(cfg['epoch'] == cfg['eval_epoch'] == 80 and cfg['batch_size'] == 2
            and cfg['dual_teacher_accum_steps'] == 4 and cfg['evaluate'] is False, 'unexpected training settings')
    training = p.get('training', {})
    require(training.get('epoch') == training.get('eval_epoch') == 80 and training.get('batch_size') == 2
            and training.get('accumulation_steps') == 4 and training.get('trainer') == cfg['train']['type']
            and training.get('num_worker') == cfg['num_worker'], 'protocol training settings differ')
    support = p.get('fixed_support', {})
    require(support.get('registration') == 'regis2' and support.get('shot') == 5 and support.get('seed') == 20
            and support.get('target_file') == inputs['regis2_support']
            and support.get('target_shot_injected_into_train_constructor') is False, 'protocol support differs')
    require(p.get('original_evaluation', {}).get('evaluate') is False
            and canonical_hash(p.get('original_evaluation', {}).get('hooks')) == canonical_hash(cfg['hooks'])
            and p.get('checkpoint_rule', {}).get('test_last') is True, 'original evaluation contract differs')
    require(p.get('paired_core_hashes_equal') is True and p.get('core_hashes') == {
        key: canonical_hash(cfg[key]) for key in ('model', 'optimizer', 'scheduler', 'param_dicts')}, 'core hashes mismatch')
    runtime = p.get('runtime_requirements', {})
    declared = runtime.get('pythonpath_prepend_in_order', [])
    require(isinstance(declared, list) and len(declared) == 4, 'missing runtime import paths')
    prefix = Path(declared[0]).resolve()
    allowed_prefixes = {OWN.resolve(), (supplement / 'runtime_v3').resolve()}
    paths = [str(prefix), str(ROOT / 'repo'), str(ROOT / 'repo/pointcept/models/PLA'), str(ROOT / 'repo/dual_teacher_v4')]
    require(prefix in allowed_prefixes and runtime.get('working_directory') == str(ROOT / 'repo')
            and runtime.get('DUAL_TEACHER_CLASS_SPACE') == 'gfs_class_space_v4'
            and declared == paths, 'unexpected runtime paths')
    return p, cfg, binding


def execution_options(args, protocol, cfg):
    save = Path(cfg['save_path'])
    if not getattr(args, 'resume_epoch54', False):
        require(args.expected_hours == 36, 'fresh training requires the original 36-hour admission budget')
        require(not os.path.lexists(save), 'run directory already exists')
        return []
    require(protocol['method'] == 'original_dual_teacher' and args.expected_hours == RECOVERY_HOURS,
            'epoch-54 recovery is restricted to the interrupted original dual-teacher run')
    recovery = ROOT / 'supplement_v60/recovery/sc200_k5_r2_original_dual_teacher_seed_20261127_epoch54'
    checkpoint = recovery / 'regis2_model_epoch54.pth'
    last = save / 'model/regis2_model_last.pth'
    basis = recovery / 'gradient_basis.pth'
    require(checkpoint.is_file() and checkpoint.resolve() == checkpoint and digest(checkpoint) == RECOVERY_SHA256,
            'verified recovery checkpoint missing or changed')
    require(last.is_file() and last.resolve() == last and digest(last) == RECOVERY_SHA256,
            'original run already advanced or checkpoint changed')
    require(basis.is_file() and digest(basis) == protocol['inputs']['phase1_gradient_basis']['sha256'],
            'recovery gradient basis does not match the original run')
    return ['--options', 'resume=True', 'weight=' + str(checkpoint)]


def book(command):
    proc = subprocess.run([str(Path.home() / '.local/bin/gpu-book'), command], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, timeout=15, check=False)
    if proc.returncode:
        raise RuntimeError('gpu-book ' + command + ' failed')
    payload = json.loads(proc.stdout)
    if not isinstance(payload, dict) or payload.get('ok') is not True:
        raise RuntimeError('gpu-book ' + command + ' returned an error')
    return payload


def book_time(value):
    dt = datetime.fromisoformat(value)
    return dt.replace(tzinfo=TZ) if dt.tzinfo is None else dt.astimezone(TZ)


def resource_binding(method, gpu, reservation_id, resume=False):
    expected = RESOURCES.get(method)
    if resume:
        expected = RECOVERY_RESOURCE if method == 'original_dual_teacher' else None
    require(expected == (gpu, reservation_id), 'unexpected method/GPU/reservation binding')


def lease(payload, gpu, current):
    require(gpu in RESERVATION_IDS, 'GPU outside the current reservations')
    reservation_id = RESERVATION_IDS[gpu]
    rows = payload.get('reservations')
    require(isinstance(rows, list), 'invalid reservations response')
    matches = [r for r in rows if r.get('id') == reservation_id]
    require(len(matches) == 1, 'reservation {} missing or ambiguous'.format(reservation_id))
    row = matches[0]
    require(row.get('user') == 'duqifei' and row.get('status') in ('pending', 'active', 'approved', 'confirmed')
            and row.get('gpus') == [gpu], 'reservation cancelled, reassigned or invalid')
    start, end = book_time(row['start']), book_time(row['end'])
    require(start >= EARLIEST and start < end and current < end, 'reservation start/end invalid or expired')
    return start, end


def gpu_available(payload, gpu):
    cards = payload.get('gpus')
    if payload.get('stale') is not False or not isinstance(cards, list):
        return False
    cards = [card for card in cards if card.get('gpu') == gpu]
    return len(cards) == 1 and type(cards[0].get('process_count')) is int and cards[0]['process_count'] == 0 and cards[0].get('available') is True


def progress(path, started, current, restored_epochs=0):
    result = dict(epoch=None, total_epochs=80, iter=None, iters_per_epoch=None, last_loss=None, eta_seconds=None)
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        lines = stream.read().decode('utf-8', errors='replace').splitlines()
    for line in lines:
        match = TRAIN.search(line)
        if match:
            epoch, total, step, steps = map(int, match.groups())
            if total != 80 or not (restored_epochs < epoch <= total and 1 <= step <= steps):
                continue
            loss = LOSS.search(line[match.end():])
            done = (epoch - 1) * steps + step
            session_steps = done - restored_epochs * steps
            eta = (max(0, (current - started).total_seconds()) * (total * steps - done) / session_steps
                   if session_steps >= steps else None)
            result.update(epoch=epoch, total_epochs=total, iter=step, iters_per_epoch=steps,
                          last_loss=float(loss.group(1)) if loss else None,
                          eta_seconds=round(eta) if eta is not None else None)
    return result


def recovery_started(log, options):
    checkpoint = Path(options[-1].split('=', 1)[1])
    with log.open('rb') as stream:
        initial = stream.read(1024 * 1024).decode('utf-8', errors='replace')
    first_step = TRAIN.search(initial)
    return ('Loading gradient basis (OGD-GTL): ' + str(checkpoint.with_name('gradient_basis.pth')) in initial
            and 'Missing keys: []' in initial
            and 'RESUME: model/optimizer/scheduler/scaler restored; start_epoch=54' in initial
            and bool(first_step) and tuple(map(int, first_step.groups())) == (55, 80, 1, 600))


def completed(log, save_path):
    last, final_after = None, False
    with log.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            match = TRAIN.search(line)
            if match:
                last, final_after = tuple(map(int, match.groups())), False
            evaluation = FINAL_EVAL.search(line)
            if evaluation and all(0 <= float(value) <= 1 for value in evaluation.groups()):
                final_after = True
    return bool(last and last[0:2] == (80, 80) and last[2] == last[3] and last[3] > 0
                and final_after and (save_path / 'model/regis2_model_last.pth').is_file())


def write_state(directory, state, status, **values):
    state.update(values, status=status, updated_at=now().isoformat())
    tmp = directory / 'state.json.tmp'
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(str(tmp), str(directory / 'state.json'))


def wait_next(cycle_start, last_end):
    delay = max(0, 60 - (time.monotonic() - cycle_start))
    if last_end is not None:
        delay = min(delay, max(0, (last_end - now()).total_seconds() - 300))
    time.sleep(delay)


def stop_child(child):
    """Keep the leader unreaped until the whole private group gets its grace period."""
    if child is None or child.returncode is not None:
        return
    ignored = {}
    try:
        if os.getpgid(child.pid) != child.pid or os.getsid(child.pid) != child.pid:
            raise RuntimeError('child is no longer leader of its private session')
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            ignored[sig] = signal.signal(sig, signal.SIG_IGN)
        os.killpg(child.pid, signal.SIGTERM)
        # Do not wait()/poll() here: an unreaped leader prevents PID/group reuse,
        # including when it exits before its own data-loader descendants.
        time.sleep(90)
        if os.getpgid(child.pid) == child.pid and os.getsid(child.pid) == child.pid:
            os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        for sig, previous in ignored.items():
            signal.signal(sig, previous)
    child.wait()


def worker(args, directory):
    token = os.environ.pop('PDCAT_LAUNCH_TOKEN', '')
    token_file = directory / 'launch_token.sha256'
    require(bool(token) and token_file.is_file() and secrets.compare_digest(
        hashlib.sha256(token.encode()).hexdigest(), token_file.read_text(encoding='ascii').strip()), 'invalid worker token')
    require(int((directory / 'pidfile').read_text(encoding='ascii')) == os.getppid(), 'worker parent mismatch')
    token_file.unlink()  # Single use, before any training import.
    state = json.loads((directory / 'state.json').read_text(encoding='utf-8'))
    p, cfg, binding = load_contract(args.protocol, args.gate)
    resource_binding(p['method'], args.gpu, args.reservation_id, resume=getattr(args, 'resume_epoch54', False))
    options = execution_options(args, p, cfg)
    require(state['binding'] == binding and state['gpu'] == args.gpu
            and state['reservation_id'] == args.reservation_id
            and state.get('resumed_from_epoch', 0) == (RECOVERY_EPOCH if options else 0), 'worker binding changed')
    reservation = book('mine')
    current = now()
    start, end = lease(reservation, args.gpu, current)
    require(start <= current and end - current >= timedelta(hours=args.expected_hours, minutes=30), 'lease too short or not started')
    require(gpu_available(book('gpus'), args.gpu), 'GPU is no longer available')
    reservation = book('mine')
    current = now()
    start, end = lease(reservation, args.gpu, current)
    require(start <= current and end - current >= timedelta(hours=args.expected_hours, minutes=30), 'lease changed before launch')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu),
                      PDCAT_CLIP_CACHE=str(ROOT / 'assets/clip'), DUAL_TEACHER_CLASS_SPACE='gfs_class_space_v4',
                      PYTHONDONTWRITEBYTECODE='1')
    os.chdir(str(ROOT / 'repo'))
    sys.path[:0] = p['runtime_requirements']['pythonpath_prepend_in_order']
    sys.argv = [str(ROOT / 'repo/tools/train.py'), '--config-file', p['config_file'], '--num-gpus', '1'] + options
    runpy.run_path(sys.argv[0], run_name='__main__')


def controller(args):
    p, cfg, binding = load_contract(args.protocol, args.gate)
    resource_binding(p['method'], args.gpu, args.reservation_id, resume=getattr(args, 'resume_epoch54', False))
    save = Path(cfg['save_path'])
    options = execution_options(args, p, cfg)
    restored_epochs = RECOVERY_EPOCH if options else 0
    directory = ROOT / 'supplement_v60/control' / (p['setting'] + '_' + p['method'] + '_seed_20261127')
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'pidfile').write_text(str(os.getpid()) + '\n', encoding='ascii')
    log = directory / 'runtime.log'
    log.touch(exist_ok=False)
    state = dict(schema='pdcat_v60_seed_control_state_v1', pid=os.getpid(), child_pid=None, gpu=args.gpu, reservation_id=args.reservation_id,
                 reservation_is_gpu_occupation=False, method=p['method'], setting=p['setting'], seed=20261127,
                 lease_start=None, lease_end=None, log=str(log), started_at=now().isoformat(), binding=binding,
                 training_progress=dict(epoch=None, total_epochs=80, iter=None, iters_per_epoch=None, last_loss=None, eta_seconds=None),
                 eta_scope='training_iterations_only', extension_needed=False)
    if options:
        state.update(resumed_from_epoch=restored_epochs, recovery_checkpoint_sha256=RECOVERY_SHA256,
                     random_state_restored=False, recovery_verified=False)
    write_state(directory, state, 'initializing')
    child, failures, gpu_failures, last_end, started = None, 0, 0, None, None
    def interrupted(signum, frame):
        raise InterruptedError('controller received signal {}'.format(signum))
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        while True:
            cycle_start = time.monotonic()
            if child is not None and child.poll() is not None:
                if options and not state['recovery_verified']:
                    state['recovery_verified'] = recovery_started(log, options)
                verified = not child.returncode and completed(log, save) and (not options or state['recovery_verified'])
                status = 'failed' if child.returncode else ('completed' if verified else 'failed_verification')
                final_progress = progress(log, started, now(), restored_epochs)
                if final_progress['epoch'] is None:
                    final_progress = state['training_progress']
                write_state(directory, state, status, child_returncode=child.returncode,
                            training_progress=final_progress, finished_at=now().isoformat())
                print('训练结束：{}'.format(status), flush=True)
                return 0 if status == 'completed' else 1
            try:
                start, end = lease(book('mine'), args.gpu, now())
                failures = 0
            except (subprocess.SubprocessError, OSError, json.JSONDecodeError, RuntimeError) as exc:
                failures += 1
                if child is not None and last_end is not None and now() >= last_end - timedelta(minutes=5):
                    stop_child(child)
                    write_state(directory, state, 'needs_attention', reason='reservation_deadline', error=str(exc))
                    return 2
                if failures >= 3:
                    stop_child(child)
                    write_state(directory, state, 'needs_attention', reason='reservation_service_failed', error=str(exc))
                    return 2
                print('预约服务暂不可用，等待重试。', flush=True)
                wait_next(cycle_start, last_end)
                continue
            last_end = end
            current = now()
            state.update(lease_start=start.isoformat(), lease_end=end.isoformat())
            if child is not None:
                if current < start or current >= end - timedelta(minutes=5):
                    stop_child(child)
                    reason = 'reservation_changed' if current < start else 'reservation_deadline'
                    write_state(directory, state, 'needs_attention', reason=reason, finished_at=now().isoformat())
                    return 2
                prog = progress(log, started, current, restored_epochs)
                if prog['epoch'] is None:
                    prog = state['training_progress']
                elif options and not state['recovery_verified']:
                    require(recovery_started(log, options), 'native checkpoint/basis restoration not verified')
                    state['recovery_verified'] = True
                eta = prog['eta_seconds']
                write_state(directory, state, 'running', training_progress=prog,
                            extension_needed=eta is not None and current + timedelta(seconds=eta) > end - timedelta(minutes=30))
                print('训练进行中，预约有效。', flush=True)
            elif current < start:
                write_state(directory, state, 'waiting_for_reservation_start')
                print('等待预约开始。', flush=True)
            elif end - current < timedelta(hours=args.expected_hours, minutes=30):
                write_state(directory, state, 'needs_reservation_extension')
                print('预约剩余时间不足，需要延长。', flush=True)
                return 2
            else:
                try:
                    available = gpu_available(book('gpus'), args.gpu)
                    gpu_failures = 0
                except (subprocess.SubprocessError, OSError, json.JSONDecodeError, RuntimeError):
                    gpu_failures += 1
                    if gpu_failures >= 3:
                        write_state(directory, state, 'needs_attention', reason='gpu_service_failed')
                        return 2
                    available = False
                if not available:
                    write_state(directory, state, 'waiting_for_gpu')
                    print('等待空闲 GPU。', flush=True)
                else:
                    _, _, checked = load_contract(args.protocol, args.gate)
                    require(checked == binding and execution_options(args, p, cfg) == options,
                            'gate, protocol or run changed while waiting')
                    token = secrets.token_hex(32)
                    (directory / 'launch_token.sha256').write_text(hashlib.sha256(token.encode()).hexdigest(), encoding='ascii')
                    env = os.environ.copy()
                    env['PDCAT_LAUNCH_TOKEN'] = token
                    command = [sys.executable, '-I', '-u', str(Path(__file__).resolve()), '--execute-worker',
                               '--protocol', str(args.protocol), '--gate', str(args.gate), '--gpu', str(args.gpu),
                               '--reservation-id', str(args.reservation_id), '--expected-hours', str(args.expected_hours)]
                    if options:
                        command.append('--resume-epoch54')
                    started = now()
                    with log.open('ab', buffering=0) as output:
                        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                                 env=env, start_new_session=True)
                    write_state(directory, state, 'running', child_pid=child.pid, training_started_at=started.isoformat())
                    print('已启动预登记训练。', flush=True)
            wait_next(cycle_start, last_end)
    except BaseException as exc:
        stop_child(child)
        write_state(directory, state, 'needs_attention', error_type=type(exc).__name__, error=str(exc), finished_at=now().isoformat())
        print('控制器停止，详情见状态文件。', file=sys.stderr, flush=True)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=tuple(RESERVATION_IDS), required=True)
    parser.add_argument('--reservation-id', type=int, choices=tuple(RESERVATION_IDS.values()), required=True)
    parser.add_argument('--expected-hours', type=int, choices=(36, RECOVERY_HOURS), required=True)
    parser.add_argument('--resume-epoch54', action='store_true')
    parser.add_argument('--execute-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute_worker:
        p = json.loads(args.protocol.read_text(encoding='utf-8'))
        require(p.get('setting') == 'sc200_k5_r2' and p.get('method') in METHODS and p.get('training_seed') == 20261127, 'invalid worker identity')
        directory = ROOT / 'supplement_v60/control' / (p['setting'] + '_' + p['method'] + '_seed_20261127')
        worker(args, directory)
        return 0
    return controller(args)


if __name__ == '__main__':
    sys.exit(main())
