#!/usr/bin/env python3
"""Pure CPU tests for the E4 controller; all experiment files are temporary."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'supplement_v60' if (HERE / 'supplement_v60').is_dir() else HERE))
import run_seed_control as control
import prepare_seed_controls as prepare
import test_prepare_seed_controls as samples


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fp(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def row(start='2026-11-29 00:00', end='2026-12-01 00:00', **kwargs):
    value = {'id': 35, 'user': 'duqifei', 'status': 'confirmed', 'gpus': [5], 'start': start, 'end': end}
    value.update(kwargs)
    return {'ok': True, 'reservations': [value]}


def card(gpu=5, stale=False, count=0, available=True):
    return {'ok': True, 'stale': stale, 'gpus': [{'gpu': gpu, 'process_count': count, 'available': available}]}


class PortableCase(unittest.TestCase):
    def enterContext(self, manager):
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value


class Fixture(PortableCase):
    def setUp(self):
        self.f = samples.SeedControlTests('test_24_pairs_exact_changes_and_protocol')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        source = self.f.repo / 'ext_train/original_configs/sc200_k5_r2.py'
        self.f.originals['sc200_k5_r2']['evaluate'] = False
        source.write_text(prepare.config_text(self.f.originals['sc200_k5_r2']), encoding='utf-8')
        manifest_path = self.f.root / 'p0/original_configs_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['entries']['sc200_k5_r2']['sha256'] = sha(source)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        self.f.output = self.f.root / 'supplement_v60/configs/seed_controls_v1'
        self.f.prepare()
        self.enterContext(mock.patch.object(control, 'ROOT', self.f.root))
        self.enterContext(mock.patch.dict(control.DATA_ROOTS, self.f.data_roots))
        self.directory = self.f.output / 'sc200_k5_r2/baseline_hop3d_control/seed_20261127'
        self.protocol = self.directory / 'protocol.json'
        self.config = self.directory / 'config.py'
        self.gate = self.directory / 'execution_gate.json'
        self.evidence = self.f.base / 'cpu_test_evidence.txt'
        self.evidence.write_text('synthetic evidence only for this unit test', encoding='utf-8')
        self.make_gate()

    def make_gate(self):
        protocol = json.loads(self.protocol.read_text(encoding='utf-8'))
        gate = {'schema': 'pdcat_v60_execution_gate_v1', 'ready': True,
                'authorized_experiment': 'E4_fixed_support_seed_controls',
                'protocol_sha256': sha(self.protocol), 'config_sha256': sha(self.config),
                'inputs': protocol['inputs'],
                'evidence': {name: {'passed': True, 'files': [fp(self.evidence)]}
                             for name in ('p0_real_loss', 'eval_1scene')}}
        self.gate.write_text(json.dumps(gate), encoding='utf-8')
        return gate

    def test_generated_original_and_baseline_contracts(self):
        p, cfg, binding = control.load_contract(self.protocol, self.gate)
        self.assertEqual((p['method'], cfg['seed'], cfg['epoch']), ('baseline_hop3d_control', 20261127, 80))
        self.assertFalse(cfg['evaluate'])
        self.assertEqual(binding['protocol_sha256'], sha(self.protocol))
        self.directory = self.f.output / 'sc200_k5_r2/original_dual_teacher/seed_20261127'
        self.protocol, self.config, self.gate = (self.directory / name for name in ('protocol.json', 'config.py', 'execution_gate.json'))
        self.make_gate()
        p, cfg, _ = control.load_contract(self.protocol, self.gate)
        self.assertEqual(p['method'], 'original_dual_teacher')
        self.assertTrue(cfg['data']['train']['type'].endswith('DualTeacherAnchorTrain'))

    def test_gate_invalid_or_changes_binding(self):
        _, _, before = control.load_contract(self.protocol, self.gate)
        gate = json.loads(self.gate.read_text(encoding='utf-8'))
        gate['review_note'] = 'changed'
        self.gate.write_text(json.dumps(gate), encoding='utf-8')
        self.assertNotEqual(before, control.load_contract(self.protocol, self.gate)[2])
        gate['ready'] = False
        self.gate.write_text(json.dumps(gate), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'not authorized'):
            control.load_contract(self.protocol, self.gate)

    def test_config_protocol_input_and_evidence_tampering_rejected(self):
        for path in (self.config, self.protocol, self.evidence):
            original = path.read_bytes()
            with self.subTest(path=path.name):
                path.write_bytes(original + b' ')
                with self.assertRaises((ValueError, KeyError)):
                    control.load_contract(self.protocol, self.gate)
                path.write_bytes(original)
        protocol = json.loads(self.protocol.read_text(encoding='utf-8'))
        input_path = Path(protocol['inputs']['phase1_checkpoint']['path'])
        original = input_path.read_bytes()
        input_path.write_bytes(b'X' + original[1:])
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            control.load_contract(self.protocol, self.gate)

    def test_changed_config_rejected_even_when_gate_rehashed(self):
        self.config.write_text(self.config.read_text(encoding='utf-8').replace('epoch = 80', 'epoch = 79', 1), encoding='utf-8')
        protocol = json.loads(self.protocol.read_text(encoding='utf-8'))
        protocol['config_sha256'] = sha(self.config)
        self.protocol.write_text(json.dumps(protocol), encoding='utf-8')
        self.make_gate()
        with self.assertRaisesRegex(ValueError, 'original fixed-support contract'):
            control.load_contract(self.protocol, self.gate)

    def test_protocol_flags_and_failed_evidence_rejected(self):
        protocol = json.loads(self.protocol.read_text(encoding='utf-8'))
        protocol['ready'] = True
        self.protocol.write_text(json.dumps(protocol), encoding='utf-8')
        self.make_gate()
        with self.assertRaisesRegex(ValueError, 'preparation flags'):
            control.load_contract(self.protocol, self.gate)
        protocol['ready'] = False
        self.protocol.write_text(json.dumps(protocol), encoding='utf-8')
        gate = self.make_gate()
        gate['evidence']['eval_1scene']['passed'] = False
        self.gate.write_text(json.dumps(gate), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'passed evidence'):
            control.load_contract(self.protocol, self.gate)

    def test_path_confinement(self):
        external = self.f.base / 'outside.json'
        external.write_text(self.gate.read_text(encoding='utf-8'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'gate outside'):
            control.load_contract(self.protocol, external)
        with self.assertRaisesRegex(ValueError, 'absolute'):
            control.load_contract(Path('protocol.json'), self.gate)
        inside = self.f.root / 'supplement_v60/gates/test/execution_gate.json'
        inside.parent.mkdir(parents=True)
        inside.write_text(self.gate.read_text(encoding='utf-8'), encoding='utf-8')
        control.load_contract(self.protocol, inside)


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 11, 29, tzinfo=control.TZ)

    def test_pending_start_and_new_single_card_reservations(self):
        start, end = control.lease(row(status='pending'), 5, self.start - timedelta(hours=1))
        self.assertGreater(start, self.start - timedelta(hours=1))
        self.assertEqual(end - start, timedelta(hours=48))
        self.assertEqual(control.lease(row(id=36, gpus=[7]), 7, self.start), (start, end))
        self.assertTrue(control.gpu_available(card(gpu=7), 7))
        self.assertFalse(control.gpu_available(card(gpu=7, stale=True), 7))
        self.assertFalse(control.gpu_available(card(gpu=7, count=1), 7))
        self.assertFalse(control.gpu_available(card(gpu=7, available=False), 7))
        self.assertFalse(control.gpu_available(card(gpu=7, count=False), 7))

    def test_old_combined_or_crossed_reservation_rejected(self):
        for data, gpu in ((row(id=32, gpus=[2, 7]), 2), (row(id=32, gpus=[2, 7]), 7),
                          (row(id=36, gpus=[7]), 5), (row(gpus=[5, 7]), 5)):
            with self.subTest(data=data, gpu=gpu), self.assertRaises(ValueError):
                control.lease(data, gpu, self.start)

    def test_resource_binding_matches_each_method(self):
        control.resource_binding('baseline_hop3d_control', 5, 35)
        control.resource_binding('original_dual_teacher', 7, 36)
        for args in (('baseline_hop3d_control', 7, 36), ('original_dual_teacher', 5, 35),
                     ('baseline_hop3d_control', 2, 32), ('original_dual_teacher', 7, 32)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'binding'):
                control.resource_binding(*args)

    def test_recovery_is_bound_to_gpu6_and_its_future_window(self):
        control.resource_binding('original_dual_teacher', 6, 57, resume=True)
        for method, gpu, reservation_id, resume in (
                ('original_dual_teacher', 7, 36, True),
                ('original_dual_teacher', 6, 57, False),
                ('baseline_hop3d_control', 6, 57, True),
                ('original_dual_teacher', 6, 36, True)):
            with self.subTest(method=method, gpu=gpu, resume=resume), self.assertRaisesRegex(ValueError, 'binding'):
                control.resource_binding(method, gpu, reservation_id, resume=resume)
        start, end = control.lease(row(id=57, gpus=[6], status='pending',
                                       start='2026-12-01 00:00', end='2026-12-01 20:00'), 6, self.start)
        self.assertGreater(start, self.start)
        self.assertEqual(end - start, timedelta(hours=20))

    def test_cancel_changed_card_user_and_start_rejected(self):
        for data in (row(status='cancelled'), row(gpus=[7]), row(user='another'),
                     row(start='2026-11-28 23:00'), row(end='2026-11-29 00:00')):
            with self.subTest(data=data), self.assertRaises(ValueError):
                control.lease(data, 5, self.start)

    def test_legal_extension_is_service_authoritative(self):
        end1 = control.lease(row(), 5, self.start)[1]
        end2 = control.lease(row(end='2026-12-02 12:00'), 5, self.start)[1]
        self.assertGreater(end2, end1)
        self.assertEqual(end2, datetime(2026, 12, 2, 12, tzinfo=control.TZ))

    def test_book_timeout(self):
        reply = subprocess.CompletedProcess([], 0, stdout='{"ok":true}', stderr='')
        with mock.patch.object(control.subprocess, 'run', return_value=reply) as run:
            control.book('mine')
        self.assertEqual(run.call_args.kwargs['timeout'], 15)
        self.assertEqual(run.call_args.args[0][-1], 'mine')

    def test_poll_interval_accounts_for_query_time_and_deadline(self):
        with mock.patch.object(control.time, 'monotonic', return_value=120), \
             mock.patch.object(control, 'now', return_value=self.start), \
             mock.patch.object(control.time, 'sleep') as sleep:
            control.wait_next(100, self.start + timedelta(minutes=10))
            control.wait_next(100, self.start + timedelta(minutes=5, seconds=30))
        self.assertEqual(sleep.call_args_list, [mock.call(40), mock.call(30)])

    def test_group_signals_only_own_session(self):
        child = mock.Mock(pid=4521, returncode=None)
        with mock.patch.object(control.os, 'getpgid', return_value=4521, create=True), \
             mock.patch.object(control.os, 'getsid', return_value=4521, create=True), \
             mock.patch.object(control.os, 'killpg', create=True) as kill, \
             mock.patch.object(control.time, 'sleep') as sleep, \
             mock.patch.object(control.signal, 'SIGHUP', 1, create=True), \
             mock.patch.object(control.signal, 'SIGKILL', 9, create=True), \
             mock.patch.object(control.signal, 'signal'):
            control.stop_child(child)
        self.assertEqual(kill.call_args_list, [mock.call(4521, signal.SIGTERM), mock.call(4521, 9)])
        sleep.assert_called_once_with(90)
        child.wait.assert_called_once()

    def test_foreign_group_never_signalled(self):
        child = mock.Mock(pid=4521, returncode=None)
        with mock.patch.object(control.os, 'getpgid', return_value=123, create=True), \
             mock.patch.object(control.os, 'killpg', create=True) as kill:
            with self.assertRaisesRegex(RuntimeError, 'private session'):
                control.stop_child(child)
        kill.assert_not_called()
        child.wait.assert_not_called()


class LoopTests(PortableCase):
    make_gate = Fixture.make_gate

    def setUp(self):
        Fixture.setUp(self)
        self.start = datetime(2026, 11, 29, tzinfo=control.TZ)
        self.args = argparse.Namespace(protocol=self.protocol, gate=self.gate, gpu=5, reservation_id=35, expected_hours=36)
        self.control_dir = self.f.root / 'supplement_v60/control/sc200_k5_r2_baseline_hop3d_control_seed_20261127'
        self.enterContext(mock.patch.object(control.signal, 'SIGHUP', 1, create=True))
        self.enterContext(mock.patch.object(control.signal, 'signal'))

    def state(self):
        return json.loads((self.control_dir / 'state.json').read_text(encoding='utf-8'))

    def test_waits_before_reservation_without_gpu_query(self):
        observed = []
        def on_sleep(_):
            observed.append(self.state()['status'])
            raise InterruptedError('end test')
        with mock.patch.object(control, 'now', return_value=self.start - timedelta(hours=1)), \
             mock.patch.object(control, 'book', return_value=row(status='pending')) as book, \
             mock.patch.object(control.time, 'sleep', side_effect=on_sleep):
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(observed, ['waiting_for_reservation_start'])
        self.assertEqual(book.call_args_list, [mock.call('mine')])
        self.assertFalse(Path(json.loads(self.protocol.read_text())['save_path']).exists())

    def test_wrong_resource_binding_rejected_before_queue_creation(self):
        self.args.gpu, self.args.reservation_id = 7, 36
        with self.assertRaisesRegex(ValueError, 'binding'):
            control.controller(self.args)
        self.assertFalse(self.control_dir.exists())

    def test_original_teacher_waits_on_gpu7_reservation36(self):
        self.directory = self.f.output / 'sc200_k5_r2/original_dual_teacher/seed_20261127'
        self.protocol, self.config, self.gate = (self.directory / name for name in ('protocol.json', 'config.py', 'execution_gate.json'))
        self.make_gate()
        self.args = argparse.Namespace(protocol=self.protocol, gate=self.gate, gpu=7, reservation_id=36, expected_hours=36)
        self.control_dir = self.f.root / 'supplement_v60/control/sc200_k5_r2_original_dual_teacher_seed_20261127'
        observed = []
        def on_sleep(_):
            state = self.state()
            observed.append((state['status'], state['gpu'], state['reservation_id'], state['child_pid']))
            raise InterruptedError('end test')
        with mock.patch.object(control, 'now', return_value=self.start - timedelta(hours=1)), \
             mock.patch.object(control, 'book', return_value=row(id=36, gpus=[7], status='pending')), \
             mock.patch.object(control.time, 'sleep', side_effect=on_sleep):
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(observed, [('waiting_for_reservation_start', 7, 36, None)])

    def test_insufficient_remaining_time_exits_before_gpu(self):
        with mock.patch.object(control, 'now', return_value=self.start + timedelta(hours=12)), \
             mock.patch.object(control, 'book', return_value=row()) as book:
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(self.state()['status'], 'needs_reservation_extension')
        self.assertEqual(book.call_args_list, [mock.call('mine')])

    def test_rejects_existing_control_directory(self):
        self.control_dir.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            control.controller(self.args)

    def test_three_gpu_service_failures_need_attention(self):
        def fake_book(name):
            if name == 'gpus':
                raise RuntimeError('offline')
            return row()
        with mock.patch.object(control, 'now', return_value=self.start), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.time, 'sleep'):
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(self.state()['reason'], 'gpu_service_failed')

    def test_cancelled_lease_stops_only_launched_child(self):
        child = mock.Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        mine = iter([row(), row(status='cancelled')])
        def fake_book(name):
            return next(mine) if name == 'mine' else card()
        with mock.patch.object(control, 'now', return_value=self.start), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen', return_value=child) as launch, \
             mock.patch.object(control, 'stop_child') as stop, \
             mock.patch.object(control.time, 'sleep'):
            self.assertEqual(control.controller(self.args), 2)
        stop.assert_called_once_with(child)
        self.assertTrue(launch.call_args.kwargs['start_new_session'])
        self.assertEqual(launch.call_args.kwargs['stdin'], subprocess.DEVNULL)
        self.assertEqual(self.state()['status'], 'needs_attention')

    def test_deadline_stops_only_launched_child(self):
        child = mock.Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        clock = [self.start]
        def advance(_):
            clock[0] = datetime(2026, 11, 30, 23, 55, tzinfo=control.TZ)
        def fake_book(name):
            return row() if name == 'mine' else card()
        with mock.patch.object(control, 'now', side_effect=lambda: clock[0]), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen', return_value=child), \
             mock.patch.object(control, 'stop_child') as stop, \
             mock.patch.object(control.time, 'sleep', side_effect=advance):
            self.assertEqual(control.controller(self.args), 2)
        stop.assert_called_once_with(child)
        self.assertEqual(self.state()['reason'], 'reservation_deadline')

    def test_extension_at_old_deadline_is_adopted(self):
        child = mock.Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        clock = [self.start]
        seen = []
        def fake_book(name):
            if name == 'gpus':
                return card()
            return row() if clock[0] == self.start else row(end='2026-12-02 00:00')
        def advance(_):
            if clock[0] == self.start:
                clock[0] = datetime(2026, 11, 30, 23, 55, tzinfo=control.TZ)
            else:
                seen.append(self.state()['lease_end'])
                raise InterruptedError('end test')
        with mock.patch.object(control, 'now', side_effect=lambda: clock[0]), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen', return_value=child), \
             mock.patch.object(control, 'stop_child'), \
             mock.patch.object(control.time, 'sleep', side_effect=advance):
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(seen, ['2026-12-02T00:00:00+08:00'])

    def test_three_mine_failures_stop_training(self):
        child = mock.Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        calls = [0]
        def fake_book(name):
            if name == 'gpus':
                return card()
            calls[0] += 1
            if calls[0] > 1:
                raise RuntimeError('offline')
            return row()
        with mock.patch.object(control, 'now', return_value=self.start), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen', return_value=child), \
             mock.patch.object(control, 'stop_child') as stop, \
             mock.patch.object(control.time, 'sleep'):
            self.assertEqual(control.controller(self.args), 2)
        stop.assert_called_once_with(child)
        self.assertEqual(self.state()['reason'], 'reservation_service_failed')

    def test_eta_sets_extension_flag_without_stopping_training(self):
        child = mock.Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        clock = [self.start]
        seen = []
        def fake_book(name):
            return row() if name == 'mine' else card()
        def advance(_):
            if clock[0] == self.start:
                (self.control_dir / 'runtime.log').write_text('Train: [2/80][2/10] loss: 0.25\n', encoding='utf-8')
                clock[0] += timedelta(hours=1)
            else:
                seen.append((self.state()['status'], self.state()['extension_needed']))
                raise InterruptedError('end test')
        with mock.patch.object(control, 'now', side_effect=lambda: clock[0]), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen', return_value=child), \
             mock.patch.object(control, 'stop_child'), \
             mock.patch.object(control.time, 'sleep', side_effect=advance):
            self.assertEqual(control.controller(self.args), 2)
        self.assertEqual(seen, [('running', True)])

    def test_changed_gate_while_waiting_prevents_launch(self):
        clock = [self.start - timedelta(hours=1)]
        def advance(_):
            clock[0] = self.start
            self.evidence.write_text('changed evidence', encoding='utf-8')
        def fake_book(name):
            return row() if name == 'mine' else card()
        with mock.patch.object(control, 'now', side_effect=lambda: clock[0]), \
             mock.patch.object(control, 'book', side_effect=fake_book), \
             mock.patch.object(control.subprocess, 'Popen') as launch, \
             mock.patch.object(control.time, 'sleep', side_effect=advance):
            self.assertEqual(control.controller(self.args), 2)
        launch.assert_not_called()
        self.assertEqual(self.state()['status'], 'needs_attention')

    def worker_token(self):
        self.control_dir.mkdir(parents=True)
        binding = control.load_contract(self.protocol, self.gate)[2]
        (self.control_dir / 'pidfile').write_text(str(os.getppid()), encoding='ascii')
        (self.control_dir / 'state.json').write_text(json.dumps({'binding': binding, 'gpu': 5, 'reservation_id': 35}), encoding='utf-8')
        token = 'cpu-test-one-use-token'
        (self.control_dir / 'launch_token.sha256').write_text(hashlib.sha256(token.encode()).hexdigest(), encoding='ascii')
        return token

    def test_worker_rechecks_and_invokes_only_original_runtime(self):
        token = self.worker_token()
        def fake_book(name):
            return row() if name == 'mine' else card()
        captured = {}
        def fake_run(path, run_name):
            captured.update(path=path, name=run_name, argv=list(sys.argv), cuda=os.environ['CUDA_VISIBLE_DEVICES'],
                            class_space=os.environ['DUAL_TEACHER_CLASS_SPACE'], paths=list(sys.path[:4]))
        with mock.patch.dict(os.environ, {'PDCAT_LAUNCH_TOKEN': token}), \
             mock.patch.object(control, 'now', return_value=self.start), \
             mock.patch.object(control, 'book', side_effect=fake_book) as book, \
             mock.patch.object(control.os, 'chdir'), \
             mock.patch.object(control.runpy, 'run_path', side_effect=fake_run), \
             mock.patch.object(sys, 'path', list(sys.path)), mock.patch.object(sys, 'argv', list(sys.argv)):
            control.worker(self.args, self.control_dir)
            self.assertNotIn('PDCAT_LAUNCH_TOKEN', os.environ)
        self.assertEqual(captured['path'], str(self.f.repo / 'tools/train.py'))
        self.assertEqual(captured['argv'][1:], ['--config-file', str(self.config), '--num-gpus', '1'])
        self.assertEqual((captured['name'], captured['cuda'], captured['class_space']), ('__main__', '5', 'gfs_class_space_v4'))
        self.assertEqual(captured['paths'][0], str(control.OWN))
        self.assertEqual(book.call_args_list, [mock.call('mine'), mock.call('gpus'), mock.call('mine')])
        self.assertFalse((self.control_dir / 'launch_token.sha256').exists())

    def test_worker_rejects_changed_gate_binding(self):
        token = self.worker_token()
        gate = json.loads(self.gate.read_text(encoding='utf-8'))
        gate['review_note'] = 'changed after parent verification'
        self.gate.write_text(json.dumps(gate), encoding='utf-8')
        with mock.patch.dict(os.environ, {'PDCAT_LAUNCH_TOKEN': token}), \
             mock.patch.object(control.runpy, 'run_path') as run:
            with self.assertRaisesRegex(ValueError, 'worker binding changed'):
                control.worker(self.args, self.control_dir)
        run.assert_not_called()

    def test_unauthorized_worker_rejected(self):
        self.control_dir.mkdir(parents=True)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'worker token'):
                control.worker(self.args, self.control_dir)

    def test_resume_options_require_the_verified_checkpoint_and_basis(self):
        folder = self.f.root / 'supplement_v60/recovery/sc200_k5_r2_original_dual_teacher_seed_20261127_epoch54'
        folder.mkdir(parents=True)
        checkpoint = folder / 'regis2_model_epoch54.pth'
        basis = folder / 'gradient_basis.pth'
        save = self.f.base / 'resumed_run'
        (save / 'model').mkdir(parents=True)
        last = save / 'model/regis2_model_last.pth'
        checkpoint.write_bytes(b'tested checkpoint')
        last.write_bytes(checkpoint.read_bytes())
        basis.write_bytes(b'original basis')
        p = {'method': 'original_dual_teacher', 'inputs': {'phase1_gradient_basis': fp(basis)}}
        args = argparse.Namespace(expected_hours=16, resume_epoch54=True)
        cfg = {'save_path': str(save)}
        with mock.patch.object(control, 'RECOVERY_SHA256', sha(checkpoint)):
            self.assertEqual(control.execution_options(args, p, cfg),
                             ['--options', 'resume=True', 'weight=' + str(checkpoint)])
            with self.assertRaisesRegex(ValueError, 'interrupted original'):
                control.execution_options(args, dict(p, method='baseline_hop3d_control'), cfg)
            basis.write_bytes(b'wrong basis')
            with self.assertRaisesRegex(ValueError, 'gradient basis'):
                control.execution_options(args, p, cfg)
            last.write_bytes(b'new epoch was saved')
            with self.assertRaisesRegex(ValueError, 'already advanced'):
                control.execution_options(args, p, cfg)

    def test_resume_proof_and_eta_exclude_completed_epochs(self):
        log = self.f.base / 'runtime.log'
        checkpoint = self.f.base / 'regis2_model_epoch54.pth'
        options = ['--options', 'resume=True', 'weight=' + str(checkpoint)]
        proof = ('Loading gradient basis (OGD-GTL): ' + str(checkpoint.with_name('gradient_basis.pth'))
                 + '\nMissing keys: []\nRESUME: model/optimizer/scheduler/scaler restored; start_epoch=54\n')
        log.write_text(proof + 'Train: [1/80][1/600] loss: 0.5\n', encoding='utf-8')
        self.assertFalse(control.recovery_started(log, options))
        log.write_text(proof + 'Train: [55/80][1/600] loss: 0.5\n', encoding='utf-8')
        self.assertTrue(control.recovery_started(log, options))
        self.assertIsNone(control.progress(log, self.start, self.start + timedelta(seconds=60), 54)['eta_seconds'])
        with log.open('a', encoding='utf-8') as stream:
            stream.write('Train: [56/80][300/600] loss: 0.4\n')
        progress = control.progress(log, self.start, self.start + timedelta(seconds=1800), 54)
        self.assertEqual((progress['epoch'], progress['iter'], progress['eta_seconds']), (56, 300, 29400))

    def test_progress_and_final_evidence(self):
        log = self.f.base / 'runtime.log'
        save = self.f.base / 'save'
        log.write_text('Train: [1/80][1/10] loss: 0.5\n', encoding='utf-8')
        self.assertIsNone(control.progress(log, self.start, self.start + timedelta(seconds=10))['eta_seconds'])
        log.write_text('Train: [2/80][2/10] loss: 0.25\n', encoding='utf-8')
        progress = control.progress(log, self.start, self.start + timedelta(seconds=120))
        self.assertEqual((progress['epoch'], progress['iter'], progress['last_loss']), (2, 2, .25))
        self.assertEqual(progress['eta_seconds'], 7880)
        final_line = 'Eval result: Final mIoU: 0.4, BASE_IoU: 0.6, NOVEL_IoU: 0.3, HM_IoU: 0.4\n'
        log.write_text('Train: [80/80][10/10] loss: 0.1\n' + final_line, encoding='utf-8')
        self.assertFalse(control.completed(log, save))
        (save / 'model').mkdir(parents=True)
        (save / 'model/regis2_model_last.pth').write_bytes(b'test')
        self.assertTrue(control.completed(log, save))
        log.write_text(final_line + 'Train: [80/80][9/10] loss: 0.1\n', encoding='utf-8')
        self.assertFalse(control.completed(log, save))
        log.write_text('Train: [80/80][10/10] loss: 0.1\nFinal Eval result\n', encoding='utf-8')
        self.assertFalse(control.completed(log, save))
        log.write_text('Train: [80/80][10/10] loss: 0.1\n' + final_line.replace('0.3', 'nan'), encoding='utf-8')
        self.assertFalse(control.completed(log, save))


if __name__ == '__main__':
    unittest.main()
