#!/usr/bin/env python3
"""Build authorized support features and probabilities for registrations 3-5."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
BUILDER_SHA = '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37'
CACHE_SHA = '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'
REFERENCE_PLAN_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
REFERENCE_PLAN = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_full_20261108/plans_v1/scene_plan.json')
SOURCE_ROOT = '/duqifei/duqifei/fewshot/HOP3D'
DATA_ROOT = '/datasets/public/ScanNet200'
SEED, SHOT, CLASSES, BASE_CLASSES = 20261106, 5, 57, 12
BUDGETS = {'smoke': (300, 330), 'full': (7200, 7230)}
BANK_FIELDS = ('coord', 'feat', 'label', 'scene', 'point_id', 'patch')
SOURCE_FIELDS = ('row_index', 'scene', 'point_id', 'coord', 'feat', 'prob')
SEALED_FILES = {'control_memory.npz', 'source_support.npz', 'manifest.json', 'input_identity.json', 'runtime.json', 'cost.json'}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'support_seal.json', 'timeout.json', 'failure_cost.json'}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'object NPZ forbidden')
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    need(sha(path) == expected, 'module SHA mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    need(sha(path) == expected, 'module changed during import: ' + str(path))
    return value


def load_original_builder(path, extractor_path):
    """Import the sealed builder and its sibling feature_io, never an alias module."""
    path, extractor_path = Path(path).resolve(), Path(extractor_path).resolve()
    need(path.name == 'build_memory.py' and extractor_path.name == 'feature_io.py'
         and path.parent == extractor_path.parent, 'builder and extractor must be sealed siblings')
    need(sha(path) == BUILDER_SHA and sha(extractor_path) == EXTRACTOR_SHA, 'original module identity')
    need('feature_io' not in sys.modules, 'feature_io already imported before trusted module loading')
    directory = str(path.parent); sys.path.insert(0, directory)
    try:
        builder = module_at(path, BUILDER_SHA, '_regis345_original_builder')
        actual = sys.modules.get('feature_io')
        need(actual is not None and Path(actual.__file__).resolve() == extractor_path
             and sha(extractor_path) == EXTRACTOR_SHA and builder.FrozenExtractor is actual.FrozenExtractor,
             'builder did not import the sealed sibling extractor')
    finally:
        sys.path.remove(directory)
    need(sha(path) == BUILDER_SHA and sha(extractor_path) == EXTRACTOR_SHA, 'original builder changed')
    return builder, actual


def overlaps(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def load_source_ledger(path, expected):
    need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'explicit ledger SHA required')
    need(sha(path) == expected, 'source ledger SHA mismatch')
    ledger = read_json(path)
    need(sha(path) == expected, 'source ledger changed during read')
    return ledger


def validate_ledger(ledger, regis, config, checkpoint, registration, protocol):
    need(type(regis) is int and regis in (3, 4, 5), 'registration must be 3, 4 or 5')
    need(isinstance(ledger, dict) and ledger.get('schema_version') == 1
         and ledger.get('dataset') == 'ScanNet200' and ledger.get('source_root') == SOURCE_ROOT
         and ledger.get('data_root') == DATA_ROOT, 'source ledger top-level identity')
    entries = ledger.get('registrations')
    need(isinstance(entries, dict) and isinstance(entries.get(str(regis)), dict), 'source ledger registration entry')
    entry = entries[str(regis)]
    need(type(entry.get('regis')) is int and entry['regis'] == regis
         and type(entry.get('shot')) is int and entry['shot'] == SHOT
         and type(entry.get('registration_seed')) is int and entry['registration_seed'] == 10*regis
         and type(entry.get('model_state_tensor_count')) is int and entry['model_state_tensor_count'] > 0,
         'source ledger registration metadata')
    for key in ('protocol_sha256',):
        need(isinstance(ledger.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', ledger[key]) is not None,
             'source ledger protocol digest')
    for key in ('config_sha256', 'checkpoint_sha256', 'registration_sha256', 'model_state_sha256'):
        need(isinstance(entry.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', entry[key]) is not None,
             'source ledger digest: '+key)
    for key, supplied in (('config_path', config), ('checkpoint_path', checkpoint), ('registration_path', registration)):
        value = entry.get(key)
        need(isinstance(value, str) and os.path.isabs(value) and os.path.isabs(str(supplied))
             and str(supplied) == value, 'source ledger path mismatch: '+key)
    original = entry.get('original_config_path')
    need(isinstance(original, str) and os.path.isabs(original), 'original config path identity')
    need(isinstance(protocol, str) and re.fullmatch(r'[0-9a-f]{64}', protocol) is not None
         and protocol == ledger['protocol_sha256'], 'source ledger protocol mismatch')
    return dict(entry)


def build_plan(extractor, builder, regis, registration_sha):
    registration = extractor.support_manifest
    need(registration['regis'] == regis and registration['shot'] == SHOT
         and registration['sha256'] == registration_sha, 'registration identity mismatch')
    entries = registration['entries']
    novel_scenes = sorted({entry['scene'] for entry in entries})
    novel_by_class = {str(c): [] for c in range(BASE_CLASSES, CLASSES)}
    registered = {}
    for entry in entries:
        scene, class_id = entry['scene'], int(entry['class_id'])
        need(BASE_CLASSES <= class_id < CLASSES, 'registration novel class')
        novel_by_class[str(class_id)].append(scene)
        registered.setdefault(scene, set()).add(class_id)
    need(all(len(set(scenes)) == SHOT for scenes in novel_by_class.values()), 'registration shot inventory')
    selection = builder.select_base_and_dev(extractor, novel_scenes, SEED)
    class_budgets = {str(class_id): builder.patch_budget(scenes, SEED, int(class_id))
                     for class_id, scenes in dict(selection['base_by_class'], **novel_by_class).items()}
    need(set(class_budgets) == {str(i) for i in range(CLASSES)}, 'base/novel class budgets')
    memory_scenes = sorted(set(novel_scenes) | set(selection['base_scenes']))
    scene_budgets = {scene: {} for scene in memory_scenes}
    for class_id, budgets in class_budgets.items():
        for scene, budget in budgets.items():
            scene_budgets[scene][int(class_id)] = budget
    need(all(scene_budgets.values()), 'empty support scene')
    allowed = {scene: sorted(classes) for scene, classes in scene_budgets.items()}
    return dict(registration=registration, selection=selection, novel_scenes=novel_scenes,
                memory_scenes=memory_scenes, class_budgets=class_budgets, scene_budgets=scene_budgets,
                allowed=allowed, registered=registered)


def validate_split_isolation(extractor, plan):
    need(plan.get('schema_version') == 1 and plan.get('split') == 'val'
         and plan.get('official_scene_count') == 312 and plan.get('labels_read') is False,
         'fixed validation plan identity')
    val_names = [row['scene'] for row in plan['scenes']]
    actual_val = extractor.list_scenes('val'); train_names = extractor.list_scenes('train')
    need(len(val_names) == 312 and len(set(val_names)) == 312 and val_names == sorted(val_names)
         and actual_val == val_names and len(train_names) == len(set(train_names)), 'train/validation scene inventory')
    train_rooms, val_rooms = {scene[:9] for scene in train_names}, {scene[:9] for scene in val_names}
    need(not train_rooms.intersection(val_rooms), 'training and validation physical rooms overlap')
    return train_rooms, val_rooms


def masked_support(extractor, scene, classes):
    novel = sorted(c for c in classes if c >= BASE_CLASSES)
    labels = np.asarray(extractor.load_authorized_support_labels(scene, novel, allow_base=True))
    need(labels.ndim == 1 and labels.dtype.kind in 'iu' and np.all((labels >= -1) & (labels < CLASSES)), 'support label axis')
    counts = {str(c): int(np.count_nonzero(labels == c)) for c in sorted(classes)}
    need(all(count > 0 for count in counts.values()), 'authorized scene/class has no points')
    audit = dict(masked_labels_sha256=hashlib.sha256(labels.astype('<i4').tobytes()).hexdigest(),
                 raw_points=len(labels), authorized_class_point_counts=counts)
    return labels, audit


def scene_occurrences(extractor, builder, scene, budgets, labels, terminal, model_sha):
    before = extractor.sha256_model(); need(before == model_sha, 'source model SHA before support scene')
    previous = terminal.forward_completed; previous_attempted = terminal.forward_attempted
    terminal.cost['active_scene'] = dict(scene=scene, source_forward_attempted=0, source_forward_fragment_calls=0)
    def pre(_module, _args):
        terminal.check(); terminal.forward_attempted += 1; terminal.forward_executed = True
        terminal.cost['active_scene']['source_forward_attempted'] = terminal.forward_attempted-previous_attempted
    def post(_module, _args, _output):
        terminal.forward_completed += 1
        terminal.cost['active_scene']['source_forward_fragment_calls'] = terminal.forward_completed-previous
        terminal.progress('fragment', scene=scene, fragment=terminal.forward_completed-previous)
    first = extractor.model.register_forward_pre_hook(pre); second = extractor.model.register_forward_hook(post)
    error = None; extracted = None; after = None
    try:
        extracted = extractor.extract_scene(scene, split='train')
    except BaseException as problem:
        error = problem
    finally:
        first.remove(); second.remove()
        try:
            after = extractor.sha256_model()
            if after != before or after != model_sha:
                terminal.secondary.append('support model changed in scene '+scene)
        except BaseException as problem:
            terminal.secondary.append('support model hash: ' + repr(problem))
    if error is not None:
        raise error
    need(after == before == model_sha, 'source model SHA after support scene')
    ids, coords, feat, prob = (extracted[key] for key in ('point_id', 'coord', 'feat', 'prob'))
    n = len(labels)
    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64))
         and coords.dtype == np.float32 and coords.shape == (n, 3) and np.isfinite(coords).all()
         and feat.dtype == np.float32 and feat.shape == (n, 256) and np.isfinite(feat).all()
         and prob.dtype == np.float32 and prob.shape == (n, CLASSES) and np.isfinite(prob).all()
         and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0),
         'support same-pass extraction schema')
    checks = extracted['checks']; fragments = terminal.forward_completed - previous
    need(checks['query_gt_loaded'] is False and checks['same_forward'] is True and checks['amp'] is False
         and checks['scene_seed'] == builder.stable_seed(SEED, 'train', scene)
         and checks['point_id_is_raw_row'] is True and checks['raw_points'] == n
         and fragments == extracted['timings']['fragments'] > 0, 'support extraction identity')
    bank, coverage = builder._scene_memory(scene, extracted, labels, budgets, SEED)
    point_id = bank['point_id']
    need(np.array_equal(bank['coord'], coords[point_id]) and np.array_equal(bank['feat'], feat[point_id])
         and np.array_equal(labels[point_id], bank['label']) and np.all(prob[point_id, bank['label']] > 0),
         'support selected same-pass rows or true-class probability')
    probability = prob[point_id].copy()
    return bank, probability, dict(scene=scene, physical_room=scene[:9], timings=extracted['timings'],
                                   checks=checks, coverage=coverage, forward_fragments=fragments,
                                   model_sha_before=before, model_sha_after=after)


def assemble(blocks, probs):
    need(blocks and len(blocks) == len(probs), 'empty support occurrences')
    bank = {key: np.concatenate([block[key] for block in blocks]) for key in BANK_FIELDS}
    prob = np.concatenate(probs)
    need(len(prob) == len(bank['point_id']), 'support probability occurrence axes')
    patch_names, patch_ids = np.unique(bank['patch'], return_inverse=True)
    bank['patch'] = patch_ids.astype(np.int32)
    seen, keep = {}, []
    for row, (scene, point, label) in enumerate(zip(bank['scene'], bank['point_id'], bank['label'])):
        key = (str(scene), int(point), int(label))
        if key in seen:
            first = seen[key]
            need(all(bank[field][row].tobytes() == bank[field][first].tobytes() for field in ('coord', 'feat'))
                 and prob[row].tobytes() == prob[first].tobytes(), 'duplicate support point data conflict')
        else:
            seen[key] = row; keep.append(row)
    index = np.asarray(keep, dtype=np.int64)
    control = {key: value[index].copy() for key, value in bank.items()}
    source = dict(row_index=np.arange(len(index), dtype=np.int64), scene=control['scene'].copy(),
                  point_id=control['point_id'].copy(), coord=control['coord'].copy(),
                  feat=control['feat'].copy(), prob=prob[index].copy())
    return bank, control, source, patch_names.tolist()


def validate_outputs(control, source, classes, require_all):
    need(set(control) == set(BANK_FIELDS) and set(source) == set(SOURCE_FIELDS), 'support output fields')
    n = len(control['label'])
    need(n > 0 and control['label'].dtype == np.int32 and control['patch'].dtype == np.int32
         and control['point_id'].dtype == np.int64 and control['scene'].dtype.kind == 'U'
         and control['coord'].dtype == control['feat'].dtype == source['prob'].dtype == np.float32
         and source['row_index'].dtype == np.int64 and np.array_equal(source['row_index'], np.arange(n, dtype=np.int64))
         and control['coord'].shape == (n, 3) and control['feat'].shape == (n, 256)
         and source['prob'].shape == (n, classes) and np.isfinite(control['coord']).all()
         and np.isfinite(control['feat']).all() and np.all(np.linalg.norm(control['feat'].astype(np.float64), axis=1) > 0)
         and np.isfinite(source['prob']).all() and np.all((source['prob'] >= 0) & (source['prob'] <= 1))
         and np.allclose(source['prob'].sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'support output dtype/shape')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        left, right = control[key], source[key]
        need(left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes(),
             'bank/source byte mismatch: '+key)
    need(len(set(zip(control['scene'].tolist(), control['point_id'].tolist(), control['label'].tolist()))) == n
         and len(set(zip(control['scene'].tolist(), control['point_id'].tolist()))) == n,
         'duplicate control point')
    need(np.all(control['label'] >= 0) and np.all(control['label'] < classes)
         and np.all(source['prob'][np.arange(n), control['label']] > 0), 'invalid support true-class probability')
    counts = {}; room_counts = {}; physical = {}; scene_budgets = {}
    for scene, label in zip(control['scene'], control['label']):
        sid, cid = str(scene), str(int(label))
        need(re.fullmatch(r'scene\d{4}_\d{2}', sid) is not None and 0 <= int(label) < classes, 'support label identity')
        scene_budgets.setdefault(sid, {})[cid] = scene_budgets.setdefault(sid, {}).get(cid, 0) + 1
        counts[cid] = counts.get(cid, 0) + 1
        physical.setdefault(cid, set()).add(sid[:9])
    physical = {key: sorted(value) for key, value in physical.items()}
    room_counts = {key: len(value) for key, value in physical.items()}
    if require_all:
        need(set(counts) == {str(i) for i in range(classes)} and all(room_counts[str(i)] >= 2 for i in range(classes)),
             'full support requires every class in at least two physical rooms')
    return dict(per_class_counts=counts, scene_class_unique_budgets=scene_budgets,
                physical_sources_by_class=physical, physical_room_counts_by_class=room_counts,
                full_class_room_check_passed=True if require_all else None)


class Terminal:
    def __init__(self, out, stage, regis, started=None):
        self.out, self.stage, self.regis = Path(out), stage, regis
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[stage]
        self.expired, self.finished, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.runtime, self.cost, self.secondary = {}, dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[]), []
        self.completed_scenes = self.forward_attempted = self.forward_completed = 0
        self.forward_executed = False

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('support inner wall budget exhausted')

    def progress(self, phase, index=None, total=None, scene=None, fragment=None):
        with self.lock:
            self.check()
            value = dict(status='running', stage=self.stage, regis=self.regis, phase=phase, index=index, total=total,
                         scene=scene, fragment=fragment, source_forward_fragment_calls=self.forward_completed,
                         elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out/'progress.json', value, replace=True)
            print('[REGIS-SUPPORT]', phase, index or '', '/', total or '', scene or '', fragment or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out/'timeout.json', dict(status='timeout', stage=self.stage, regis=self.regis, cleanup_incomplete=True))
            finally:
                os._exit(2)


def verify_output(out, inputs, stage, ref):
    seal = read_json(out/'support_seal.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('inputs') == inputs and seal.get('query_labels_read') is False and seal.get('same_pass') is True
         and set(seal['files']) == SEALED_FILES, 'support seal identity')
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == SEALED_FILES, 'support output inventory')
    for name, digest in seal['files'].items():
        ref.bind(ref.safe_path(out, name), digest)
    control = ref.checked_npz(ref.safe_path(out, 'control_memory.npz'), seal['files']['control_memory.npz'], BANK_FIELDS, exact=True)
    source = ref.checked_npz(ref.safe_path(out, 'source_support.npz'), seal['files']['source_support.npz'], SOURCE_FIELDS, exact=True)
    stats = validate_outputs(control, source, CLASSES, stage == 'full')
    manifest = read_json(out/'manifest.json')
    need(manifest['status'] == 'completed' and manifest['stage'] == stage
         and manifest['regis'] == inputs['regis']
         and manifest['control_nodes'] == len(control['label']) and manifest['same_pass'] is True
         and manifest['query_gt_used'] is False and set(manifest['memory_scenes']) == set(control['scene'].tolist())
         and set(manifest['allowed_labels_by_scene']) == set(manifest['memory_scenes'])
         and all(manifest[key] == value for key, value in stats.items()), 'support manifest output mismatch')
    for scene in manifest['memory_scenes']:
        need(set(map(int, control['label'][control['scene'] == scene])).issubset(
             set(manifest['allowed_labels_by_scene'][scene])), 'stored support labels exceed scene permissions')
    return seal


def execute(args, terminal):
    out, check = terminal.out, terminal.check
    ledger_path = Path(args.source_ledger)
    need(not overlaps(out, ledger_path), 'output overlaps source ledger')
    ledger = load_source_ledger(ledger_path, args.source_ledger_sha256)
    protocol_sha = sha(args.protocol)
    entry = validate_ledger(ledger, args.regis, args.config, args.checkpoint, args.registration, protocol_sha)
    paths = dict(config=Path(args.config), checkpoint=Path(args.checkpoint), registration=Path(args.registration),
                 extractor=Path(args.extractor), builder=Path(args.builder), cache_worker=Path(args.cache_worker),
                 protocol=Path(args.protocol), reference_plan=REFERENCE_PLAN, source_ledger=ledger_path, worker=Path(__file__))
    inputs = dict(config=entry['config_sha256'], checkpoint=entry['checkpoint_sha256'],
                  registration=entry['registration_sha256'], extractor=EXTRACTOR_SHA, builder=BUILDER_SHA,
                  cache_worker=CACHE_SHA, protocol=ledger['protocol_sha256'], reference_plan=REFERENCE_PLAN_SHA,
                  source_ledger=args.source_ledger_sha256, regis=args.regis, worker=args.worker_sha256)
    for key, path in paths.items():
        check(); need(sha(path) == inputs[key], 'input SHA mismatch: '+key)
        need(not overlaps(out, path), 'output overlaps immutable input')
    builder, io = load_original_builder(paths['builder'], paths['extractor'])
    ref = module_at(paths['cache_worker'], CACHE_SHA, '_regis345_support_cache')
    import torch
    terminal.torch = torch
    with ref.runtime_scope(torch, terminal):
        extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=SEED)
        need(extractor.regis == args.regis and extractor.shot == SHOT and extractor.seed == SEED
             and extractor.num_classes == CLASSES and extractor.num_base == BASE_CLASSES
             and str(extractor.root) == ledger['source_root'] and str(extractor.data_root) == ledger['data_root']
             and str(Path(extractor.support_manifest['path']).resolve()) == entry['registration_path']
             and extractor.support_manifest['sha256'] == entry['registration_sha256']
             and extractor.config_sha256 == entry['config_sha256']
             and extractor.checkpoint_sha256 == entry['checkpoint_sha256'], 'extractor ledger identity')
        need(not overlaps(out, extractor.data_root), 'output overlaps raw dataset')
        check(); terminal.progress('support_plan')
        train_rooms, val_rooms = validate_split_isolation(extractor, read_json(paths['reference_plan']))
        plan = build_plan(extractor, builder, args.regis, entry['registration_sha256'])
        need(all(scene[:9] in train_rooms and scene[:9] not in val_rooms for scene in plan['memory_scenes']),
             'support physical room is not train-only')
        rows = plan['memory_scenes'] if args.stage == 'full' else plan['memory_scenes'][:1]
        need(len(rows) == (len(plan['memory_scenes']) if args.stage == 'full' else 1), 'support scene inventory')
        audits = {}
        for scene in rows:
            check(); _, audits[scene] = masked_support(extractor, scene, plan['scene_budgets'][scene])
        model_before = extractor.sha256_model()
        need(model_before == entry['model_state_sha256']
             and len(extractor.model.state_dict()) == entry['model_state_tensor_count'], 'source model state identity')
        need(not extractor.model.training and not any(parameter.requires_grad for parameter in extractor.model.parameters()),
             'source model must remain frozen/eval')
        terminal.runtime.update(computation='frozen source same-pass support FP32 probability/features',
                                source_model_forward_executed=False, query_labels_read=False)
        blocks, probs, records, coverage = [], [], [], []
        for index, scene in enumerate(rows):
            terminal.progress('support_scene', index, len(rows), scene=scene)
            labels, audit = masked_support(extractor, scene, plan['scene_budgets'][scene])
            need(audit == audits[scene], 'masked support labels changed since preflight')
            started = time.perf_counter()
            block, prob, record = scene_occurrences(extractor, builder, scene, plan['scene_budgets'][scene], labels, terminal,
                                                    entry['model_state_sha256'])
            _, after_audit = masked_support(extractor, scene, plan['scene_budgets'][scene])
            need(after_audit == audits[scene], 'masked support labels changed during extraction')
            blocks.append(block); probs.append(prob); records.append(record); coverage.extend(record['coverage'])
            terminal.cost['scenes'].append(dict(scene=scene, wall_seconds=time.perf_counter()-started,
                forward_fragments=record['forward_fragments'], extraction=record['timings']))
            terminal.completed_scenes += 1; terminal.cost.pop('active_scene', None)
            terminal.progress('support_scene_complete', index+1, len(rows), scene=scene)
        if terminal.secondary:
            raise RuntimeError('source state restoration failed: ' + '; '.join(terminal.secondary))
        occurrences, control, source, patch_names = assemble(blocks, probs)
        if args.stage == 'full':
            builder.validate_memory(occurrences, plan['class_budgets'], plan['registered'], CLASSES, BASE_CLASSES)
        stats = validate_outputs(control, source, CLASSES, args.stage == 'full')
        need(extractor.sha256_model() == model_before == entry['model_state_sha256'], 'source model changed')
        manifest = dict(status='completed', stage=args.stage, dataset='ScanNet200', regis=args.regis, shot=SHOT, seed=SEED,
            num_classes=CLASSES, num_base=BASE_CLASSES, source_checkpoint_sha256=entry['checkpoint_sha256'],
            source_config_sha256=entry['config_sha256'], registration_sha256=entry['registration_sha256'],
            source_model_state_sha256=entry['model_state_sha256'], registration=plan['registration'], selection=plan['selection'],
            memory_scenes=rows, class_scene_patch_budgets=plan['class_budgets'],
            allowed_labels_by_scene={scene: plan['allowed'][scene] for scene in rows}, authorized_labels=audits,
            coverage=coverage, scene_records=records, patch_sources=patch_names,
            control_nodes=len(control['label']), occurrence_count=len(occurrences['label']),
            duplicate_occurrences_removed=len(occurrences['label'])-len(control['label']),
            train_validation_physical_room_overlap=[], support_validation_physical_room_overlap=[],
            reference_validation_plan_sha256=REFERENCE_PLAN_SHA,
            same_pass=True, query_gt_used=False, source_model_saw_support=True, **stats)
        write_npz(out/'control_memory.npz', control); write_npz(out/'source_support.npz', source)
        write_json(out/'manifest.json', manifest)
        write_json(out/'input_identity.json', dict(inputs=inputs, model_state_sha256=entry['model_state_sha256'],
            regis=args.regis, shot=SHOT, seed=SEED, support_labels_authorized=True,
            query_labels_read=False, same_pass=True, source_model_update_count=0))
    need(not terminal.secondary, 'runtime state restoration failed: ' + '; '.join(terminal.secondary))
    terminal.runtime.update(source_forward_executed=terminal.forward_executed,
                            source_model_forward_executed=terminal.forward_executed)
    write_json(out/'runtime.json', terminal.runtime)
    for key, path in paths.items():
        check(); ref.bind(path, inputs[key])
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        fit_count=0, source_model_update_count=0, source_model_forward_executed=terminal.forward_executed,
        source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
        query_labels_read=False, amp=False, tf32=False, same_pass=True)
    write_json(out/'cost.json', terminal.cost)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == SEALED_FILES, 'support file inventory')
    seal = dict(schema_version=1, status='sealed', stage=args.stage, inputs=inputs,
                files={name: sha(out/name) for name in sorted(SEALED_FILES)}, query_labels_read=False, same_pass=True)
    write_json(out/'support_seal.json', seal)
    verify_output(out, inputs, args.stage, ref)
    return dict(scene_count=len(rows), nodes=len(control['label']), support_seal_sha256=sha(out/'support_seal.json')), inputs, ref


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=('smoke', 'full'))
    ap.add_argument('--regis', required=True, type=int, choices=(3, 4, 5))
    for key in ('config', 'checkpoint', 'registration', 'extractor', 'builder', 'cache-worker',
                'protocol', 'source-ledger', 'source-ledger-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--'+key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, args.regis, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, inputs, ref, error = {}, {}, None, None
    try:
        terminal.check(); result, inputs, ref = execute(args, terminal); terminal.check()
        verify_output(out, inputs, args.stage, ref)
    except BaseException as problem:
        error = TimeoutError('support inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, fit_count=0, source_model_forward_executed=terminal.forward_executed,
                source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed)
            write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary:
            terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, stage=args.stage, regis=args.regis, engineering_passed=ok,
            scene_count=result.get('scene_count', terminal.completed_scenes),
            fit_count=0, source_model_forward_executed=terminal.forward_executed, source_model_update_count=0,
            source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
            query_labels_read=False, same_pass=True, automatic_next_stage=False,
            elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'):
                write_json(out/name, summary, replace=True)
        finally:
            terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
