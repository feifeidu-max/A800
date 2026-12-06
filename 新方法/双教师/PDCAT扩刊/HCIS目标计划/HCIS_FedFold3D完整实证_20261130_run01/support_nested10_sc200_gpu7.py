#!/usr/bin/env python3
"""One SC200 r1 training-support pass for ordered 10-shot table prefixes.

Use python -I -B. The support phase requires the existing launch_pool receipt;
metadata reads only frozen metadata and train NPY headers. No query split is used.
"""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import types
import zipfile

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
STAGE = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
PACK = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
TABLE = DATA / 'sc200_regis_10_10.txt'
BASE_HOME = ROOT / 'work2_anchor_readout_20261111_v1'
BASE_ARCHIVE = BASE_HOME / 'runs/sc200_k5_r1_support_s20261106_a5'
LEDGER = PACK / 'plans_v1/source_ledger.json'
CONFIG = PACK / 'source_v1/sc200_k5_r1_config.py'
RECIPE_CONFIG = BASE_HOME / 'source_v1/sc200_k5_r1_config.py'
CKPT = ROOT / ('from_home/fewshot/HOP3D/exp/scannet200/'
               'dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
PATCH_HELPER = PACK / 'bundle_v1/joint_inference/build_memory.py'
PINS = {
    'audit_e3_registrations.py': 'a353fe6af01ea0f77ac2dddcb3a76ab14c0025b6ccdd3f32374686a3648f667d',
    'e3_registration_audit.json': '81c0475ef6441964e08a9e2f9c2ec729f7a431eba729b49a303c73d85de0d12b',
    'support_dual_sc200_e6.py': 'e08db94d1cf934e692be19717e7e6a37975b6f0891e7329111ecc0e1ca75a243',
    'phase1_sc200.py': '1edf397acec7fc9800be3951dfa31f808fcff41140cbb2c63b11422d50ef87f7',
    'launch_pool.py': '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559',
}
TABLE_SHA = '3d9b617098a59d239933a4668e5ed5793b6b12b648d64bea097f626621bd2aed'
LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
CONFIG_SHA = 'ec04b54a1868fc071566143451197c736290c2ec220a7702a5c1e8ded440b8aa'
RECIPE_SHA = 'ff954c363d99a8cef3dda0ec83daf706177599d57edade08df1d247ad164d1b4'
CKPT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
STATE_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BASE_SEAL_SHA = 'd7cbb97e71d539c2912af5071e156bd6639f7297fc06e7f7ce6d881a903f13a7'
PATCH_SHA = '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37'
SEED, D, BASE, CLASSES = 20261106, 256, 12, 57
PREFIXES, N_SCANS = (1, 2, 3, 5, 10), 450
BASE_ROWS, BASE_ROOMS, ARCHIVE_ROWS = 1536, 13, 7142
KEY, SEGMENT = 'sc200_nested10_r1', 'segment200.npy'
GEOMETRY = ('coord.npy', 'color.npy', 'normal.npy')
BASE_COLS = ('scene', 'point_id', 'coord', 'feat', 'label', 'room')
COLS = BASE_COLS + ('class_rank', 'source_line')
CONSTANTS = 'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def read(path, expected, cap=32 * 1024**2):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), 'unexpected file path: ' + str(path))
    with path.open('rb') as f:
        blob = f.read(cap + 1)
    need(0 < len(blob) <= cap and sha(blob) == expected, 'frozen file hash mismatch: ' + str(path))
    return blob


def module(root, name):
    path = root / name
    blob = read(path, PINS[name], 1024**2)
    m = types.ModuleType('_hcis_nested10_' + path.stem)
    m.__file__ = str(path)
    sys.modules[m.__name__] = m
    exec(compile(blob, str(path), 'exec'), m.__dict__)
    return m


def top_nodes(blob):
    return {n.targets[0].id: n.value for n in ast.parse(blob).body
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}


def frozen(core, e6, audit):
    ledger = json.loads(read(LEDGER, LEDGER_SHA))
    row = ledger['entries']['sc200_k5_r1']
    need(ledger['query_gt_read'] is False and ledger['checkpoint_tensors_loaded'] is False
         and (row['dataset'], row['shot'], row['regis'], row['num_base'], row['num_classes'], row['support_sha256'])
         == ('sc200', 5, 1, BASE, CLASSES, core.REGISTRATION_SHA)
         and row['dual_teacher_strict'] is True and row['training_type'] == 'ScanNet200Dataset_DualTeacherAnchorTrain'
         and row['checkpoint_path'] == str(CKPT) and row['checkpoint_sha256'] == CKPT_SHA
         and row['config_sha256'] == CONFIG_SHA and core.regular(CKPT).stat().st_size == row['checkpoint_bytes']
         and (REPO / 'data/ScanNet200').resolve(strict=True) == DATA, 'original K5/r1 ledger changed')
    original, recipe = top_nodes(read(CONFIG, CONFIG_SHA)), top_nodes(read(RECIPE_CONFIG, RECIPE_SHA))
    for doc in (original, recipe):
        need(core.config_value(doc['k_shot']) == 5 and core.config_value(doc['regis_train_list']) == ['regis1'],
             'the frozen training configuration is not K5/r1')
    model = core.config_value(original['model'])
    old_data = core.config_value(recipe['data'])
    need(model == core.config_value(recipe['model'])
         and (model['type'], model['num_base_classes'], model['num_novel_classes'], model['backbone_out_channels'],
              model['backbone']['type'], model['backbone']['in_channels']) == ('RegisTrainSegmentor', 12, 45, 256, 'PT-v3m1', 6)
         and old_data['regis1']['seed'] == 10 and old_data['regis1']['k_shot'] == 5, 'wrong native dual model or registration')
    e6.assert_recipe(core, old_data['test'])
    sources = dict(row['source_sha256'])
    for rel, digest in core.SOURCE_SHA.items():
        if rel.startswith('pointcept/models/'):
            need(sources.setdefault(rel, digest) == digest, 'conflicting frozen model implementation')
    for rel, digest in sources.items():
        need(core.file_sha(REPO / rel) == digest, 'frozen Pointcept source changed: ' + rel)
    assigned = top_nodes(read(REPO / CONSTANTS, sources[CONSTANTS]))
    base, all_names, raw = (tuple(ast.literal_eval(assigned[k])) for k in
                           ('CLASS_LABELS_BASE', 'CLASS_LABELS_BASE_NOVEL', 'CLASS_LABELS_200'))
    names = base + tuple(c for c in all_names if c not in base)
    raw_ids = tuple(raw.index(name) for name in names)
    need(len(base) == BASE and len(names) == CLASSES and raw_ids == audit.DATASETS['sc200'][3], 'not native base-first 12+45')
    queries = row['query_scenes']  # Metadata only; never open any query file or directory.
    need(len(queries) == len(set(queries)) == core.N_QUERY and all(core.SCENE.fullmatch(s) for s in queries),
         'invalid frozen exclusion inventory')
    asset = dict(ckpt=CKPT, checkpoint_sha256=CKPT_SHA, model_state_sha256=STATE_SHA,
                 model=model, test=old_data['test'], source=sources)
    return asset, set(s[:9] for s in queries), names, raw_ids


def exact_plan(audit, report, table, denied_rooms):
    need(report['schema'] == audit.SCHEMA and report['audit_script_sha256'] == PINS['audit_e3_registrations.py']
         and report['boundary']['no_point_data_labels_or_query_GT_read'] is True, 'original audit seal changed')
    row = report['datasets']['sc200'][0]
    ident = dict(file=row['official_tables']['10']['file'], sha256=sha(table), bytes=len(table))
    source = row['proposed_prefixes']['source_10shot']
    need(row['registration'] == 1 and ident == source and ident == dict(file=str(TABLE), bytes=9930, sha256=TABLE_SHA)
         and not any(v['smaller_is_subset'] for v in row['official_relationships'].values()), 'unexpected r1 10-shot identity')
    entries = audit.parse(table, 'sc200', 10)
    plan = audit.ordered_prefix_plan('sc200', 1, entries, ident)
    need(plan == row['proposed_prefixes'] and len(entries) == N_SCANS
         and len({e.train_relative_item for e in entries}) == N_SCANS
         and not ({e.naming_derived_room for e in entries} & denied_rooms), 'table membership/order or train split changed')
    return entries, plan


def base_spans(plan, manifest):
    records = manifest['scenes']
    need((plan['split'], plan['shot'], plan['regis'], plan['num_base'], plan['num_classes'], plan['seed'])
         == ('train', 5, 1, BASE, CLASSES, SEED)
         and manifest['mode'] == 'full' and manifest['same_pass_checked'] is True
         and plan['plan_sha256'] == manifest['plan_sha256']
         and [v['scene'] for v in records] == plan['scenes'], 'wrong original base whitelist')
    spans, cursor = [], 0
    for row in records:
        scene = row['scene']
        for key, value in sorted(row['coverage'].items(), key=lambda kv: int(kv[0])):
            c, n = int(key), value['unique_points']
            need(0 <= c < CLASSES and type(n) is int and n >= 0, 'invalid original row inventory')
            if c < BASE and n:
                ch = row['checks']
                need(c in plan['allowed_by_scene'][scene] and c in row['allowed_classes']
                     and scene in plan['class_scenes'][key] and row['room'] == plan['scene_parents'][scene] == scene[:9]
                     and ch['same_forward'] is True and ch['point_id_is_raw_row'] is True
                     and ch['original_mapping'] == 'identity' and ch['class_order'] == 'base_first'
                     and ch['official_test_recipe'] is True and ch['query_gt_loaded'] is False
                     and ch['scene_seed'] == int(sha(canonical([SEED,'train',scene]))[:8],16)
                     and row['raw_points'] == row['extracted_points'] == ch['raw_points'], 'original base row provenance changed')
                spans.append((cursor, cursor+n, scene, c, row['raw_points']))
            cursor += n
    need(cursor == ARCHIVE_ROWS and sum(hi-lo for lo,hi,*_ in spans) == BASE_ROWS, 'incomplete base row slicing evidence')
    return spans


def array_header(f, require_c=True):
    version = np.lib.format.read_magic(f)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    need(version in readers, 'unexpected NPY version')
    shape, fort, dtype = readers[version](f, max_header_size=4096)
    need((not require_c or not fort) and not dtype.hasobject and dtype.names is None, 'unsafe NPY layout')
    return shape, dtype


def slice_base(blob, spans):
    # Do not decode historical novel labels. Only the pinned base row ranges are interpreted.
    result = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        need(sorted(z.namelist()) == sorted(n + '.npy' for n in (*BASE_COLS, 'p0'))
             and sum(m.file_size for m in z.infolist()) <= 32 * 1024**2, 'wrong base bank ZIP members')
        for name in BASE_COLS:
            member = z.getinfo(name + '.npy')
            with z.open(member) as f:
                shape, dtype = array_header(f)
                extra = (3,) if name == 'coord' else (D,) if name == 'feat' else ()
                kind = 'U' if name in ('scene', 'room') else 'f' if extra else 'i'
                need(shape == (ARCHIVE_ROWS, *extra) and dtype.kind == kind
                     and (dtype.itemsize == 4 if extra else dtype.itemsize == 8 if kind == 'i' else 0 < dtype.itemsize <= 64),
                     'wrong sealed base column: ' + name)
                start = f.tell()
                stride = dtype.itemsize * (extra[0] if extra else 1)
                need(start + stride * ARCHIVE_ROWS == member.file_size, 'base NPY byte count mismatch')
                blocks = []
                for lo, hi, _, _, _ in spans:
                    f.seek(start + lo * stride)
                    block = f.read((hi-lo)*stride)
                    blocks.append(np.frombuffer(block, dtype=dtype).reshape(hi-lo, *extra))
                result[name] = np.concatenate(blocks, axis=0)
    return result


def fixed_base(core, denied_rooms):
    seal = json.loads(read(BASE_ARCHIVE / 'seal.json', BASE_SEAL_SHA))
    core.support_header(seal)
    inputs, files = seal['inputs'], seal['files']
    identity = json.loads(read(BASE_ARCHIVE / 'identity.json', files['identity.json']))
    need(inputs['checkpoint_sha256'] == CKPT_SHA and inputs['config_sha256'] == RECIPE_SHA
         and identity == dict(inputs=inputs, model_state_sha256=STATE_SHA, seed=SEED)
         and seal['extra']['model_state_sha256'] == STATE_SHA, 'original base bank has a different checkpoint/state')
    plan = json.loads(read(BASE_ARCHIVE / 'plan.json', files['plan.json']))
    manifest = json.loads(read(BASE_ARCHIVE / 'support_manifest.json', files['support_manifest.json']))
    spans = base_spans(plan, manifest)
    bank = slice_base(read(BASE_ARCHIVE / 'bank.npz', files['bank.npz']), spans)
    offset = 0
    for lo, hi, scene, c, raw_count in spans:
        sl = slice(offset, offset + hi-lo)
        ids = bank['point_id'][sl]
        need(core.SCENE.fullmatch(scene) and np.all(bank['scene'][sl] == scene)
             and np.all(bank['room'][sl] == scene[:9]) and scene[:9] not in denied_rooms
             and np.all(bank['label'][sl] == c) and np.all((0 <= ids) & (ids < raw_count)), 'base row differs from original whitelist')
        offset += hi-lo
    need(len(set(zip(bank['scene'], bank['point_id']))) == BASE_ROWS and np.isfinite(bank['coord']).all()
         and np.isfinite(bank['feat']).all() and np.all(np.any(bank['feat'] != 0, axis=1))
         and len(np.unique(bank['room'])) == BASE_ROOMS
         and all(np.count_nonzero(bank['label'] == c) == 128 and len(np.unique(bank['room'][bank['label'] == c])) == 2
                 for c in range(BASE)), 'invalid base point or physical room inventory')
    bank.update(class_rank=np.zeros(BASE_ROWS, np.int16), source_line=np.zeros(BASE_ROWS, np.int16))
    provenance = dict(path=str(BASE_ARCHIVE), seal_sha256=BASE_SEAL_SHA, bank_sha256=files['bank.npz'],
                      source_plan_sha256=files['plan.json'], manifest_sha256=files['support_manifest.json'],
                      archive_base_spans_sha256=sha(canonical(spans)), rows=BASE_ROWS, physical_rooms=BASE_ROOMS,
                      train_label_payload_reopened_for_base=False)
    return bank, provenance


def install_audit(entries):
    allowed = {DATA / e.train_relative_item / field for e in entries for field in (*GEOMETRY, SEGMENT)}
    active = set()
    data_roots = (DATA.parent, Path('/datasets'), REPO / 'data')
    readonly = (REPO, BASE_HOME, ROOT / 'from_home')
    data_names = set(GEOMETRY) | {SEGMENT, 'segment.npy', 'segment100.npy', 'instance.npy'}
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        need('open3dis_cache' not in path.parts, 'teacher or training anchor cache is out of scope')
        if any(root in path.parents for root in readonly):
            need(not (args[2] & write_flags), 'frozen assets are read-only')
        if path.name in data_names or any(root in path.parents for root in data_roots):
            need(path in active and not (args[2] & write_flags), 'dataset file outside active train scope: ' + str(path))

    @contextmanager
    def only(paths):
        paths = set(paths)
        need(paths and paths <= allowed and not active, 'unauthorized or nested train file scope')
        active.update(paths)
        try:
            yield
        finally:
            active.clear()

    sys.addaudithook(guard)
    return only


def train_headers(core, entries, only):
    points = 0
    for entry in entries:
        base = DATA / entry.train_relative_item
        n = None
        for name in (*GEOMETRY, SEGMENT):
            path = core.regular(base / name)
            with only((path,)), path.open('rb') as f:
                shape, dtype = array_header(f, require_c=name == SEGMENT)
            if n is None:
                n = shape[0]
            need(n > 0 and shape[0] == n, 'inconsistent raw-row axis: ' + str(path))
            if name == SEGMENT:
                need(shape in ((n,), (n, 1)) and dtype.kind in 'iu', 'unexpected label column')
            else:
                need(shape == (n, 3) and dtype == (np.uint8 if name == 'color.npy' else np.float32), 'unexpected geometry column')
        points += n
    return points


def patcher(core):
    nodes = [node for node in ast.parse(read(PATCH_HELPER, PATCH_SHA, 1024**2)).body
             if isinstance(node, ast.FunctionDef) and node.name == 'select_local_patches']
    need(len(nodes) == 1, 'missing audited per-scan patch function')
    env = dict(np=np, ProtocolError=ValueError, MAX_PATCHES=8, PATCH_RADIUS_M=.5, NODES_PER_PATCH=16)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PATCH_HELPER), 'exec'), env)
    return env['select_local_patches']


def mask_target(path, raw_class):
    raw = np.load(path, mmap_mode='r', allow_pickle=False, max_header_size=4096)
    need(raw.dtype.kind in 'iu' and (raw.ndim == 1 or raw.ndim == 2 and raw.shape[1] == 1), 'unexpected train label shape')
    # Only compare the authorized class; no statistics or mapping of any other labels.
    n = len(raw)
    ids = np.flatnonzero(raw.reshape(-1) == raw_class).astype(np.int64, copy=False)
    del raw
    need(ids.size > 0, 'registered class has no raw points: ' + str(path))
    return n, ids


def prefix_index(bank, entries):
    n = len(bank['label'])
    rank, label = bank['class_rank'], bank['label']
    need(n > BASE_ROWS and np.all(rank[:-1] <= rank[1:]) and np.all(rank[:BASE_ROWS] == 0)
         and np.all(rank[BASE_ROWS:] > 0) and np.all(rank[BASE_ROWS:] <= PREFIXES[-1])
         and np.array_equal(rank == 0, label < BASE)
         and len(set(zip(bank['scene'], bank['point_id']))) == n, 'prefix row order or raw ID changed')
    expected = {e.source_line: (e.native_class, e.class_rank, e.train_relative_item[6:], e.naming_derived_room) for e in entries}
    actual = set(zip(bank['source_line'][BASE_ROWS:].tolist(), label[BASE_ROWS:].tolist(), rank[BASE_ROWS:].tolist(),
                     bank['scene'][BASE_ROWS:].tolist(), bank['room'][BASE_ROWS:].tolist()))
    need(actual == {(i, *v) for i, v in expected.items()} and np.all(bank['source_line'][:BASE_ROWS] == 0),
         'missing or unauthorized (class, scan, original rank) rows')
    room, inverse = np.unique(bank['room'], return_inverse=True)
    ends = np.searchsorted(rank, PREFIXES, side='right').astype(np.int64)
    cr = np.zeros((len(PREFIXES), CLASSES, len(room)), dtype=np.int32)
    scans = np.zeros((len(PREFIXES), CLASSES), dtype=np.int32)
    stages = []
    for i, (shot, end) in enumerate(zip(PREFIXES, ends)):
        np.add.at(cr[i], (label[:end], inverse[:end]), 1)
        for c in range(CLASSES):
            scans[i,c] = np.unique(bank['scene'][:end][label[:end] == c]).size
        active = cr[i].sum(axis=0) > 0
        counts = np.count_nonzero(cr[i], axis=1)
        need(np.all(scans[i,:BASE] == 2) and np.all(scans[i,BASE:] == shot) and np.all(counts > 0), 'missing base or requested novel shots')
        stages.append(dict(novel_shots_per_class=shot, end_exclusive=int(end), base_rows=BASE_ROWS,
                           novel_rows=int(end)-BASE_ROWS, active_physical_rooms=int(active.sum()),
                           min_max_novel_physical_rooms_per_class=[int(counts[BASE:].min()), int(counts[BASE:].max())]))
    need(ends[-1] == n and np.all(np.diff(ends) > 0) and np.all(np.diff(cr, axis=0) >= 0)
         and np.all(cr.sum(axis=(1,2)) == ends), 'prefixes are not exact nested row slices')
    return dict(shots=np.array(PREFIXES, dtype=np.int16), prefix_end=ends, physical_rooms=room,
                class_room_rows=cr, class_scan_counts=scans), stages


def guard_receipt(core, entry, out):
    need(out is not None and out.is_absolute() and out.resolve() == out and not os.path.lexists(out)
         and out.name == 'result' and out.parent.parent == entry.parent == STAGE
         and all(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o077 == 0 for p in (STAGE, out.parent)),
         'expected one private launch_pool result path')
    worker = core.file_sha(entry)
    value = json.loads(core.checked_blob(out.parent / 'launch_identity.json'))
    rid = os.environ.get('HCIS_GPU_RESERVATION_ID')
    book = value['book']
    need(rid in core.GPUS and value['worker_sha256'] == worker
         and (str(book['id']), str(book['gpu']), book['uuid']) == (rid, *core.GPUS[rid]), 'no approved launch_pool receipt')
    return worker


def extract(core, e6, entries, plan, base, base_prov, asset, names, raw_ids, only, out, worker):
    started = time.monotonic()
    select = patcher(core)
    torch, runtime = core.gpu_guard()
    model = e6.load_model(core, torch, asset)
    backbone = model.backbone.to('cuda:0')
    recipe = e6.GeometryRecipe(asset['test'])
    blocks, records = [base], []
    for i, entry in enumerate(sorted(entries, key=lambda v: (v.class_rank, v.source_line)), 1):
        c, raw_class, scene = entry.native_class, entry.raw_class, entry.train_relative_item[6:]
        need(c >= BASE and raw_ids[c] == raw_class, 'bad novel authorization')
        directory = DATA / entry.train_relative_item
        label_path = core.regular(directory / SEGMENT)
        with only((label_path,)):
            raw, authorized = mask_target(label_path, raw_class)
        with only(directory / field for field in GEOMETRY):
            xyz = core.geometry('train', scene, raw, root=DATA)
        seed = core.stable_seed('train', scene)
        patch_seed = int(sha(canonical([SEED, 'nested10-fixed-one-patch', scene, c]))[:8], 16)
        chosen = select(xyz['coord'][authorized], authorized, 1, patch_seed)
        need(len(chosen) == 1 and 0 < len(chosen[0]) <= 16, 'no legal fixed novel patch')
        picked = np.sort(authorized[chosen[0]])
        feat, evidence = e6.extract_scene(core, torch, backbone, recipe, xyz, picked, seed)
        m = len(picked)
        need(evidence['original_mapping'] == 'identity' and feat.shape == (m, D) and feat.dtype == np.float32
             and np.isfinite(feat).all() and np.all(np.any(feat != 0, axis=1)), 'novel features do not follow original rows')
        blocks.append(dict(scene=np.full(m, scene), point_id=picked, coord=xyz['coord'][picked], feat=feat,
                           label=np.full(m, c, np.int64), room=np.full(m, entry.naming_derived_room),
                           class_rank=np.full(m, entry.class_rank, np.int16), source_line=np.full(m, entry.source_line, np.int16)))
        records.append(dict(scene=scene, room=entry.naming_derived_room, label=c, raw_class=raw_class,
                            rank=entry.class_rank, source_line=entry.source_line, raw_points=raw,
                            authorized_points=len(authorized), selected_points=m, scene_seed=seed, **evidence))
        if i == 1 or i % 25 == 0 or i == N_SCANS:
            print(f'{KEY}: {i}/{N_SCANS} authorized novel scans', flush=True)
    need(not model.training and all(not p.requires_grad for p in model.parameters())
         and core.backbone_sha(torch, model) == STATE_SHA, 'frozen parameters/buffers changed')
    torch.cuda.synchronize(0)
    bank = {k: np.concatenate([v[k] for v in blocks], axis=0) for k in COLS}
    index, stages = prefix_index(bank, entries)
    out.mkdir(mode=0o700)
    core.save_npz(out, 'bank.npz', bank)
    core.save_npz(out, 'prefix_index.npz', index)
    for name, expect in (('bank.npz', bank), ('prefix_index.npz', index)):
        with np.load(out / name, allow_pickle=False, max_header_size=4096) as z:
            need(tuple(z.files) == tuple(expect) and all(core.same_bytes(z[k], v) for k, v in expect.items()), 'support round trip failed')
    core.save_json(out, 'plan.json', dict(audited_prefix_plan=plan, ordered_10shot_allocation=[list(v) for v in entries],
                                        base=base_prov, class_names=names, native_to_raw_label_ids=raw_ids,
                                        novel_sampling=dict(patches_per_scan=1, radius_m=.5, max_points_per_patch=16),
                                        policy='new nested readout support in table order; not the original 1/5-shot registrations'))
    core.save_json(out, 'support_manifest.json', dict(stages=stages, scenes=records, query_data_read=False,
                  query_gt_read=False, considered_novel_labels='only the one official raw class per train scan',
                  point_axis='original training NPY row; fixed base rows first; then novel ordered by class rank and table line'))
    core.save_json(out, 'runtime.json', dict(runtime, worker_sha256=worker, wall_seconds=time.monotonic()-started))
    files = ('bank.npz', 'prefix_index.npz', 'plan.json', 'support_manifest.json', 'runtime.json')
    seal = dict(schema_version=1, status='complete', stage='support', key=KEY, seed=SEED,
                inputs=dict(dataset='sc200', registration=1, source_model_trained_shot=5, nested_novel_shots=list(PREFIXES),
                            table_sha256=TABLE_SHA, registration_audit_sha256=PINS['e3_registration_audit.json'],
                            ledger_sha256=LEDGER_SHA, config_sha256=CONFIG_SHA, geometry_recipe_config_sha256=RECIPE_SHA,
                            checkpoint_sha256=CKPT_SHA, model_state_sha256=STATE_SHA, source_sha256=asset['source'],
                            base=base_prov, patch_helper_sha256=PATCH_SHA, worker_sha256=worker, stage_code_sha256=PINS),
                extra=dict(rows=len(bank['label']), feature_dim=D, class_order='base_first', num_base=BASE, num_classes=CLASSES,
                           novel_scene_passes=N_SCANS, base_scene_passes=0, training_updates=0,
                           source_head_used=False, original_row_id=True, query_data_read=False, query_gt_read=False,
                           prefixes_share_one_feature_array=True, shots_are_scan_counts_not_physical_room_counts=True),
                files={name: core.file_sha(out / name) for name in files})
    core.save_json(out, 'seal.json.tmp', seal)
    (out / 'seal.json.tmp').rename(out / 'seal.json')
    print(json.dumps(dict(key=KEY, status='complete', rows=seal['extra']['rows'],
                          seal_sha256=core.file_sha(out / 'seal.json'), out=str(out))), flush=True)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'run Python with -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('support', 'metadata'), default='support')
    parser.add_argument('--out', type=Path, help='injected only by the existing GPU guard')
    args = parser.parse_args()
    entry = Path(__file__).resolve(strict=True)
    need(entry.parent == STAGE and ((args.out is not None) == (args.phase == 'support')), 'wrong host disk stage or phase arguments')
    if args.phase == 'metadata':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    core = module(STAGE, 'phase1_sc200.py')
    core.GPUS = {'36': ('7', 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f')}
    e6 = module(STAGE, 'support_dual_sc200_e6.py')
    audit = module(STAGE, 'audit_e3_registrations.py')
    need(core.file_sha(STAGE / 'launch_pool.py') == PINS['launch_pool.py'], 'unchanged launch_pool required')
    worker = guard_receipt(core, entry, args.out) if args.phase == 'support' else None
    asset, excluded, names, raw_ids = frozen(core, e6, audit)
    report = json.loads(read(STAGE / 'e3_registration_audit.json', PINS['e3_registration_audit.json']))
    entries, plan = exact_plan(audit, report, read(TABLE, TABLE_SHA, 64*1024), excluded)
    only = install_audit(entries)
    base, provenance = fixed_base(core, excluded)
    if args.phase == 'metadata':
        print(json.dumps(dict(key=KEY, train_scans=len(entries), train_npy_headers=4*len(entries),
                              train_raw_rows=train_headers(core, entries, only), source_table_sha256=TABLE_SHA,
                              novel_rooms_by_prefix=[v['naming_derived_physical_rooms'] for v in plan['stages']],
                              fixed_base=provenance, no_gpu=True, no_train_label_payload_read=True,
                              query_data_read=False), sort_keys=True))
        return
    need(all(core.regular(DATA / e.train_relative_item / f).is_file() for e in entries for f in (*GEOMETRY, SEGMENT)),
         'authorized training file missing')
    extract(core, e6, entries, plan, base, provenance, asset, names, raw_ids, only, args.out, worker)


if __name__ == '__main__':
    main()
