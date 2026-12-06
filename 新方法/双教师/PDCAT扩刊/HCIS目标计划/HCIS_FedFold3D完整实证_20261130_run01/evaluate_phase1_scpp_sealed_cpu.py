#!/usr/bin/env python3
"""CPU-only scoring contract for the one sealed Phase1 ScanNet++ five-registration run."""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
USER = Path('/chencen005/users/duqifei')
STAGE = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
QUERY = STAGE / 'phase1_scpp_query_five_gpu6'
SUPPORT = STAGE / 'phase1_scpp_support_five'
REFERENCE = USER / 'work2_hop3d_readout_20261123_v3'
LEDGER = REFERENCE / 'plans_v1/source_ledger.json'
SOURCE = USER / 'work2_recovery_20261118_v1/repo'
MODEL = USER / 'from_home/fewshot/HOP3D/exp/default'
PRODUCER = 'phase1_scpp_query_all.py'
PRODUCER_SHA = 'efd3b13228ac5e87b63b63f307de664e1be68773fd51a30cd4f68825b0717a3a'
EXTRACTOR = 'phase1_scpp.py'
EXTRACTOR_SHA = '2c7355ff03ba570e30412638e2dc4ada8ed99df97e16f95928f5d95517654340'
ENGINE = 'evaluate_phase1_matrix.py'
ENGINE_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
QUERY_SUMMARY_SHA = 'a20c09ef57431e7b4eb46d46969be39f3338106e07c340312990533a86962ed2'
QUERY_LAUNCH_SHA = '284d570864d78714d38620c098aa01071e1a3a1f2db6485a111bff97dd98faf5'
QUERY_FINISH_SHA = '24f8b9d3047a32a1910ea510d114c48dd9ba389060b1f8bb95645488550c8bb4'
SUPPORT_LAUNCH_SHA = '24507a8b32d6a5c82e66426a97e7a4b4a6f0bbb73fc3cf4ae711015cd6068b2d'
SUPPORT_FINISH_SHA = '4cd0d23ed71aa752b18c45dca92dd1d5b676ccb229c261505211b4b9093862e7'
SCOPE = 'registration-specific HOP3D whitelist; no dual pairing claimed'
QUERY_SCHEMA = 'phase1_scpp_shared_query_native_registration_seal_v1'
EVAL_SCHEMA = 'hcis_fedfold_phase1_scpp_shared_query_evaluation_v1'
BRANCHES = ('raw_sgca',)
D = 256
GEOMETRY = ('coord', 'color', 'normal')
TRAIN_SCENE = re.compile(r'([0-9a-f]{10})_[0-9]+')
SEAL_FIELDS = {'key', 'schema_version', 'seed', 'stage', 'status', 'inputs', 'extra', 'files'}
AXIS_FIELDS = {'scene', 'points', 'raw_points', 'scene_seed', 'original_mapping', 'representatives',
               'inverse_sha256', 'fragments', 'min_point_visits', 'max_point_visits', 'seconds'}
# Query pins from the producer summary, support pins from the support completion record.
# The remaining values are the historical HOP3D whitelist provenance from the pinned extractor.
PINS = {
    1: ('7c72111366b7497f87318e33f2aa6c3b0596cafa08ea3df56690e44e0156d326',
        'eebb5373242eeebea31947acd85fc7c798390d274d2d5e1fe2be50839712f2b8',
        '4a548028f1512c182f14082d8e37acb1c6d8ab54ff93904d3f749b90c90fb27f',
        '031f39e99e26288730d07a981d3e9cae3a6970b827e98dc9c0b9af5b4e155c86',
        'b1accbe9e610b447c8fc2a8f7b8bd0ca8cc9de622b65eac26b9bd8daa1214573', 3682, 95, 83),
    2: ('86629b169098e2ad09e3b955b52d886915cebc16a16b3719f9815de558be4544',
        '84062a4da3d0ae797caf3d7391adac05a670c87274e25ab0b18214b02c36024b',
        '27b3f08577bd5c4e205a956d90e5397852ca3a7df5ff7c41940dce1871f12722',
        '21ba1d7f242ff88ca8c9960a1c5f21fa498fc0a8ea967d0128d78d81affb8df0',
        'aa30b806930804f085ff32378b64ddb48e0c9356af1372c50e5bd5c2edbc9d4c', 3724, 95, 79),
    3: ('fb5fb1a3deb1d69c6dc844423412f6ae3dcbbdc56fbec6cd25430acbf07bf01c',
        '322556407392b314c94592086f4f40231607006b3539ab5604fa765036f706df',
        'c9ae5b8fb6cd6474e0575ca9a1866d819e8339639acce664a2a19c58fc773ccc',
        '989563aa8c3aea474bb47cf218b1eeb42b206440fc403e1425a754f07af571ab',
        '66de872841b7bff3984c8113c394b32dcf05e681b85e5e9332f00a35e11a7129', 3688, 95, 80),
    4: ('998fdd2d14876f797c739df775f7b6b648653c29a34db31b27b9bab415ebd1e2',
        '0b4a404e589b4f21d415bc077192d2e7e57b063278dfa524ff8f5ba2d42af26f',
        '19ede3c06e75fa5d31983f8cf246d40de00fe2431784c977089dea03eff20119',
        '44f17f2f202435daedf9663b2bd4adb98f6f9b765fca023090946d2baeb186a5',
        'f2c3bb2d4433f2a2b25513d3d12c6d169655a2ab7370f4057fdcedd0e0bcf3a7', 3728, 95, 80),
    5: ('3eb7d3ddcfb0645ad0aeb1eda954f49155e442876d9492edf4fdeccd9d9497f7',
        'a20d02858c2e1086c7bfa002612fe3205105f694348bbc6b1639b036550e55d5',
        '09209e21392fd4429214e6d87ad15b313043fd7729559780d77412331d606305',
        'e4f1381039989451c49846563f4a041226f7e2eb999a5e961f8814ae9c521b2e',
        '97281e4652c73395aa441e8fad6200552ad7cf84af137207116e73ccbcb18a87', 3709, 94, 81),
}


def key(reg):
    return f'scpp_k5_r{reg}'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def matches(actual, expected):
    return isinstance(actual, dict) and all(type(actual.get(k)) is type(v) and actual[k] == v
                                            for k, v in expected.items())


def exact(actual, expected, why):
    need(matches(actual, expected) and set(actual) == set(expected), why)


def load_cpu():
    path = STAGE / ENGINE
    need(path.resolve(strict=True) == path and path.is_file(), 'redirected frozen CPU adapter')
    blob = path.read_bytes()
    need(hashlib.sha256(blob).hexdigest() == ENGINE_SHA, 'frozen CPU adapter SHA-256 mismatch')
    mod = types.ModuleType('_hcis_phase1_frozen_cpu_adapter')
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    exec(compile(blob, str(path), 'exec'), mod.__dict__)
    return mod, mod.load_core()


def bound_json(engine, core, path, digest):
    return core.decode_seal(engine.read_bound(core, path, digest, core.SEAL_LIMIT))


def verify_sha(core, path, digest, size=None):
    check = hashlib.sha256()
    with core.open_regular(path, private_link=False) as (f, n):
        need(n > 0 and (size is None or n == size), f'bad file size: {path}')
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            check.update(block)
    need(core.is_sha(digest) and check.hexdigest() == digest, f'SHA-256 mismatch: {path}')


def seal(engine, core, root, sha, reg, stage):
    core.regular_directory(root)
    doc = bound_json(engine, core, root / 'seal.json', sha)
    need(set(doc) == SEAL_FIELDS and matches(doc, dict(key=key(reg), schema_version=1, seed=core.SEED,
                                                      stage=stage, status='complete'))
         and all(isinstance(doc[k], dict) for k in ('inputs', 'extra', 'files'))
         and all(core.is_sha(v) for v in doc['files'].values()), f'{key(reg)}: wrong complete {stage} seal')
    return doc


def base_tags(engine, reg):
    pin = engine.PINS['scpp']
    return dict(dataset='scpp', key=key(reg), shot=5, regis=reg, config_sha256=pin.config,
                checkpoint_sha256=pin.checkpoint, support_sha256=engine.REGISTRATIONS[key(reg)][0],
                teacher_control='frozen_exact_phase1_backbone_only')


def finite_positive(t):
    return type(t) in (int, float) and math.isfinite(t) and t > 0


def launches(engine, core):
    summary = bound_json(engine, core, QUERY / 'result/summary.json', QUERY_SUMMARY_SHA)
    exact(summary, dict(status='complete', scene_passes=core.DATASETS['scpp'].scene_count, head_count=len(PINS),
                        feature_fragments=3215, model_state_sha256=engine.PINS['scpp'].state,
                        seals={key(r): pin[0] for r, pin in PINS.items()}), 'wrong official query completion summary')
    output = []
    for job, worker, launch_sha, finish_sha in ((QUERY, PRODUCER_SHA, QUERY_LAUNCH_SHA, QUERY_FINISH_SHA),
                                                 (SUPPORT, EXTRACTOR_SHA, SUPPORT_LAUNCH_SHA, SUPPORT_FINISH_SHA)):
        start = bound_json(engine, core, job / 'launch_identity.json', launch_sha)
        end = bound_json(engine, core, job / 'finished.json', finish_sha)
        book = start.get('book', {})
        need(start.get('worker_sha256') == worker and matches(book, dict(id=57, gpu=6))
             and isinstance(book.get('uuid'), str) and matches(end, dict(armed=True, exit_code=0, gpu=6, reservation_id=57))
             and finite_positive(end.get('wall_seconds')), f'{job.name}: formal producer did not complete')
        output.append(dict(worker_sha256=worker, reservation_id=book['id'], physical_gpu=book['gpu'],
                           device_uuid=book['uuid'], amp=False, tf32=False, inverse_grid_m=0.01,
                           test_grid_m=0.02, max_fragment_points=102400, geometry_files=list(GEOMETRY),
                           source_classes=core.BASE, target_classes=core.DATASETS['scpp'].classes,
                           source_head_used=False, python='3.8.20', torch='2.1.0+cu118', numpy='1.24.3'))
    output[0].update(exact_extractor_sha256=EXTRACTOR_SHA, shared_head_count=len(PINS))
    return summary, *output


def query_geometry(engine, core, ds):
    ledger = bound_json(engine, core, LEDGER, core.MATRIX_LEDGER)
    need(ledger.get('query_gt_read') is False, 'geometry ledger is not GT-free')
    previous = None
    for r in PINS:
        e = ledger['entries'][key(r)]
        scenes, data = e['query_scenes'], e['query_geometry']
        need(matches(e, dict(data_root=str(ds.root), support_sha256=engine.REGISTRATIONS[key(r)][0],
                             query_inventory_sha256=core.SCPP_GEOMETRY))
             and isinstance(scenes, list) and isinstance(data, dict) and len(scenes) == len(set(scenes)) == len(data)
             == ds.scene_count and set(scenes) == set(data) and all(ds.scene_regex.fullmatch(s) for s in scenes)
             and engine.canonical_sha(core, data) == core.SCPP_GEOMETRY,
             f'{key(r)}: invalid frozen label-free geometry inventory')
        for scene in scenes:
            need(set(data[scene]) == set(GEOMETRY) and all(set(x) == {'bytes', 'sha256'} and type(x['bytes']) is int
                 and 0 < x['bytes'] <= ds.points * 24 + core.HEADER_LIMIT + 16 and core.is_sha(x['sha256'])
                 for x in data[scene].values()), f'{scene}: invalid frozen geometry metadata')
        current = {s: data[s] for s in scenes}
        need(previous is None or (list(previous) == scenes and previous == current), 'geometry is not shared across registrations')
        previous = current
    return previous


def checked_receipt(engine, core, row, scene, points, split):
    seed = int(engine.canonical_sha(core, [core.SEED, split, scene])[:8], 16)
    need(matches(row, dict(raw_points=points, scene_seed=seed, original_mapping='inverse'))
         and all(type(row.get(k)) is int and row[k] > 0 for k in ('representatives', 'fragments', 'min_point_visits', 'max_point_visits'))
         and row['representatives'] <= points and row['min_point_visits'] <= row['max_point_visits'] <= row['fragments']
         and core.is_sha(row.get('inverse_sha256')), f'{scene}: invalid raw point-axis receipt')


def checked_query(engine, core, ds, doc, reg, expected_scenes):
    pin = engine.PINS['scpp']
    _, support_sha, _, _, _, rows, _, _ = PINS[reg]
    selected = engine.REGISTRATIONS[key(reg)][1]
    tags, extra, files = (doc[k] for k in ('inputs', 'extra', 'files'))
    source = tags.get('source_sha256')
    expected = dict(base_tags(engine, reg), exact_extractor_sha256=EXTRACTOR_SHA, selected_key_sha256=selected,
                    selected_rows=rows, support_scope=SCOPE, support_seal_sha256=support_sha,
                    query_inventory_sha256=core.SCPP_GEOMETRY, source_ledger_sha256=core.MATRIX_LEDGER,
                    source_sha256=source, raw_sgca=extra.get('raw_sgca'))
    exact(tags, expected, f'{key(reg)}: query inputs or authorized support differ')
    need(isinstance(source, dict) and all(core.is_sha(v) for v in source.values())
         and engine.canonical_sha(core, source) == pin.source_hash, 'query source recipe differs')
    exact(extra, dict(model_state_sha256=pin.state, class_order='base_first', label_dtype='uint8',
                      full_query_inventory=True, source_head_used=False, train_segment_loaded=False, query_gt_loaded=False,
                      reconstruction='native 1 cm inverse only', shared_head_count=len(PINS),
                      raw_sgca=extra.get('raw_sgca'), class_names=list(ds.class_names), raw_class_ids=list(ds.raw_ids),
                      scenes=extra.get('scenes')), f'{key(reg)}: model, label-free query or branch contract differs')
    core.check_taxonomy(extra, ds)
    engine.check_readout(core, extra, pin)
    need(set(extra['raw_sgca']) == {'ridge_relative', 'lambda_absolute', 'relative_solve_residual', 'score',
                                   'fusion', 'intercept'}, 'unknown raw SGCA receipt fields')
    axes = core.checked_axes(ds, extra['scenes'])
    need([s for s, _ in axes] == list(expected_scenes), f'{key(reg)}: axes differ from the geometry ledger order')
    names = {f'predictions/{s}.npy' for s, _ in axes}
    need(set(files) == names | {'raw_sgca.npz', 'runtime.json'}, f'{key(reg)}: query files or label boundary differ')
    for (scene, points), row in zip(axes, extra['scenes']):
        need(set(row) == AXIS_FIELDS and finite_positive(row['seconds']), f'{scene}: unknown query scene receipt')
        checked_receipt(engine, core, row, scene, points, 'val')
    return axes


def npz_arrays(core, blob, specs):
    np = core.np
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        entries = archive.infolist()
        need(len(entries) == len(specs) and {e.filename for e in entries} == {k + '.npy' for k in specs},
             'unexpected numeric NPZ members')
        for entry in entries:
            shape, want_dtype = specs[entry.filename[:-4]]
            elems = math.prod(shape)
            width = 256 if want_dtype == 'U' else np.dtype(want_dtype).itemsize
            need(0 < entry.file_size <= elems * width + core.HEADER_LIMIT + 16, 'invalid NPZ member length')
            with archive.open(entry) as f:
                got, fortran, dtype = core.npy_header(f)
                need(got == shape and not fortran and (dtype.kind == 'U' and 0 < dtype.itemsize <= width
                     if want_dtype == 'U' else dtype == np.dtype(want_dtype))
                     and f.tell() + elems * dtype.itemsize == entry.file_size, 'invalid numeric NPZ member header')
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=core.HEADER_LIMIT) as pack:
        return {k: pack[k] for k in specs}


def authorized_bank(engine, core, ds, reg, source, auth_runtime, query_scenes):
    np = core.np
    _, support_sha, ref_sha, ref_bank, entries_sha, n, chunks, rooms = PINS[reg]
    selection = engine.REGISTRATIONS[key(reg)][1]
    root = SUPPORT / 'result' / key(reg)
    doc = seal(engine, core, root, support_sha, reg, 'support')
    tags, files = doc['inputs'], doc['files']
    state = engine.PINS['scpp'].state
    ref_dir = REFERENCE / 'runs' / f'{key(reg)}_support_s{core.SEED}_a1'
    ref = bound_json(engine, core, ref_dir / 'seal.json', ref_sha)
    need(ref['files']['bank.npz'] == ref_bank and ref['inputs']['query_inventory_sha256'] == core.SCPP_GEOMETRY
         and ref['inputs']['support_sha256'] == base_tags(engine, reg)['support_sha256'], 'historical whitelist identity differs')
    ref_plan_sha = ref['files']['plan.json']
    ref_plan = bound_json(engine, core, ref_dir / 'plan.json', ref_plan_sha)
    ref_plan_payload = engine.canonical_sha(core, {k: v for k, v in ref_plan.items() if k != 'plan_sha256'})
    need(ref_plan['plan_sha256'] == ref_plan_payload and matches(ref_plan, dict(split='train', shot=5, regis=reg,
         seed=core.SEED, num_base=core.BASE, num_classes=ds.classes, registration_sha256=base_tags(engine, reg)['support_sha256'],
         registration_entries_sha256=entries_sha)) and len(ref_plan['scenes']) == len(set(ref_plan['scenes'])) == chunks,
         'historical whitelist plan payload or registration differs')
    exact(tags, dict(base_tags(engine, reg), paired_key_sha256=selection, source_sha256=source,
                     reference_seal_sha256=ref_sha, reference_bank_sha256=ref_bank, reference_plan_sha256=ref_plan_sha,
                     reference_plan_payload_sha256=ref_plan_payload), f'{key(reg)}: authorized support lineage differs')
    exact(doc['extra'], dict(model_state_sha256=state, paired_key_sha256=selection, rows=n, source_head_used=False,
                             train_segment_loaded=False, query_gt_loaded=False, query_data_read=False),
          f'{key(reg)}: non-label-free support receipt or wrong model')
    need(set(files) == {'bank.npz', 'identity.json', 'plan.json', 'runtime.json', 'support_manifest.json'}
         and {p.name for p in root.iterdir()} == set(files) | {'seal.json'}, f'{key(reg)}: support inventory differs')
    exact(bound_json(engine, core, root / 'identity.json', files['identity.json']),
          dict(inputs=tags, seed=core.SEED, model_state_sha256=state), 'support identity differs')
    exact(bound_json(engine, core, root / 'runtime.json', files['runtime.json']), auth_runtime, 'support runtime differs')
    plan = bound_json(engine, core, root / 'plan.json', files['plan.json'])
    expected = dict(version=1, split='train', shot=5, regis=reg, seed=core.SEED, num_base=core.BASE,
                    num_classes=ds.classes, registration_sha256=tags['support_sha256'], registration_entries_sha256=entries_sha,
                    scenes=sorted(ref_plan['scenes']), allowed_by_scene=ref_plan['allowed_by_scene'],
                    scene_parents=ref_plan['scene_parents'], reference_plan_sha256=ref_plan_sha)
    exact(plan, dict(expected, plan_sha256=engine.canonical_sha(core, expected)), 'Phase1 support plan differs')
    need(set(ref_plan['query_parents']) == set(query_scenes) and len(ref_plan['query_parents']) == len(query_scenes),
         'reference query exclusion inventory differs')
    manifest = bound_json(engine, core, root / 'support_manifest.json', files['support_manifest.json'])
    sites = manifest['scenes']
    exact(manifest, dict(mode='full', same_pass_checked=True, plan_sha256=plan['plan_sha256'], scenes=sites),
          'Phase1 support manifest differs')
    need(isinstance(sites, list) and len(sites) == chunks and [row['scene'] for row in sites] == plan['scenes'],
         'Phase1 support scenes are not the authorized train plan')
    bank = npz_arrays(core, engine.read_bound(core, root / 'bank.npz', files['bank.npz'], 16 * 1024**2),
                      dict(scene=((n,), 'U'), point_id=((n,), '<i8'), label=((n,), '<i8'), room=((n,), 'U'),
                           feat=((n, D), '<f4')))
    pairs = list(zip(*(bank[k].tolist() for k in ('scene', 'point_id', 'label'))))
    counts = Counter(bank['scene'].tolist())
    need(pairs == sorted(pairs) and len({(s, i) for s, i, _ in pairs}) == n
         and engine.canonical_sha(core, pairs) == selection and np.array_equal(np.unique(bank['label']), np.arange(ds.classes))
         and len(set(bank['room'])) == rooms and set(counts) == set(plan['scenes']) and np.isfinite(bank['feat']).all(),
         f'{key(reg)}: support bank keys, class axis or features differ')
    by_scene = {row['scene']: row for row in sites}
    for s, row in by_scene.items():
        check, points = row['checks'], row['raw_points']
        need(TRAIN_SCENE.fullmatch(s) and matches(row, dict(room=s[:10], raw_points=points, selected_points=counts[s],
             same_pass_checked=True, allowed_classes=plan['allowed_by_scene'][s])) and type(points) is int and points > 0
             and row['room'] == plan['scene_parents'][s] and row['room'] not in query_scenes
             and matches(check, dict(source_head_used=False, train_segment_loaded=False, query_gt_loaded=False,
                                      same_forward=True, point_id_is_raw_row=True, raw_coordinate_pair_checked=True,
                                      class_order='base_first', feature_dim=D)), f'{s}: invalid train-only support receipt')
        checked_receipt(engine, core, check, s, points, 'train')
    need(all(0 <= i < by_scene[s]['raw_points'] and y in by_scene[s]['allowed_classes'] and room == s[:10]
             for (s, i, y), room in zip(pairs, bank['room'])), 'support bank contains an unauthorized row')
    return bank, files['bank.npz']


def verify_head(engine, core, ds, directory, doc, bank, runtime):
    np = core.np
    files = doc['files']
    exact(bound_json(engine, core, directory / 'runtime.json', files['runtime.json']), runtime, 'query producer/runtime differs')
    w = npz_arrays(core, engine.read_bound(core, directory / 'raw_sgca.npz', files['raw_sgca.npz'],
                                          D * ds.classes * 8 + core.HEADER_LIMIT + 4096),
                   {'W': ((D, ds.classes), '<f8')})['W']
    x, y = bank['feat'].astype(np.float64), bank['label']
    rooms, idx = np.unique(bank['room'], return_inverse=True)
    count = np.zeros((len(rooms), ds.classes), dtype=np.int64)
    np.add.at(count, (idx, y), 1)
    rc = (count > 0).sum(0)
    need(np.all(rc > 0) and np.isfinite(w).all(), 'support classes or finite FP64 readout differ')
    a = 1.0 / (ds.classes * rc[y] * count[idx, y])
    g, h = x.T @ (x * a[:, None]), x.T @ (np.eye(ds.classes)[y] * a[:, None])
    lam = 0.01 * float(np.trace(g)) / D
    err = float(np.linalg.norm((g + np.eye(D) * lam) @ w - h) / max(float(np.linalg.norm(h)), 1e-30))
    stats = doc['extra']['raw_sgca']
    need(abs(float(a.sum()) - 1.0) < 1e-12 and math.isclose(lam, stats['lambda_absolute'], rel_tol=1e-12)
         and math.isfinite(err) and err < 1e-8, f'{directory.name}: FP64 readout does not solve the authorized support bank')


class GTGate:
    """Keep raw labels inaccessible until the complete private prediction set exists."""

    def __init__(self, protected):
        self.roots = tuple(protected)
        self.geometry = set()
        self.targets = set()
        self.reads = Counter()
        self.phase = 'preflight'
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        dataset = any(path == p or p in path.parents for p in self.roots)
        label = path.name in {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy',
                              'label.npy', 'labels.npy', 'label_ids.npy', 'semantic.npy'}
        if not (dataset or label):
            return
        writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        need(not args[2] & writes, f'dataset write rejected: {path}')
        if self.phase == 'preflight' and path in self.geometry and not label:
            return
        need(self.phase == 'scoring' and path in self.targets and not self.reads[path],
             f'GT or non-whitelisted dataset open rejected: {path}')
        self.reads[path] += 1

    def arm(self, targets, verified, expected):
        need(self.phase == 'preflight' and targets and not self.reads and verified == expected,
             'cannot unlock GT before all sealed prediction files are verified')
        self.targets = set(targets)
        self.phase = 'scoring'

    def finish(self):
        self.phase = 'closed'
        need(self.reads == Counter({p: 1 for p in self.targets}), 'GT read trace differs from official one-open-per-scene protocol')


def inverse_from_coord(np, coord):
    # Replay the pinned CenterShift and GridSample FNV rank, in legacy NumPy 1.x precision.
    # The sampled representative within each group is random; its inverse index is not.
    coord = coord.astype(np.float32, copy=True)
    lo, hi = coord.min(0), coord.max(0)
    coord -= [float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2, float(lo[2])]
    grid = np.floor(coord / np.float32(0.01)).astype(np.int64)
    grid -= grid.min(0)
    hashed = np.full(len(grid), 14695981039346656037, dtype=np.uint64)
    for i in range(3):
        hashed *= np.uint64(1099511628211)
        hashed ^= grid[:, i].astype(np.uint64)
    unique, inverse = np.unique(hashed, return_inverse=True)
    return len(unique), np.ascontiguousarray(inverse, dtype='<i8')


def geometry_inverse(engine, core, root, row, meta):
    np = core.np
    scene, n = row['scene'], row['points']
    coord = None
    for name in GEOMETRY:
        spec = meta[name]
        blob = engine.read_bound(core, root / 'val' / scene / (name + '.npy'), spec['sha256'], spec['bytes'], spec['bytes'])
        stream = io.BytesIO(blob)
        shape, _, dtype = core.npy_header(stream)
        need(shape == (n, 3) and dtype.kind in 'fiu' and stream.tell() + 3 * n * dtype.itemsize == len(blob),
             f'{scene}: geometry NPY not on the frozen raw rows: {name}')
        stream.seek(0)
        array = np.load(stream, allow_pickle=False, max_header_size=core.HEADER_LIMIT).astype(np.float32, copy=False)
        need(np.isfinite(array).all(), f'{scene}: invalid finite geometry: {name}')
        if name == 'coord':
            coord = array
    reps, inverse = inverse_from_coord(np, coord)
    need(reps == row['representatives'] and core.sha(inverse) == row['inverse_sha256'],
         f'{scene}: 1 cm raw inverse does not match the sealed receipt')
    return inverse


def prediction_payload(core, blob, size, classes, scene, inverse, representatives):
    np = core.np
    stream = io.BytesIO(blob)
    shape, fortran, dtype = core.npy_header(stream)
    need(shape == (size,) and not fortran and dtype == np.dtype('uint8') and stream.tell() + size == len(blob),
         f'{scene}: wrong branch, raw point axis, uint8 dtype or NPY length')
    # A successful whole-file SHA authenticates these same payload bytes; this is not an old argmax receipt.
    raw = memoryview(blob)[stream.tell():]
    data = np.frombuffer(raw, dtype=np.uint8)
    need(int(data.max()) < classes, f'{scene}: prediction class outside the frozen base-first axis')
    compact = np.empty(representatives, dtype=np.uint8)
    compact[inverse] = data
    for i in range(0, size, core.BLOCK):
        sl = slice(i, i + core.BLOCK)
        need(np.array_equal(compact[inverse[sl]], data[sl]), f'{scene}: labels do not follow the sealed raw inverse')
    return raw


def stage_prediction(engine, core, ds, directory, dest, row, digest, inverse):
    scene, n = row['scene'], row['points']
    blob = engine.read_bound(core, directory / (scene + '.npy'), digest, n + core.HEADER_LIMIT + 16)
    raw = prediction_payload(core, blob, n, ds.classes, scene, inverse, row['representatives'])
    core.write_exclusive(dest / (scene + '.bin'), raw)
    return core.Prediction(scene, n, scene + '.bin', core.sha(raw), n)


def validate_static_sources(engine, core, src):
    need(EXTRACTOR_SHA == engine.PINS['scpp'].worker, 'immutable extractor pin disagrees with scorer')
    verify_sha(core, STAGE / PRODUCER, PRODUCER_SHA)
    verify_sha(core, STAGE / EXTRACTOR, EXTRACTOR_SHA)
    for name, digest in src.items():
        path = SOURCE / name
        need(SOURCE in path.parents, 'audited source outside root')
        verify_sha(core, path, digest)
    verify_sha(core, MODEL / 'config.py', engine.PINS['scpp'].config)
    # Byte identity only: do not deserialize the checkpoint or import the inference stack.
    verify_sha(core, MODEL / 'model/model_best.pth', engine.PINS['scpp'].checkpoint)


def preflight(engine, core, ds, gate, snapshots):
    summary, query_runtime, support_runtime = launches(engine, core)
    inventory = query_geometry(engine, core, ds)
    gate.geometry = {ds.root / 'val' / s / (name + '.npy') for s in inventory for name in GEOMETRY}
    cases, source_map, shared, bank_shas = {}, None, None, {}
    for r in PINS:
        qdir = QUERY / 'result' / key(r)
        doc = seal(engine, core, qdir, PINS[r][0], r, 'query')
        axes = checked_query(engine, core, ds, doc, r, inventory)
        receipts = doc['extra']['scenes']
        need(shared is None or receipts == shared, 'inverse/fragment receipts are not shared across all five heads')
        shared = receipts
        source = doc['inputs']['source_sha256']
        if source_map is None:
            validate_static_sources(engine, core, source)
        need(source_map is None or source_map == source, 'source map differs across registrations')
        source_map = source
        bank, bank_shas[r] = authorized_bank(engine, core, ds, r, source, support_runtime, inventory)
        verify_head(engine, core, ds, qdir, doc, bank, query_runtime)
        pdir = core.regular_directory(qdir / 'predictions')
        names = {s + '.npy' for s, _ in axes}
        need({p.name for p in pdir.iterdir()} == names and {p.name for p in qdir.iterdir()}
             == {'seal.json', 'runtime.json', 'raw_sgca.npz', 'predictions'}, f'{key(r)}: unexpected sealed query inventory')
        snapshots[r].mkdir(mode=0o700)
        cases[r] = qdir, pdir, doc, names, []
    need(sum(row['fragments'] for row in shared) == summary['feature_fragments'], 'query fragment total differs from completion receipt')
    for i, row in enumerate(shared, 1):
        scene = row['scene']
        inverse = geometry_inverse(engine, core, ds.root, row, inventory[scene])
        for r, (_, pdir, doc, _, rows) in cases.items():
            digest = doc['files'][f'predictions/{scene}.npy']
            rows.append(stage_prediction(engine, core, ds, pdir, snapshots[r], row, digest, inverse))
        if i % 10 == 0:
            print(f'PREFLIGHT {i}/{len(shared)} geometry axes and all five predictions; GT opens=0', flush=True)
    output = []
    inverse_sha = engine.canonical_sha(core, [(r['scene'], r['representatives'], r['inverse_sha256']) for r in shared])
    pin = engine.PINS['scpp']
    for r, (qdir, pdir, doc, names, rows) in cases.items():
        need({p.name for p in pdir.iterdir()} == names, 'query prediction inventory changed during preflight')
        run = core.Run(qdir, 'seal.json', PINS[r][0], QUERY_SCHEMA, f'phase1_{key(r)}', ds, 'phase1', r,
                       pin.checkpoint, pin.state, BRANCHES, tuple(rows))
        identity = dict(config_sha256=pin.config, support_seal_sha256=PINS[r][1], support_bank_sha256=bank_shas[r],
                        registration_sha256=doc['inputs']['support_sha256'], selected_key_sha256=doc['inputs']['selected_key_sha256'],
                        support_scope=SCOPE, worker_sha256=PRODUCER_SHA, exact_extractor_sha256=EXTRACTOR_SHA,
                        query_inventory_sha256=core.SCPP_GEOMETRY, source_ledger_sha256=core.MATRIX_LEDGER,
                        ordered_scene_inverse_sha256=inverse_sha, query_summary_sha256=QUERY_SUMMARY_SHA,
                        query_launch_sha256=QUERY_LAUNCH_SHA, query_finish_sha256=QUERY_FINISH_SHA,
                        support_launch_sha256=SUPPORT_LAUNCH_SHA, support_finish_sha256=SUPPORT_FINISH_SHA,
                        sealed_prediction_hash_policy='full NPY file; raw snapshot digest is evaluator-derived')
        output.append(engine.Case(run, identity, doc['files']))
    need(not gate.reads and len(output) == len(PINS) and all(len(c.run.rows) == ds.scene_count for c in output),
         'preflight did not verify every sealed query before GT')
    return output


def selftest(engine, core, ds, gate, workspace):
    """Corrupt actual metadata in memory and exercise numeric staging on tiny fixtures."""
    import copy

    np = core.np
    done = []

    def reject(name, expected, call):
        try:
            call()
        except ValueError as e:
            need(expected in str(e) and not gate.reads and gate.phase == 'preflight', f'{name}: wrong rejection: {e}')
            done.append(name)
        else:
            raise ValueError(f'{name}: accepted invalid input')

    p = QUERY / 'result' / key(1)
    doc = seal(engine, core, p, PINS[1][0], 1, 'query')
    scenes = query_geometry(engine, core, ds)
    checked_query(engine, core, ds, doc, 1, scenes)
    reject('bad_query_seal_sha', 'SHA-256 mismatch', lambda: seal(engine, core, p, '0' * 64, 1, 'query'))
    for name, message, edit in (
        ('mismatched_authorized_support', 'authorized support', lambda d: d['inputs'].update(support_seal_sha256=PINS[2][1])),
        ('unapproved_pairing_alias', 'query inputs', lambda d: d['inputs'].update(paired_key_sha256=d['inputs']['selected_key_sha256'])),
        ('wrong_raw_axis', 'invalid raw point-axis receipt', lambda d: d['extra']['scenes'][0].update(raw_points=1)),
        ('reordered_scenes', 'not the frozen axes', lambda d: d['extra']['scenes'].reverse()),
        ('label_leakage_receipt', 'label-free query', lambda d: d['extra'].update(query_gt_loaded=True)),
        ('label_leakage_member', 'label boundary', lambda d: d['files'].update({'predictions/segment.npy': '0' * 64})),
        ('injected_branch', 'branch contract', lambda d: d['extra'].update(branches=['raw_sgca', 'unexpected'])),
    ):
        changed = copy.deepcopy(doc)
        edit(changed)
        reject(name, message, lambda: checked_query(engine, core, ds, changed, 1, scenes))

    coords = np.array([[0, 0, 0], [0, 0, 0], [0.04, 0, 0], [0.04, 0, 0]], dtype=np.float32)
    reps, inv = inverse_from_coord(np, coords)
    need(reps == 2 and inv[0] == inv[1] and inv[2] == inv[3] and inv[0] != inv[2], 'synthetic inverse groups differ')
    row = dict(scene='fixture', points=4, representatives=reps)
    good = np.array([2, 2, 1, 1], dtype=np.uint8)
    with tempfile.TemporaryDirectory(dir=workspace, prefix='selftest_') as tmp:
        tmp = Path(tmp)
        src, dst = tmp / 'pred', tmp / 'snapshot'
        src.mkdir()
        dst.mkdir()
        stream = io.BytesIO()
        np.save(stream, good, allow_pickle=False)
        blob = stream.getvalue()
        core.write_exclusive(src / 'fixture.npy', blob)
        accepted = stage_prediction(engine, core, ds, src, dst, row, core.sha(blob), inv)
        need(accepted.digest == core.sha(good) and accepted.size == len(good), 'valid snapshot digest differs')
        reject('bad_prediction_sha', 'SHA-256 mismatch',
               lambda: stage_prediction(engine, core, ds, src, dst, row, '0' * 64, inv))
        for name, data, message in (('wrong_npy_axis', good.reshape(1, 4), 'raw point axis'),
                                    ('wrong_npy_dtype', good.astype(np.int16), 'uint8 dtype'),
                                    ('scrambled_original_rows', good[[0, 2, 1, 3]], 'sealed raw inverse')):
            stream = io.BytesIO()
            np.save(stream, data, allow_pickle=False)
            reject(name, message, lambda: prediction_payload(core, stream.getvalue(), 4, ds.classes, 'fixture', inv, reps))
        fake = tmp / 'segment.npy'
        reject('incomplete_fifth_registration_barrier', 'before all sealed prediction',
               lambda: gate.arm([fake], len(PINS) * ds.scene_count - 1, len(PINS) * ds.scene_count))
        reject('premature_gt_open', 'dataset open rejected', lambda: fake.open('rb'))
    print(json.dumps(dict(status='selftest_passed', rejected=done, positive_snapshot=True, gt_files_opened=0)), flush=True)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with -I -B')
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'require an empty CUDA_VISIBLE_DEVICES')
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--workspace', type=Path, required=True, help='new, private work directory on /chencen005')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--selftest', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    engine, core = load_cpu()
    ds = core.DATASETS['scpp']
    workspace = core.regular_directory(a.workspace)
    need(workspace.parent == USER and workspace.name.startswith('hcis_phase1_scpp_sealed_cpu_')
         and workspace.stat().st_uid == os.getuid() and workspace.stat().st_mode & 0o077 == 0,
         'workspace must be private to the evaluator on /chencen005')
    need(STAGE.stat().st_uid == os.getuid() and STAGE.stat().st_mode & 0o077 == 0, 'sealed stage must be private to its owner')
    out = workspace / 'result'
    need(not os.path.lexists(out), 'the evaluation result directory must be new')
    gate = GTGate((core.ROOT, Path('/datasets/public')))
    if a.selftest:
        selftest(engine, core, ds, gate, workspace)
        return
    with tempfile.TemporaryDirectory(dir=workspace, prefix='verified_predictions_') as tmp:
        snapshots = {r: Path(tmp) / key(r) for r in PINS}
        cases = preflight(engine, core, ds, gate, snapshots)
        verified = sum(len(c.run.rows) for c in cases)
        print(json.dumps(dict(status='predictions_verified', registrations=list(PINS), scenes=ds.scene_count,
                              prediction_files=verified, geometry_files=len(gate.geometry), gt_files_opened=0)), flush=True)
        if a.preflight_only:
            return
        runs = [c.run for c in cases]
        targets = [ds.root / 'val' / row.scene / ds.label_file for row in runs[0].rows]
        gate.arm(targets, verified, len(PINS) * ds.scene_count)
        try:
            coverage, matrices = core.score_verified(runs, [snapshots[r] for r in PINS])
        except BaseException:
            gate.phase = 'closed'
            raise
        gate.finish()
    shas = {ENTRY.name: core.sha(ENTRY.read_bytes()), ENGINE: ENGINE_SHA, 'evaluate_multihead_matrix.py': engine.CORE_SHA256}
    digest = engine.publish(core, out, cases, coverage, matrices, EVAL_SCHEMA, shas, None)
    print(json.dumps(dict(status='completed', output=str(out), evaluation_seal_sha256=digest,
                          gt_files_opened=sum(gate.reads.values()))), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        sys.exit(f'Phase1 ScanNet++ sealed CPU evaluation rejected: {exc}')
