#!/usr/bin/env python3
"""Read-only independent audit of ScanNet++ support banks and select stage.

No project module is imported.  Every check is re-implemented from the
protocol text.  Reads only; never writes to the remote filesystem.
Emits one JSON object per line; the final line is the aggregate.
"""
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109')
REPO = Path('/duqifei/duqifei/fewshot/HOP3D')
DATA = Path('/datasets/public/ScanNetpp')
TRAIN = 'train_grid1mm_chunk6x6_stride3x3'

RAW_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45,
           16, 81, 48, 7, 27, 61, 28, 18, 37, 24, 38, 76)
RAW2CLASS = {r: i for i, r in enumerate(RAW_IDS)}
LOOKUP = np.full(100, -1, dtype=np.int64)
for _c, _r in enumerate(RAW_IDS):
    LOOKUP[_r] = _c
C = 30
NB = 12
LAMBDAS = (0.01, 0.1, 1.0)
ALPHAS = (0.05, 0.1, 0.2, 0.4)
KEYS = ['scpp_k%d_r%d' % (k, r) for k in (1, 5) for r in range(1, 6)]

LOCAL_EXPECT = {
    'scannetpp_raw/support.py': '46573ad25640f12305bcba439c6e263898fccf80658d008144b46c7abfb548ca',
    'scannetpp_raw/feature_io.py': '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63',
    'scannetpp_raw/source_io.py': '06c9bee27609797ba59355a73d071b771f4c98ed657421320067993d112d3c82',
    'scannetpp_raw/operators.py': 'da1120a7d8c9c001fcee5172ed9d2247cb0ac6d3e7432673361c578ae08340d6',
    'scannetpp_raw/run.py': '693d4147ddb34a24e17fd7b92b0efcf31a99f78079626b9687035f038f0649bf',
    'scannetpp_raw/evaluate.py': '500dcf979002fc9f556b250660d2915c834a9c8c5e18918dd392678810623c0c',
    'scannetpp_raw/common.py': '253ca52b0e154fe668ecca0888e34af816008dfb9793bd1549e5bd58626d96c2',
    'scannetpp_raw/dispatch.py': '5e25d0e81bb880f35d11e15a265ec48cde3cb9d5ca5e28ceee9221389f9b3408',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_json(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
        allow_nan=False).encode('utf-8')).hexdigest()


def load_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def verify_seal(folder, expected=None):
    folder = Path(folder)
    path = folder / 'seal.json'
    actual = sha(path)
    seal = load_json(path)
    problems = []
    if expected is not None and actual != expected:
        problems.append('seal sha mismatch %s != %s' % (actual, expected))
    if seal.get('schema_version') != 1 or seal.get('status') != 'complete':
        problems.append('incomplete seal')
    files = seal.get('files') or {}
    if not isinstance(files, dict) or not files:
        problems.append('empty seal files')
    for rel, digest in files.items():
        member = (folder / rel).resolve()
        if not member.is_file() or member.is_symlink() or folder.resolve() not in member.parents:
            problems.append('unsafe member ' + rel)
            continue
        if sha(member) != digest:
            problems.append('member sha mismatch ' + rel)
    return seal, actual, problems


def weights(y, g, classes=C):
    w = np.zeros(len(y), dtype=np.float64)
    for cls in range(classes):
        rows = np.flatnonzero(y == cls)
        if rows.size == 0:
            raise ValueError('missing class %d in training rows' % cls)
        uniq, inv, cnt = np.unique(g[rows], return_inverse=True, return_counts=True)
        w[rows] = 1.0 / (classes * len(uniq) * cnt[inv])
    if abs(float(w.sum()) - 1.0) > 1e-12:
        raise ValueError('weights do not sum to one')
    return w


def gram_rhs(x, y, g, classes=C):
    w = weights(y, g, classes)
    onehot = np.zeros((len(y), classes), dtype=np.float64)
    onehot[np.arange(len(y)), y] = 1.0
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (onehot * w[:, None])
    return gram, rhs, float(np.trace(gram))


def solve(gram, rhs, trace, lam):
    penalty = float(lam) * trace / 256.0
    system = gram + penalty * np.eye(gram.shape[0], dtype=np.float64)
    beta = np.linalg.solve(system, rhs)
    residual = float(np.linalg.norm(system @ beta - rhs) /
                     max(np.linalg.norm(rhs), 1e-30))
    return beta, penalty, residual


def temperature_fit(scores, y, w):
    centered = scores - scores.max(axis=1, keepdims=True)

    def objective(inverse):
        scaled = centered * inverse
        exponent = np.exp(scaled)
        normaliser = exponent.sum(axis=1, dtype=np.float64)
        true = centered[np.arange(len(centered)), y]
        loss = float(np.sum(w * (np.log(normaliser) - inverse * true), dtype=np.float64))
        expected = (exponent * centered).sum(axis=1, dtype=np.float64) / normaliser
        derivative = float(np.sum(w * (expected - true), dtype=np.float64))
        return loss, derivative

    before, _ = objective(1.0)
    _, lower = objective(1e-4)
    _, upper = objective(1e4)
    lo, hi = 1e-4, 1e4
    if lower >= 0:
        inverse, boundary, iterations = lo, 'lower', 0
    elif upper <= 0:
        inverse, boundary, iterations = hi, 'upper', 0
    else:
        for _ in range(80):
            midpoint = lo + (hi - lo) / 2.0
            _, derivative = objective(midpoint)
            if derivative > 0:
                hi = midpoint
            else:
                lo = midpoint
        inverse, boundary, iterations = lo + (hi - lo) / 2.0, 'interior', 80
    after, final = objective(inverse)
    return dict(temperature=1.0 / inverse, inverse_temperature=inverse,
                nll_before_T1=before, nll_after=after,
                derivative_lower=lower, derivative_upper=upper,
                derivative_final=final, bracket=dict(initial=[1e-4, 1e4], final=[lo, hi]),
                boundary=boundary, iterations=iterations)


def mix(p0, scores, temp, alpha):
    centered = scores - scores.max(axis=1, keepdims=True)
    exponent = np.exp(centered / float(temp))
    distribution = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
    mixed = (1.0 - float(alpha)) * p0 + float(alpha) * distribution
    return mixed / mixed.sum(axis=1, keepdims=True, dtype=np.float64)


def nll(prob, y, w):
    selected = prob[np.arange(len(prob)), y]
    return float(np.sum(-np.log(selected) * w, dtype=np.float64))


def run_key(key, ledger, manifest, manifest_sha, bundle_check):
    entry = ledger[key]
    shot, regis = int(entry['shot']), int(entry['regis'])
    support_dir = ROOT / 'runs' / ('%s_support_s20261106_a1' % key)
    select_dir = ROOT / 'runs' / ('%s_select_s20261106_a1' % key)
    support_job = ROOT / 'jobs' / ('%s_support_s20261106_a1' % key)
    select_job = ROOT / 'jobs' / ('%s_select_s20261106_a1' % key)
    problems = []

    support_seal, support_sha, p = verify_seal(support_dir)
    problems += p
    select_seal, select_sha, p = verify_seal(select_dir)
    problems += p
    support_state = load_json(support_job / 'state.json')
    select_state = load_json(select_job / 'state.json')
    launch_s = load_json(support_job / 'launch.json')
    launch_l = load_json(select_job / 'launch.json')

    # ---- seal chain -------------------------------------------------------
    chain = dict(
        support_seal_sha256=support_sha, select_seal_sha256=select_sha,
        select_extra_support=select_seal.get('extra', {}).get('support_seal_sha256'),
        validate_support=select_seal.get('extra', {}).get('support_seal_sha256') == support_sha,
        support_job_seal=support_state.get('seal_sha256'),
        support_job_ok=(support_state.get('status') == 'complete' and support_state.get('returncode') == 0
                        and support_state.get('seal_sha256') == support_sha),
        select_job_seal=select_state.get('seal_sha256'),
        select_job_ok=(select_state.get('status') == 'complete' and select_state.get('returncode') == 0
                       and select_state.get('seal_sha256') == select_sha),
    )
    if not chain['validate_support']:
        problems.append('select seal extra does not point at support seal')

    def argv_map(launch):
        a = launch.get('argv') or []
        out = {}
        for i, item in enumerate(a):
            if isinstance(item, str) and item.startswith('--') and i + 1 < len(a):
                out[item] = a[i + 1]
        return out

    av_s, av_l = argv_map(launch_s), argv_map(launch_l)
    chain['support_argv_stage'] = av_s.get('--stage')
    chain['support_argv_gpu'] = av_s.get('--gpu')
    chain['select_argv_stage'] = av_l.get('--stage')
    chain['select_argv_gpu'] = av_l.get('--gpu')
    chain['select_argv_input_dir'] = av_l.get('--input-dir')
    chain['select_argv_input_seal'] = av_l.get('--input-seal-sha256')
    chain['select_input_dir_ok'] = (Path(av_l.get('--input-dir', '')).resolve() == support_dir.resolve())
    chain['select_input_seal_ok'] = (av_l.get('--input-seal-sha256') == support_sha)
    chain['select_out_ok'] = (Path(av_l.get('--out-dir', '')).resolve() == select_dir.resolve())
    chain['manifest_sha_ok'] = (av_s.get('--manifest-sha256') == manifest_sha
                                and av_l.get('--manifest-sha256') == manifest_sha)
    if not (chain['select_input_dir_ok'] and chain['select_input_seal_ok']):
        problems.append('select launch argv input chain mismatch')

    ledger_sha = sha(ROOT / 'plans_v1/source_ledger.json')
    expected_inputs = dict(
        key=key, dataset=entry['dataset'], shot=shot, regis=regis,
        manifest_sha256=manifest_sha, ledger_sha256=ledger_sha,
        config_sha256=entry['config_sha256'], checkpoint_sha256=entry['checkpoint_sha256'],
        support_sha256=entry['support_sha256'], source_sha256=entry['source_sha256'],
        query_inventory_sha256=entry['query_inventory_sha256'])
    chain['support_inputs_ok'] = (support_seal.get('inputs') == expected_inputs)
    chain['select_inputs_ok'] = (select_seal.get('inputs') == expected_inputs)
    chain['manifest_sha_matches_file'] = (manifest_sha == sha(ROOT / 'plans_v1/manifest.json'))
    chain['ledger_sha_matches_file'] = (sha(ROOT / 'plans_v1/source_ledger.json')
                                        == manifest['ledger_sha256'])
    chain['protocol_sha_matches_file'] = (sha(ROOT / 'protocol_v1.md') == manifest['protocol_sha256'])
    chain['bundle_local_mismatch'] = bundle_check
    if not (chain['support_inputs_ok'] and chain['select_inputs_ok']):
        problems.append('seal inputs differ from ledger-derived identity')

    # ---- file identity ----------------------------------------------------
    identity = {}
    for name in ('support', 'config'):
        path = Path(entry[name + '_path'])
        ok = path.is_file() and sha(path) == entry[name + '_sha256']
        identity[name + '_sha_ok'] = bool(ok)
        if not ok:
            problems.append(name + ' sha mismatch')
    ckpt = Path(entry['checkpoint_path'])
    identity['checkpoint_size_ok'] = (ckpt.is_file()
                                      and ckpt.stat().st_size == entry['checkpoint_bytes'])
    identity['checkpoint_rehashed'] = False
    recomputed_inventory = hashlib.sha256(json.dumps(
        entry['query_geometry'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    identity['query_inventory_ok'] = (recomputed_inventory == entry['query_inventory_sha256'])
    if not identity['query_inventory_ok']:
        problems.append('query inventory sha mismatch')

    # ---- bank -------------------------------------------------------------
    bank = load_npz(support_dir / 'bank.npz')
    fields = {'scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0'}
    schema = dict(fields=sorted(bank), exact_fields=(set(bank) == fields))
    if set(bank) != fields:
        problems.append('bank schema mismatch')
    scenes = bank['scene'].astype(str)
    ids = bank['point_id'].astype(np.int64)
    coord = bank['coord']
    feat = bank['feat']
    label = bank['label'].astype(np.int64)
    room = bank['room'].astype(str)
    p0 = bank['p0']
    n = len(label)
    schema.update(n=int(n), scene_dtype=str(bank['scene'].dtype), point_dtype=str(ids.dtype),
                  coord_shape=list(coord.shape), coord_dtype=str(coord.dtype),
                  feat_shape=list(feat.shape), feat_dtype=str(feat.dtype),
                  label_dtype=str(label.dtype), room_dtype=str(bank['room'].dtype),
                  p0_shape=list(p0.shape), p0_dtype=str(p0.dtype))
    for name, arr in (('coord', coord), ('feat', feat), ('p0', p0)):
        if not np.isfinite(arr).all():
            problems.append('nonfinite ' + name)
    p0sum = p0.sum(axis=1, dtype=np.float64)
    schema['p0_sum_max_abs_dev'] = float(np.max(np.abs(p0sum - 1.0)))
    if schema['p0_sum_max_abs_dev'] > 1e-5:
        problems.append('p0 rows are not normalised')
    if label.min() < 0 or label.max() >= C:
        problems.append('label outside [0,29]')
    schema['label_min'], schema['label_max'] = int(label.min()), int(label.max())
    schema['class_coverage'] = sorted(set(label.tolist()))

    # room == parent(scene); one room per scene
    parents = np.array([s.rsplit('_', 1)[0].lower() for s in scenes], dtype=object)
    schema['room_vs_parent_mismatch'] = int(np.sum(np.array(room.tolist(), dtype=object) != parents))
    scene_rooms = {}
    for s, r in zip(scenes.tolist(), room.tolist()):
        scene_rooms.setdefault(s, set()).add(r)
    schema['scenes_with_multiple_rooms'] = sorted(s for s, v in scene_rooms.items() if len(v) != 1)

    # duplicates
    keys2 = list(zip(scenes.tolist(), ids.tolist()))
    keys3 = list(zip(scenes.tolist(), ids.tolist(), label.tolist()))
    schema['duplicate_scene_point'] = int(len(keys2) - len(set(keys2)))
    schema['duplicate_scene_point_class'] = int(len(keys3) - len(set(keys3)))

    # ---- plan -------------------------------------------------------------
    plan = load_json(support_dir / 'plan.json')
    plan_body = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    plan_ok = sha_json(plan_body) == plan['plan_sha256']
    if not plan_ok:
        problems.append('plan hash mismatch')
    plan_info = dict(hash_ok=bool(plan_ok), shot=plan['shot'], regis=plan['regis'],
                     seed=plan['seed'], scenes=len(plan['scenes']),
                     query_parents=len(plan['query_parents']),
                     query_parents_match=(sorted(plan['query_parents']) == sorted(set(entry['query_scenes']))),
                     scene_parents_match=all(
                         len(r) == 1 and plan['scene_parents'].get(s) == next(iter(r))
                         for s, r in scene_rooms.items()))
    if not plan_info['query_parents_match']:
        problems.append('plan query_parents differ from val inventory')
    if not plan_info['scene_parents_match']:
        problems.append('plan scene_parents differ from bank room')

    allowed = plan['allowed_by_scene']
    plan_scene_set = set(plan['scenes'])
    bank_scene_set = set(scenes.tolist())
    plan_info['bank_scenes_subset_of_plan'] = bank_scene_set <= plan_scene_set

    # ---- registration txt -------------------------------------------------
    txt_path = Path(entry['support_path'])
    lines = txt_path.read_text(encoding='utf-8').splitlines()
    registered = set()
    by_class = {c: set() for c in range(NB, C)}
    txt_bad = []
    for lineno, line in enumerate(lines, 1):
        parts = line.split('\t')
        if len(parts) != 2 or not parts[0].isdigit():
            txt_bad.append(lineno)
            continue
        raw_id = int(parts[0])
        cls = RAW2CLASS.get(raw_id)
        if cls is None or cls < NB:
            txt_bad.append(lineno)
            continue
        prefix = TRAIN + '/'
        if not parts[1].startswith(prefix):
            txt_bad.append(lineno)
            continue
        chunk = parts[1][len(prefix):]
        registered.add((chunk, cls))
        by_class[cls].add(chunk)
    reg_info = dict(bad_lines=txt_bad[:10], bad_line_count=len(txt_bad),
                    registered_pairs=len(registered), total_lines=len(lines),
                    classes_present=sorted(c for c, v in by_class.items() if v),
                    coverage_ok=all(len(v) == shot for v in by_class.values()),
                    per_class_min=min(len(v) for v in by_class.values()),
                    per_class_max=max(len(v) for v in by_class.values()))
    if txt_bad or not reg_info['coverage_ok']:
        problems.append('registration txt malformed or wrong shot coverage')

    novel_mask = label >= NB
    base_mask = ~novel_mask
    unauthorized = []
    for s, c in zip(scenes[novel_mask].tolist(), label[novel_mask].tolist()):
        if (s, c) not in registered:
            unauthorized.append([s, c])
    reg_info['novel_rows'] = int(novel_mask.sum())
    reg_info['novel_unauthorized_rows'] = len(unauthorized)
    reg_info['novel_unauthorized_examples'] = unauthorized[:5]
    if unauthorized:
        problems.append('novel bank rows not in registration')
    allowed_violation = []
    for s, c in zip(scenes.tolist(), label.tolist()):
        if s not in allowed or c not in allowed[s]:
            allowed_violation.append([s, c])
    reg_info['allowed_by_scene_violations'] = len(allowed_violation)
    reg_info['allowed_by_scene_examples'] = allowed_violation[:5]

    # ---- actual segment column-0 correspondence ---------------------------
    raw_points = {row['scene']: row['raw_points'] for row in load_json(
        support_dir / 'support_manifest.json')['scenes']}
    seg_report = dict(scenes_checked=0, rows_checked=0, label_mismatch=0,
                      rawpoint_mismatch=[], coord_rows_mismatch=[],
                      raw_min=10**9, raw_max=-10**9, examples=[])
    order = np.argsort(ids, kind='stable')
    for scene in sorted(set(scenes.tolist())):
        idx = np.flatnonzero(scenes == scene)
        seg_path = DATA / TRAIN / scene / 'segment.npy'
        coord_path = DATA / TRAIN / scene / 'coord.npy'
        seg = np.load(str(seg_path), mmap_mode='r')
        if seg.ndim != 2 or seg.shape[1] < 1:
            seg_report['rawpoint_mismatch'].append([scene, 'shape', list(seg.shape)])
            continue
        if int(seg.shape[0]) != int(raw_points.get(scene, -1)):
            seg_report['rawpoint_mismatch'].append([scene, int(seg.shape[0]), raw_points.get(scene)])
        cshape = np.load(str(coord_path), mmap_mode='r').shape
        if int(cshape[0]) != int(seg.shape[0]):
            seg_report['coord_rows_mismatch'].append([scene, int(cshape[0]), int(seg.shape[0])])
        vals = np.asarray(seg[ids[idx], 0]).astype(np.int64)
        seg_report['raw_min'] = min(seg_report['raw_min'], int(vals.min()))
        seg_report['raw_max'] = max(seg_report['raw_max'], int(vals.max()))
        clipped = np.clip(vals, 0, 99)
        mapped = np.where(vals >= 0, LOOKUP[clipped], -1)
        bad = mapped != label[idx]
        if int(bad.sum()):
            seg_report['label_mismatch'] += int(bad.sum())
            for j in np.flatnonzero(bad)[:3]:
                seg_report['examples'].append([scene, int(ids[idx][j]), int(vals[j]),
                                               int(label[idx][j]), int(mapped[j])])
        seg_report['scenes_checked'] += 1
        seg_report['rows_checked'] += int(len(idx))
        del seg
    if seg_report['label_mismatch'] or seg_report['rawpoint_mismatch'] or seg_report['coord_rows_mismatch']:
        problems.append('segment column-0 / point_id mismatch')

    # ---- class statistics -------------------------------------------------
    stats = load_json(support_dir / 'support_manifest.json')['class_statistics']
    per_class = {}
    stat_mismatch = []
    for cls in range(C):
        mask = label == cls
        got = dict(points=int(mask.sum()),
                   groups=int(len(set(room[mask].tolist()))),
                   support_scans=int(len(set(scenes[mask].tolist()))))
        per_class[str(cls)] = got
        want = stats.get(str(cls))
        if want is None or {k: int(want[k]) for k in ('points', 'groups', 'support_scans')} != got:
            stat_mismatch.append([cls, got, want])
    if stat_mismatch:
        problems.append('class statistics differ from manifest')
    base_rooms = {c: per_class[str(c)]['groups'] for c in range(NB)}
    base_two_parents_ok = all(v == 2 for v in base_rooms.values())
    novel_scenes = {c: per_class[str(c)]['support_scans'] for c in range(NB, C)}
    novel_shot_ok = all(v == shot for v in novel_scenes.values())
    novel_rooms = {c: per_class[str(c)]['groups'] for c in range(NB, C)}
    base_room_set = set(room[base_mask].tolist())
    novel_room_set = set(room[novel_mask].tolist())
    class_block = dict(per_class=per_class, manifest_mismatch=stat_mismatch[:5],
                       base_rooms=base_rooms, base_two_parents_ok=base_two_parents_ok,
                       novel_scenes=novel_scenes, novel_shot_ok=novel_shot_ok,
                       novel_rooms=novel_rooms,
                       novel_rooms_min=min(novel_rooms.values()),
                       novel_rooms_max=max(novel_rooms.values()),
                       base_rooms_total=len(base_room_set),
                       novel_rooms_total=len(novel_room_set),
                       base_novel_room_overlap=sorted(base_room_set & novel_room_set),
                       min_points=min(v['points'] for v in per_class.values()))
    if not base_two_parents_ok:
        problems.append('a base class does not have exactly two physical parents')
    if not novel_shot_ok:
        problems.append('a novel class does not cover exactly shot scenes')

    # ---- patch budget -----------------------------------------------------
    budget_mismatch = []
    for cls_text, budgets in plan['class_budgets'].items():
        cls = int(cls_text)
        if set(budgets) != set(plan['class_scenes'][cls_text]):
            budget_mismatch.append([cls, 'scene_set'])
        if sum(int(v) for v in budgets.values()) != 8:
            budget_mismatch.append([cls, 'sum', sum(int(v) for v in budgets.values())])
        for scene, value in budgets.items():
            if plan['scene_budgets'].get(scene, {}).get(cls_text) != value:
                budget_mismatch.append([cls, scene, 'scene_budgets'])
    coverage_bad = []
    manifest_scenes = {row['scene']: row for row in load_json(
        support_dir / 'support_manifest.json')['scenes']}
    for scene, row in manifest_scenes.items():
        for cls_text, cov in row['coverage'].items():
            cls = int(cls_text)
            got = int(np.sum((scenes == scene) & (label == cls)))
            if got != int(cov['unique_points']):
                coverage_bad.append([scene, cls, got, cov['unique_points']])
            if int(cov['patches']) > int(plan['class_budgets'][cls_text][scene]):
                coverage_bad.append([scene, cls, 'patches_exceed_budget'])
            if int(cov['unique_points']) > int(cov['patches']) * 16:
                coverage_bad.append([scene, cls, 'points_exceed_patch_capacity'])
    budget_block = dict(mismatch=budget_mismatch[:5], coverage_mismatch=coverage_bad[:5],
                        per_class_sum=sorted({int(k): sum(int(v) for v in b.values())
                                              for k, b in plan['class_budgets'].items()}.items()))

    # ---- folds ------------------------------------------------------------
    oof = load_npz(select_dir / 'oof.npz')
    saved_folds = oof['fold_ids']
    if shot == 1:
        recomputed = np.empty(n, dtype=np.int64)
        for cls in range(C):
            ix = np.flatnonzero(label == cls)
            order_c = np.lexsort((ids[ix], scenes[ix], coord[ix, 2], coord[ix, 1], coord[ix, 0]))
            recomputed[ix[order_c]] = np.arange(len(ix)) * 2 // len(ix)
        folds_match = bool(np.array_equal(recomputed.astype(np.int64), saved_folds.astype(np.int64)))
        fold_info = dict(strategy='point_split', matches_saved=folds_match,
                         sizes=[int(np.sum(recomputed == f)) for f in (0, 1)],
                         per_class_balance=all(
                             sorted(set(recomputed[label == c].tolist())) == [0, 1]
                             for c in range(C)))
        split = recomputed
        if not folds_match:
            problems.append('1-shot fold ids differ from saved oof')
    else:
        split = room
        folds_match = (room.tolist() == [str(x) for x in saved_folds.tolist()])
        fold_info = dict(strategy='physical_group_loo', matches_saved=folds_match,
                         groups=int(len(set(room.tolist()))),
                         per_class_groups_min=min(len(set(room[label == c].tolist())) for c in range(C)))
        if not folds_match:
            problems.append('5-shot fold ids differ from bank room')
    selection = load_json(select_dir / 'selection.json')
    fold_info['saved_fold_count'] = selection['fold_count']
    fold_info['saved_fit_count'] = selection['fit_count']
    fold_info['fold_count_ok'] = int(selection['fold_count']) == int(len(set(split.tolist())))
    fold_info['fit_count_ok'] = int(selection['fit_count']) == 3 * int(len(set(split.tolist())))
    if not (fold_info['fold_count_ok'] and fold_info['fit_count_ok']):
        problems.append('selection fold/fit count mismatch')

    # ---- independent final B and OOF --------------------------------------
    x = feat.astype(np.float64)
    y = label.astype(np.int64)
    g = np.array(room.tolist(), dtype=object)
    gram, rhs, trace = gram_rhs(x, y, g)
    models = load_npz(select_dir / 'models.npz')
    saved_b = models['B'].astype(np.float64)
    lam = selection['lambda_rel']
    final_block = dict(selected_lambda=lam, saved_lambda_abs=selection['final']['lambda_abs'],
                       saved_residual=selection['final']['residual'])
    if lam is not None:
        beta, penalty, residual = solve(gram, rhs, trace, lam)
        diff = np.abs(beta - saved_b)
        final_block.update(recomputed_lambda_abs=penalty, recomputed_residual=residual,
                           b_max_abs_diff=float(diff.max()),
                           b_rel_fro=float(np.linalg.norm(beta - saved_b) / max(np.linalg.norm(saved_b), 1e-30)),
                           lambda_abs_rel_diff=float(abs(penalty - selection['final']['lambda_abs'])
                                                     / max(abs(selection['final']['lambda_abs']), 1e-30)))
        if final_block['b_max_abs_diff'] > 1e-8:
            problems.append('recomputed final B differs from models.npz')
    else:
        final_block.update(recomputed_lambda_abs=None, recomputed_residual=None, note='alpha=0')

    saved_scores = {0.01: oof['score_001'].astype(np.float64),
                    0.1: oof['score_01'].astype(np.float64),
                    1.0: oof['score_1'].astype(np.float64)}
    scores = {v: np.empty((n, C), dtype=np.float64) for v in LAMBDAS}
    fold_solves = 0
    fold_errors = []
    for fold in np.unique(split):
        keep = split != fold
        held = np.flatnonzero(~keep)
        try:
            gk, qk, tk = gram_rhs(x[keep], y[keep], g[keep])
        except ValueError as exc:
            fold_errors.append([str(fold), str(exc)])
            continue
        for value in LAMBDAS:
            beta, _, _ = solve(gk, qk, tk, value)
            scores[value][held] = x[held] @ beta
            fold_solves += 1
    oof_block = dict(fold_solves=fold_solves, fold_errors=fold_errors[:3],
                     max_abs_diff={str(v): float(np.max(np.abs(scores[v] - saved_scores[v])))
                                   for v in LAMBDAS})
    if any(v > 1e-8 for v in oof_block['max_abs_diff'].values()):
        problems.append('recomputed OOF scores differ from oof.npz')

    # ---- temperature, candidates, selection ------------------------------
    p0f = p0.astype(np.float64)
    w = weights(y, g)
    baseline = nll(p0f, y, w)
    temps = {v: temperature_fit(scores[v], y, w) for v in LAMBDAS}
    grid = [dict(lambda_rel=None, temperature=None, alpha=0.0, nll=baseline)]
    curves = {}
    for value in LAMBDAS:
        temp = temps[value]['temperature']
        curve = []
        for alpha in ALPHAS:
            value_nll = nll(mix(p0f, scores[value], temp, alpha), y, w)
            grid.append(dict(lambda_rel=value, temperature=temp, alpha=alpha, nll=value_nll))
            curve.append([alpha, value_nll])
        nlls = [row[1] for row in curve]
        curves[str(value)] = dict(
            curve=curve,
            monotone_decreasing=all(nlls[i] > nlls[i + 1] for i in range(len(nlls) - 1)),
            min_at_upper=(min(nlls) == nlls[-1]),
            upper_minus_min=float(min(nlls) - min(nlls[-1], min(nlls[:-1])) if len(nlls) > 1 else 0.0))
    minimum = min(row['nll'] for row in grid)
    tied = [row for row in grid if row['nll'] <= minimum + 1e-12]
    winner = min(tied, key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0.0)))
    if baseline - winner['nll'] <= 1e-12:
        winner = grid[0]
    saved_temp = {k: v['temperature'] for k, v in selection['temp_by_lambda'].items()}
    compare = dict(
        lambda_rel=(winner['lambda_rel'], selection['lambda_rel']),
        alpha=(winner['alpha'], selection['alpha']),
        temperature=(winner['temperature'], selection['temperature']),
        baseline_nll=(baseline, selection['baseline_nll']),
        selected_nll=(winner['nll'], selection['selected_nll']),
        improvement=(baseline - winner['nll'], selection['improvement']),
        grid_max_abs_diff=float(max(abs(a['nll'] - b['nll'])
                                    for a, b in zip(grid, selection['grid']))),
        temp_max_abs_diff=float(max(abs(temps[v]['temperature'] - saved_temp[str(v)])
                                    for v in LAMBDAS)),
        boundary={str(v): [temps[v]['boundary'], selection['temp_by_lambda'][str(v)]['boundary']]
                  for v in LAMBDAS},
        iterations={str(v): [temps[v]['iterations'], selection['temp_by_lambda'][str(v)]['iterations']]
                    for v in LAMBDAS},
    )
    selection_ok = (compare['lambda_rel'][0] == compare['lambda_rel'][1]
                    and compare['alpha'][0] == compare['alpha'][1]
                    and abs(compare['baseline_nll'][0] - compare['baseline_nll'][1]) <= 1e-9
                    and abs(compare['selected_nll'][0] - compare['selected_nll'][1]) <= 1e-9
                    and compare['grid_max_abs_diff'] <= 1e-9
                    and compare['temp_max_abs_diff'] <= 1e-9)
    if not selection_ok:
        problems.append('recomputed selection differs from selection.json')

    # ---- score scale (factual, no interpretation) -------------------------
    def margins(s):
        part = np.sort(s, axis=1)
        top2 = part[:, -1] - part[:, -2]
        return dict(median_top2_margin=float(np.median(top2)),
                    p10_top2_margin=float(np.percentile(top2, 10)))
    scale = {str(v): dict(oof=margins(scores[v]), saved_oof=margins(saved_scores[v])) for v in LAMBDAS}
    if lam is not None:
        scale['final_refit'] = margins(x @ saved_b)

    # ---- alpha boundary / OOF-transfer facts ------------------------------
    boundary_rows = sum(1 for v in LAMBDAS if selection['temp_by_lambda'][str(v)]['boundary'] != 'interior')
    alpha_boundary = sum(1 for v in LAMBDAS if curves[str(v)]['min_at_upper'])
    notes = dict(
        alpha_grid=sorted(ALPHAS), alpha_selected=selection['alpha'],
        alpha_is_upper_bound=(selection['alpha'] == ALPHAS[-1]),
        per_lambda_min_at_upper=alpha_boundary,
        temperature_boundary={str(v): selection['temp_by_lambda'][str(v)]['boundary'] for v in LAMBDAS},
        temperature_non_interior=boundary_rows,
        statement='boundary optimum is a property of the pre-registered grid; '
                  'it is not evidence that selection fails or that NLL is monotone outside the grid. '
                  'OOF-to-full-refit temperature transfer is a standard procedure; the scale rows are '
                  'measurements only, not a claim of harm.')

    # ---- train parents vs val --------------------------------------------
    if '_global_parents' in run_key.cache:
        train_parents, val_scenes = run_key.cache['_global_parents']
    else:
        train_parents = set()
        for name in os.listdir(str(DATA / TRAIN)):
            if len(name) > 11 and name[10] == '_' and name[11:].isdigit():
                train_parents.add(name.rsplit('_', 1)[0].lower())
        val_scenes = {n for n in os.listdir(str(DATA / 'val'))
                      if len(n) == 10 and all(ch in '0123456789abcdef' for ch in n.lower())}
        run_key.cache['_global_parents'] = (train_parents, val_scenes)
    overlap = sorted(train_parents & val_scenes)
    global_block = dict(train_chunk_dirs=sum(1 for n in os.listdir(str(DATA / TRAIN))),
                        train_parents=len(train_parents), val_scenes=len(val_scenes),
                        parent_overlap=overlap[:20], parent_overlap_count=len(overlap),
                        bank_scene_val_overlap=sorted(bank_scene_set & val_scenes),
                        bank_room_val_overlap=sorted(set(room.tolist()) & val_scenes))
    if overlap:
        problems.append('train parent overlaps a val scene')
    if global_block['bank_scene_val_overlap'] or global_block['bank_room_val_overlap']:
        problems.append('bank scene/room overlaps val')

    return dict(type='key', key=key, shot=shot, regis=regis, problems=problems,
                chain=chain, identity=identity, bank_schema=schema, plan=plan_info,
                registration=reg_info, segment=seg_report, classes=class_block,
                budget=budget_block, folds=fold_info, final_b=final_block,
                oof=oof_block, selection=compare, selection_ok=bool(selection_ok),
                alpha_curves=curves, score_scale=scale, notes=notes, global_split=global_block)


def main():
    run_key.cache = {}
    ledger = load_json(ROOT / 'plans_v1/source_ledger.json')['entries']
    manifest = load_json(ROOT / 'plans_v1/manifest.json')
    manifest_sha = sha(ROOT / 'plans_v1/manifest.json')

    bundle_problems = []
    missing = [rel for rel in LOCAL_EXPECT if rel not in manifest['code']]
    for rel, digest in manifest['code'].items():
        path = ROOT / 'bundle_v1' / rel
        if not path.is_file() or sha(path) != digest:
            bundle_problems.append(['code_sha', rel])
    for rel, digest in LOCAL_EXPECT.items():
        if manifest['code'].get(rel) != digest:
            bundle_problems.append(['local_vs_bundle', rel, manifest['code'].get(rel), digest])
    print(json.dumps(dict(type='bundle', code_files=len(manifest['code']),
                          local_expect_missing=missing,
                          problems=bundle_problems, manifest_sha256=manifest_sha,
                          ledger_sha256=sha(ROOT / 'plans_v1/source_ledger.json'))))

    source_problems = []
    ref = ledger['scpp_k1_r1']['source_sha256']
    for rel, digest in ref.items():
        path = REPO / rel
        if not path.is_file() or sha(path) != digest:
            source_problems.append([rel, path.is_file()])
    print(json.dumps(dict(type='source', files=len(ref), problems=source_problems)))

    results = []
    keys = sys.argv[1:] or KEYS
    for key in keys:
        try:
            row = run_key(key, ledger, manifest, manifest_sha, bundle_problems)
        except BaseException as exc:
            row = dict(type='key', key=key, fatal=repr(exc), traceback=traceback.format_exc())
        print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
        results.append(row)

    summary = dict(
        type='final', keys=KEYS,
        keys_with_problems={r['key']: r.get('problems') for r in results if r.get('problems')},
        fatal=[r['key'] for r in results if 'fatal' in r],
        alpha_selected={r['key']: r.get('notes', {}).get('alpha_selected') for r in results},
        alpha_is_upper_bound={r['key']: r.get('notes', {}).get('alpha_is_upper_bound') for r in results},
        per_lambda_min_at_upper={r['key']: r.get('notes', {}).get('per_lambda_min_at_upper') for r in results},
        temperature_boundary={r['key']: r.get('notes', {}).get('temperature_boundary') for r in results},
        selection_ok={r['key']: r.get('selection_ok') for r in results},
        novel_unauthorized={r['key']: r.get('registration', {}).get('novel_unauthorized_rows') for r in results},
        segment_label_mismatch={r['key']: r.get('segment', {}).get('label_mismatch') for r in results},
        final_b_max_abs_diff={r['key']: r.get('final_b', {}).get('b_max_abs_diff') for r in results},
        oof_max_abs_diff={r['key']: r.get('oof', {}).get('max_abs_diff') for r in results},
        base_two_parents_ok={r['key']: r.get('classes', {}).get('base_two_parents_ok') for r in results},
        novel_shot_ok={r['key']: r.get('classes', {}).get('novel_shot_ok') for r in results},
        novel_rooms_min={r['key']: r.get('classes', {}).get('novel_rooms_min') for r in results},
        min_points={r['key']: r.get('classes', {}).get('min_points') for r in results},
        parent_overlap={r['key']: r.get('global_split', {}).get('parent_overlap_count') for r in results},
        bank_room_val_overlap={r['key']: len(r.get('global_split', {}).get('bank_room_val_overlap') or []) for r in results},
        seal_chain_ok={r['key']: bool(r.get('chain', {}).get('validate_support')
                                     and r.get('chain', {}).get('select_input_dir_ok')
                                     and r.get('chain', {}).get('select_input_seal_ok')
                                     and r.get('chain', {}).get('support_job_ok')
                                     and r.get('chain', {}).get('select_job_ok')
                                     and r.get('chain', {}).get('support_inputs_ok')
                                     and r.get('chain', {}).get('select_inputs_ok')) for r in results},
    )
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
