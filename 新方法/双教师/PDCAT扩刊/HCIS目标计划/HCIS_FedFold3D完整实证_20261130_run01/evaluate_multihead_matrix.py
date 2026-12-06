#!/usr/bin/env python3
"""Independent CPU scorer for sealed, in-domain ScanNet200 and ScanNet++ predictions."""

import sys

if __name__ == '__main__' and not (sys.flags.isolated and sys.dont_write_bytecode):
    print('Invoke with Python -I -B.', file=sys.stderr)
    raise SystemExit(2)

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile
import zlib

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np


ROOT = Path('/chencen005/server_management/datasets/public')
SEED, SHOT, BASE = 20261106, 5, 12
SEAL_LIMIT = 8 * 1024 * 1024
HEADER_LIMIT = 4096
BLOCK = 262144
DIGEST = re.compile(r'[0-9a-f]{64}')
BRANCH_NAME = re.compile(r'[A-Za-z0-9_.-]{1,160}')
SCOPE_NAME = re.compile(r'(dualteacher|hop3d)_(sc200|scpp)_k5_r([1-5])')
SC200_SEAL = 'hcis_fedfold_sc200_full_query_prediction_seal_v1'
MATRIX_SEAL = 'hcis_fedfold_full_query_matrix_prediction_seal_v1'
MATRIX_PROFILE = 'hcis_fedfold_multihead_matrix_profile_v1'
EVAL_SCHEMA = 'hcis_fedfold_multihead_matrix_evaluation_v1'
EVAL_SEAL_SCHEMA = 'hcis_fedfold_multihead_matrix_evaluation_seal_v1'
SC200_MANIFEST = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
SC200_WORKER = '32dd23a9b6c93bcf9b49e1fa247e96777f8062ae39d061f01d9241622981715c'
SCPP_REPORT = 'fb47c1a71bb7c6f60f60f4e5f8cdd203a329d1fde5dff587b45e12fb461997a7'
SCPP_GEOMETRY = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
SC200_GEOMETRY = '121bd0f3809bb04d575a56afef6c0d73b0eeb6dabc69e18bd63530b402310771'
MATRIX_LEDGER = '9e2b93fc6cd96e5aa341e75e63f26626697bb442b8df06134623d679774b05d8'
SCPP_FOLD_STATE = 'bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac'
SCPP_FOLD_CHECKPOINT = 'eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707'
SCPP_FOLD_CKPT_KEY = ('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannetpp/'
                      'dualteach_pp_k5_regis1_bs2accum4_20260902/model/regis1_model_last.pth')

# Checkpoint pins from the frozen producer and HOP3D source ledger, not the result seals.
CHECKPOINTS = {
    ('dualteacher', 'sc200'): (
        '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
        'abfc4f6a84ee39501bc0ac70044487512f9167525955bd5add4c6984e6bfce65',
        'cd27f08a182af091680fd78895fac8d8b81f26b7cea3ec4b0d78dfe964df9bba',
        '79981f3723bc8837f35bbf0d5b6040c6fad5ce4a3affaf17e83b6534416b764a',
        'dd9af390c49fb2f5c2ecd00921bbd69f6bdbe8ce88f84d47675052161ce198f2',
    ),
    ('hop3d', 'sc200'): (
        'e2dd5678e06e7b922bf594292e3fd2d63b052cfbb6d6dbc8c6844741bfbd16ab',
        'fbe626a95d687cbf4112072a97641bba428549f6ed282726acbece0fb318797f',
        '942efc2a115e426413fb3201e76cf1f1ca210f5525a9029471c4c0706588cccd',
        'f34208ceb229d843add1ebd4c40dbfb8d4dc749e331606b96c69e88f23ae8ba1',
        '568caa2024942aa091a6fd86470f88f1a5831dacaa80ae2f2b37046ed5b47cc2',
    ),
    ('hop3d', 'scpp'): (
        '7fbca30c3c79d341ad03e58c3d91153bd1b5074dac4663bd043decb4b0d56ac1',
        '48bae4d3446f6ca047e5d7f70e46dffb8018df37ff0985c904469b6c0003409c',
        '7f80c2fa0f81220272404e82acb12354d8a427af328a5996989cb31fdfe530b5',
        '2a9325a03da98db86dd6eab5ff42613e40770e152e1c9c641bfadd2bc04b9465',
        '0bedb83f82514ec81eb17c345e2b3ab4e4ee4a71f2f2d9c4a5e748e079eea1ca',
    ),
}
DUAL_STATES = (
    'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b',
    'a2be4865d7eecd3770709d672979b0ded7d29b366257be61d3a808eeb99b22c3',
    'e76220b3b10cd2a012a0333cfef49e18ec9f1e7beecb876d6d41127f1ec7444d',
    '2da7141a2ff4db5018f3577a0b36241bb9976a7d9205ab106cb17a66dfc3c76a',
    '2330454cba5a174b18c061fd69331c52c48a75195848d5fb2ace2f70d49a9908',
)
E2 = ('sgca_central', 'sgca_archived_mix', 'central_uniform_ridge') + tuple(
    f'{t}__{m}' for t in ('iid', 'dirichlet_b01', 'dirichlet_b05', 'one_room')
    for m in ('sgca', 'local_only', 'fedavg', 'fedprox', 'fedproto'))
E4 = ('W_epsinf_clip_only', 'W_unclipped_probe_reference') + tuple(
    f'W_eps{e}_{m}' for e in ('0p5', '1', '2', '5', '10') for m in ('naive', 'second_order'))
R1_BRANCHES = ('source_p0',) + tuple('e2__' + b for b in E2) + tuple('e4__' + b for b in E4)
MATRIX_BRANCHES = tuple(b for b in R1_BRANCHES if b != 'e2__sgca_archived_mix')
FOLD_KEYS = ('source', 'b0', 'a075', 'folded_source', 'folded_b0', 'folded_a075')


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    root: Path
    label_file: str
    scene_regex: re.Pattern
    scene_count: int
    points: int
    valid_points: int
    axes_sha256: str
    raw_classes: int
    raw_ids: tuple
    class_names: tuple
    gt_inventory_sha256: str = None

    @property
    def classes(self):
        return len(self.raw_ids)


# Official native base-first checkpoint columns. Values are contiguous raw IDs, not NYU IDs.
DATASETS = {
    'sc200': Dataset(
        'sc200', 'ScanNet200', ROOT / 'ScanNet200', 'segment200.npy', re.compile(r'scene[0-9]{4}_[0-9]{2}'),
        312, 49_540_568, 39_214_245, 'aa86384010a4e679c3a796a2dfad43f9fa08b0277a3c418ea9d545b04e39a112',
        200, (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
              5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31, 42, 81,
              25, 36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65),
        ('refrigerator', 'desk', 'curtain', 'bookshelf', 'bed', 'table', 'window', 'cabinet', 'door', 'chair',
         'floor', 'wall', 'trash can', 'ceiling', 'doorframe', 'object', 'shelf', 'sink', 'picture', 'backpack',
         'couch', 'box', 'pillow', 'radiator', 'mirror', 'whiteboard', 'lamp', 'toilet', 'book', 'monitor',
         'towel', 'tv', 'clothes', 'coffee table', 'office chair', 'nightstand', 'bag', 'dresser',
         'toilet paper', 'recycling bin', 'kitchen cabinet', 'bathtub', 'telephone', 'plant', 'stool',
         'keyboard', 'shoe', 'jacket', 'shower curtain', 'armchair', 'microwave', 'computer tower',
         'bathroom vanity', 'kitchen counter', 'shower wall', 'paper towel dispenser', 'file cabinet')),
    'scpp': Dataset(
        'scpp', 'ScanNet++', ROOT / 'ScanNetpp', 'segment.npy', re.compile(r'[0-9a-f]{10}'),
        50, 75_624_966, 46_479_439, '6ead7c0129f5ea675e8c2f8a8cf0f8af376a7f7237654e5a255d57df0539b157',
        100, (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7, 27, 61, 28,
              18, 37, 24, 38, 76),
        ('wall', 'floor', 'door', 'ceiling', 'table', 'window', 'box', 'ceiling lamp', 'light switch',
         'cabinet', 'chair', 'heater', 'monitor', 'whiteboard', 'office chair', 'bottle', 'doorframe',
         'keyboard', 'window frame', 'mouse', 'paper', 'blinds', 'trash can', 'telephone', 'book',
         'shelf', 'sink', 'windowsill', 'bag', 'smoke detector'),
        # Ordered (scene, byte SHA, valid points) from the sealed r1 historical GT identity, not labels.
        '86d1dfcb7d84499bd261565758ad266cbbd1391088e82598af137c27ca1a774b'),
}


@dataclass(frozen=True)
class Prediction:
    scene: str
    points: int
    filename: str
    digest: str
    size: int = None
    member_digests: tuple = ()


@dataclass(frozen=True)
class Run:
    directory: Path
    seal_filename: str
    seal_sha256: str
    schema: str
    scope: str
    dataset: Dataset
    model: str
    registration: int
    checkpoint_sha256: str
    state_sha256: str
    branches: tuple
    rows: tuple


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def is_sha(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def axes_sha(rows):
    return sha(json.dumps(rows, separators=(',', ':'), ensure_ascii=True).encode('ascii'))


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')


def unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        need(key not in out, f'duplicate JSON key: {key}')
        out[key] = value
    return out


def invalid_json_constant(value):
    raise ValueError(f'invalid JSON constant: {value}')


def decode_seal(payload):
    doc = json.loads(payload.decode('utf-8'), object_pairs_hook=unique_pairs, parse_constant=invalid_json_constant)
    need(isinstance(doc, dict), 'expected a JSON object seal')
    return doc


def inside(path, directory):
    return path == directory or directory in path.parents


def overlap(a, b):
    return inside(a, b) or inside(b, a)


def absolute(path):
    return Path(os.path.abspath(path))


def regular_directory(path):
    need(path.resolve(strict=True) == path and not path.is_symlink() and path.is_dir(),
         f'missing or redirected directory: {path}')
    return path


def stamp(s):
    identity = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink)
    # NTFS can report a deferred change timestamp via a path but a newer one via its handle.
    return identity if os.name == 'nt' else (*identity, s.st_ctime_ns)


@contextmanager
def open_regular(path, *, private_link=True):
    need(path.resolve(strict=True) == path, f'redirected input: {path}')
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode) and (not private_link or before.st_nlink == 1),
         f'expected a regular, non-aliased file: {path}')
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        need(stamp(os.fstat(stream.fileno())) == stamp(before), f'input changed before opening: {path}')
        yield stream, before.st_size
        need(stamp(os.fstat(stream.fileno())) == stamp(before) and stamp(path.lstat()) == stamp(before),
             f'input changed while reading: {path}')


def read_regular(path, limit, size=None):
    with open_regular(path) as (stream, actual_size):
        need(0 < actual_size <= limit and (size is None or size == actual_size), f'wrong file size: {path}')
        payload = stream.read(actual_size + 1)
        need(len(payload) == actual_size, f'incomplete file read: {path}')
    return payload


def checked_axes(dataset, rows):
    need(isinstance(rows, list) and len(rows) == dataset.scene_count and all(isinstance(r, dict) for r in rows),
         f'{dataset.name}: unexpected number or format of scenes')
    axes = [(r.get('scene'), r.get('points')) for r in rows]
    need(all(isinstance(s, str) and dataset.scene_regex.fullmatch(s) and type(n) is int and 0 < n <= dataset.points
             for s, n in axes), f'{dataset.name}: invalid scene name or point count')
    need(len({s for s, _ in axes}) == len(axes) and sum(n for _, n in axes) == dataset.points
         and axes_sha(axes) == dataset.axes_sha256, f'{dataset.name}: ordered raw scene axes are not the frozen axes')
    return axes


def check_taxonomy(doc, dataset):
    ids = doc.get('raw_class_ids')
    need(isinstance(ids, list) and all(type(i) is int for i in ids) and ids == list(dataset.raw_ids)
         and doc.get('class_names') == list(dataset.class_names), f'{dataset.name}: unexpected native class order')


def matrix_scope(scope):
    match = SCOPE_NAME.fullmatch(scope) if isinstance(scope, str) else None
    need(match is not None, 'unrecognized matrix scope')
    model, key, r = match.groups()
    need((model, key) in CHECKPOINTS, 'unregistered matrix model/dataset pair')
    return model, key, int(r)


def load_profile(path, digest):
    need(is_sha(digest), 'invalid matrix profile SHA-256')
    payload = read_regular(path, SEAL_LIMIT)
    need(sha(payload) == digest, 'CLI matrix profile SHA-256 mismatch')
    doc = decode_seal(payload)
    scopes = doc.get('scopes')
    need(set(doc) == {'schema', 'scopes'} and doc['schema'] == MATRIX_PROFILE
         and isinstance(scopes, dict) and scopes, 'unrecognized or empty matrix profile')
    for scope, entry in scopes.items():
        model, key, registration = matrix_scope(scope)
        need(isinstance(entry, dict) and set(entry) == {'checkpoint_sha256', 'branches'},
             f'{scope}: invalid matrix profile entry')
        branches = entry['branches']
        need(entry['checkpoint_sha256'] == CHECKPOINTS[model, key][registration - 1]
             and isinstance(branches, list) and 1 <= len(branches) <= 128 and branches[0] == 'source_p0'
             and all(isinstance(b, str) and BRANCH_NAME.fullmatch(b) for b in branches)
             and len(set(branches)) == len(branches), f'{scope}: matrix profile checkpoint or ordered branches differ')
    return {scope: tuple(entry['branches']) for scope, entry in scopes.items()}


def bin_seal(path, seal_sha, doc, datasets, profiles):
    schema, scope = doc['schema'], doc.get('scope')
    if schema == SC200_SEAL:
        need(scope == 'official_sc200_full_validation', 'unexpected SC200 first-run scope')
        key, model, registration = 'sc200', 'dualteacher', 1
        need(doc.get('script_sha256') == SC200_WORKER, 'SC200 first-run worker is not the frozen version')
    else:
        model, key, registration = matrix_scope(scope)
        need(doc.get('dataset_key') == key and doc.get('core_script_sha256') == SC200_WORKER
             and is_sha(doc.get('script_sha256')) and doc.get('source_ledger_sha256') == MATRIX_LEDGER
             and doc.get('geometry_inventory_sha256') == (SC200_GEOMETRY if key == 'sc200' else SCPP_GEOMETRY),
             'matrix scope, worker lineage or geometry binding differs')
    dataset = datasets[key]
    expected_ckpt = CHECKPOINTS[model, key][registration - 1]
    branches = R1_BRANCHES if (model, key, registration) == ('dualteacher', 'sc200', 1) else MATRIX_BRANCHES
    if schema == MATRIX_SEAL:
        branches = profiles.get(scope, branches)
    fixed_ints = {'seed': SEED, 'shot': SHOT, 'registration': registration,
                  'num_classes': dataset.classes, 'total_points': dataset.points,
                  'prediction_bytes': len(branches) * dataset.points}
    fixed_fields = {'status': 'sealed', 'model_family': model, 'dataset': dataset.name,
                    'manifest_sha256': SC200_MANIFEST if key == 'sc200' else SCPP_REPORT,
                    'layout': 'uint8 C-order B x N', 'point_order': 'original raw NPY rows',
                    'checkpoint_sha256': expected_ckpt, 'axes_sha256': dataset.axes_sha256,
                    'branches': list(branches)}
    need(all(type(doc.get(k)) is int and doc[k] == v for k, v in fixed_ints.items())
         and all(doc.get(k) == v for k, v in fixed_fields.items())
         and all(doc.get(k) is False for k in ('query_labels_read', 'evaluation_performed', 'features_or_scores_written')),
         'bin seal identity differs (scope, checkpoint, ordered branches or raw layout)')
    state = doc.get('model_state_sha256')
    need(is_sha(state) and (model != 'dualteacher' or state == DUAL_STATES[registration - 1]),
         'missing or unexpected model state digest')
    if schema == MATRIX_SEAL:
        check_taxonomy(doc, dataset)
        need(doc.get('class_order_sha256') == sha(json_bytes(dataset.class_names))
             and doc.get('inverse_rule') == ('identity' if key == 'sc200' else 'official inverse on labels only'),
             'matrix class-order digest or inverse rule differs')
    axes = checked_axes(dataset, doc.get('rows'))
    pred = []
    for (scene, n), row in zip(axes, doc['rows']):
        need(is_sha(row.get('sha256')), f'{scene}: missing prediction SHA-256')
        pred.append(Prediction(scene, n, scene + '.bin', row['sha256'], len(branches) * n))
    return Run(path, 'prediction_seal.json', seal_sha, schema, scope, dataset, model, registration,
               expected_ckpt, state, branches, tuple(pred))


def fold_seal(path, seal_sha, doc, dataset):
    fixed_ints = {'schema': 1, 'seed': SEED, 'shot': SHOT, 'regis': 1}
    fixed_fields = {'phase': 'full', 'status': 'passed', 'key': 'scpp_k5_r1',
                    'model_state_sha256': SCPP_FOLD_STATE, 'query_geometry_sha256': SCPP_GEOMETRY,
                    'label_axis': 'implicit original row, uint8 base-first (0..29)',
                    'prediction_keys': list(FOLD_KEYS)}
    assets = doc.get('asset_sha256')
    need(all(type(doc.get(k)) is int and doc[k] == v for k, v in fixed_ints.items())
         and all(doc.get(k) == v for k, v in fixed_fields.items()) and doc.get('query_gt_read') is False
         and is_sha(doc.get('worker_sha256')) and is_sha(doc.get('parent_gate_sha256'))
         and isinstance(assets, dict) and assets.get(SCPP_FOLD_CKPT_KEY) == SCPP_FOLD_CHECKPOINT,
         'SCPP fold seal is not the full, passed, fixed-checkpoint six-key run')
    check_taxonomy(doc, dataset)
    rooms = doc.get('rooms')
    need(isinstance(rooms, list) and all(isinstance(r, dict) for r in rooms), 'invalid SCPP fold rooms')
    axes = checked_axes(dataset, [{'scene': r.get('scene'), 'points': r.get('raw_points')} for r in rooms])
    need(doc.get('scene_order') == [scene for scene, _ in axes], 'SCPP fold scene_order differs')
    pred = []
    for (scene, n), row in zip(axes, rooms):
        name = scene + '.npz'
        members = row.get('labels_sha256')
        size = row.get('prediction_bytes')
        need(row.get('prediction_file') == 'predictions/' + name and is_sha(row.get('prediction_sha256'))
             and type(size) is int and 0 < size <= npz_limit(n) and row.get('parity_passed') is True
             and isinstance(members, dict) and set(members) == set(FOLD_KEYS)
             and all(is_sha(members[b]) for b in FOLD_KEYS), f'{scene}: invalid fold prediction receipt')
        pred.append(Prediction(scene, n, name, row['prediction_sha256'], size, tuple(members[b] for b in FOLD_KEYS)))
    index = ''.join(f'{r.scene}:{r.digest}\n' for r in sorted(pred, key=lambda r: r.scene)).encode('ascii')
    need(doc.get('prediction_index_sha256') == sha(index), 'SCPP fold prediction index SHA-256 mismatch')
    budget = doc.get('budget')
    need(isinstance(budget, dict) and type(budget.get('raw_points')) is int and budget['raw_points'] == dataset.points
         and type(budget.get('output_prediction_bytes')) is int
         and budget['output_prediction_bytes'] == sum(r.size for r in pred), 'SCPP fold coverage or byte totals differ')
    return Run(path, 'completed.json', seal_sha, 'fold_scpp_completed_v1', 'dualteacher_scpp_k5_r1_fold', dataset,
               'dualteacher', 1, SCPP_FOLD_CHECKPOINT, SCPP_FOLD_STATE, FOLD_KEYS, tuple(pred))


def load_run(directory, seal_sha, datasets, profiles):
    names = ('prediction_seal.json', 'completed.json')
    seals = [name for name in names if (directory / name).exists() or (directory / name).is_symlink()]
    need(len(seals) == 1, f'expected exactly one supported prediction seal: {directory}')
    filename, = seals
    payload = read_regular(directory / filename, SEAL_LIMIT)
    need(sha(payload) == seal_sha, f'CLI seal SHA-256 mismatch: {directory / filename}')
    doc = decode_seal(payload)
    if filename == 'completed.json':
        return fold_seal(directory, seal_sha, doc, datasets['scpp'])
    need(doc.get('schema') in (SC200_SEAL, MATRIX_SEAL), 'unrecognized binary prediction seal schema')
    return bin_seal(directory, seal_sha, doc, datasets, profiles)


def npz_limit(points):
    # Allow ZIP headers and deflate overhead, but not unbounded file/member sizes.
    return len(FOLD_KEYS) * (points + points // 100 + 16384)


def npy_header(stream):
    version = np.lib.format.read_magic(stream)
    need(version in ((1, 0), (2, 0)), f'unsupported numeric NPY version: {version}')
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)
    return reader(stream, max_header_size=HEADER_LIMIT)


def decode_predictions(run, row, payload):
    if row.filename.endswith('.bin'):
        result = np.frombuffer(payload, dtype=np.uint8).reshape((len(run.branches), row.points))
        need(int(result.max()) < run.dataset.classes, f'{row.scene}: out-of-range uint8 prediction')
        return result
    # Validate the ZIP inventory and each NPY header before NumPy allocates arrays.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        expected = {f'{k}.npy' for k in run.branches}
        need(len(entries) == len(expected) and {i.filename for i in entries} == expected,
             f'{row.scene}: NPZ must have exactly the six branch members, without duplicates')
        for item in entries:
            need(row.points < item.file_size <= row.points + HEADER_LIMIT + 32,
                 f'{row.scene}: wrong NPZ member length: {item.filename}')
            with archive.open(item) as stream:
                shape, _, dtype = npy_header(stream)
                need(shape == (row.points,) and dtype == np.dtype('uint8')
                     and stream.tell() + row.points == item.file_size,
                     f'{row.scene}: wrong NPZ member shape, dtype or length: {item.filename}')
    arrays = []
    with np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=HEADER_LIMIT) as pack:
        for name, digest in zip(run.branches, row.member_digests):
            array = pack[name]
            need(int(array.max()) < run.dataset.classes and sha(array) == digest,
                 f'{row.scene}: out-of-range prediction or wrong member SHA-256: {name}')
            arrays.append(array)
    return arrays


def write_exclusive(path, payload):
    with path.open('xb') as stream:
        need(stream.write(payload) == len(payload), f'short write: {path}')


def read_prediction(folder, run, row):
    payload = read_regular(folder / row.filename, row.size, row.size)
    need(sha(payload) == row.digest, f'{run.scope}/{row.scene}: prediction file SHA-256 mismatch')
    return payload


def snapshot_predictions(run, dest):
    source = regular_directory(run.directory / 'predictions')
    need({p.name for p in source.iterdir()} == {r.filename for r in run.rows},
         f'{run.scope}: prediction directory inventory differs from seal')
    dest.mkdir(mode=0o700)
    for row in run.rows:
        payload = read_prediction(source, run, row)
        decode_predictions(run, row, payload)
        write_exclusive(dest / row.filename, payload)
    need({p.name for p in source.iterdir()} == {r.filename for r in run.rows},
         f'{run.scope}: prediction inventory changed during preflight')


def read_target(dataset, scene, points):
    root = dataset.root.resolve(strict=True)
    path = root / 'val' / scene / dataset.label_file
    with open_regular(path, private_link=False) as (stream, size):
        shape, _, dtype = npy_header(stream)
        need(dtype.kind in 'iu' and (shape == (points,) or (len(shape) == 2 and shape[0] == points
             and (shape[1] == 1 if dataset.key == 'sc200' else shape[1] > 0))),
             f'{scene}: wrong original NPY GT shape or dtype')
        elements = points * (shape[1] if len(shape) == 2 else 1)
        need(stream.tell() + elements * dtype.itemsize == size, f'{scene}: wrong GT file length')
        stream.seek(0)
        raw = np.load(stream, allow_pickle=False, max_header_size=HEADER_LIMIT)
        need(raw.shape == shape and raw.dtype == dtype, f'{scene}: GT header changed')
        stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    # ScanNet++ officially uses only the first semantic column. Check the consumed column.
    raw_col = raw if raw.ndim == 1 else raw[:, 0]
    lut = np.full(dataset.raw_classes + 1, -1, dtype=np.int16)  # Raw -1 indexes the unused last cell.
    lut[list(dataset.raw_ids)] = np.arange(dataset.classes, dtype=np.int16)
    target = np.empty(points, dtype=np.int16)
    raw_ignore = 0
    for start in range(0, points, BLOCK):
        labels = raw_col[start:start + BLOCK]
        need(int(labels.min()) >= -1 and int(labels.max()) < dataset.raw_classes,
             f'{scene}: native GT value outside [-1,{dataset.raw_classes - 1}]')
        target[start:start + len(labels)] = lut[labels]
        raw_ignore += int(np.count_nonzero(labels == -1))
    return target, raw_ignore, {'sha256': digest.hexdigest(), 'raw_shape': list(shape), 'raw_dtype': str(dtype)}


def add_scene(folder, run, row, target, cm):
    labels = decode_predictions(run, row, read_prediction(folder, run, row))
    for start in range(0, row.points, BLOCK):
        span = slice(start, start + BLOCK)
        gt = target[span]
        valid = gt >= 0
        offset = gt[valid].astype(np.int64) * run.dataset.classes
        for i, branch in enumerate(labels):
            joint = offset + branch[span][valid]
            cm[i] += np.bincount(joint, minlength=run.dataset.classes ** 2).reshape(cm.shape[1:])


def summarize(cm):
    intersection = np.diag(cm)
    union = cm.sum(axis=0) + cm.sum(axis=1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(len(cm), dtype=np.float64), where=union > 0)
    base, novel = 100.0 * float(iou[:BASE].mean()), 100.0 * float(iou[BASE:].mean())
    return {'base_iou': base, 'novel_iou': novel, 'hm': (2 * base * novel / (base + novel) if base + novel else 0.0),
            'miou': 100.0 * float(iou.mean()), 'accuracy': 100.0 * int(intersection.sum()) / int(cm.sum()),
            'class_iou': (100.0 * iou).tolist()}


def score_verified(runs, snapshots):
    # Only reached after every requested seal, every row and every prediction file passed preflight.
    by_dataset = defaultdict(list)
    mats = []
    for i, run in enumerate(runs):
        by_dataset[run.dataset.key].append(i)
        mats.append(np.zeros((len(run.branches), run.dataset.classes, run.dataset.classes), dtype=np.int64))
    coverage = {}
    for key, indices in by_dataset.items():
        first = runs[indices[0]]
        ds = first.dataset
        per_scene, gt_index = [], []
        for pos, row in enumerate(first.rows):
            target, raw_ignore, identity = read_target(ds, row.scene, row.points)
            valid = int(np.count_nonzero(target >= 0))
            ignored = row.points - valid
            per_scene.append(dict(scene=row.scene, points=row.points, valid_points=valid, ignored_points=ignored,
                                  raw_ignore_points=raw_ignore, out_of_task_points=ignored - raw_ignore,
                                  gt_identity=identity))
            gt_index.append((row.scene, identity['sha256'], valid))
            for i in indices:
                add_scene(snapshots[i], runs[i], runs[i].rows[pos], target, mats[i])
            del target
        total_valid = sum(r['valid_points'] for r in per_scene)
        need(total_valid == ds.valid_points and total_valid > 0 and all(np.all(mats[i].sum(axis=(1, 2)) == total_valid)
             for i in indices), f'{ds.name}: official coverage or confusion counts differ: {total_valid}')
        gt_sha = axes_sha(gt_index)
        need(ds.gt_inventory_sha256 is None or gt_sha == ds.gt_inventory_sha256,
             f'{ds.name}: GT byte identity or per-scene valid counts differ from sealed history')
        coverage[key] = dict(dataset=ds.name, scene_count=ds.scene_count, total_points=ds.points,
                             valid_points=total_valid, ignored_points=ds.points - total_valid,
                             axes_sha256=ds.axes_sha256, gt_inventory_sha256=gt_sha, per_scene=per_scene,
                             class_order=[dict(class_index=i, raw_class_id=raw_id, class_name=name,
                                               split='base' if i < BASE else 'novel')
                                          for i, (raw_id, name) in enumerate(zip(ds.raw_ids, ds.class_names))])
    return coverage, mats


def publish(out, runs, coverage, matrices, profile_sha):
    identities, confusions, results = [], {}, []
    for i, (run, cm) in enumerate(zip(runs, matrices), 1):
        name = f'run_{i:03d}'
        identity = dict(id=name, dataset=run.dataset.key, scope=run.scope, model_family=run.model,
                        registration=run.registration, prediction_schema=run.schema, seal_filename=run.seal_filename,
                        prediction_seal_sha256=run.seal_sha256, checkpoint_sha256=run.checkpoint_sha256,
                        model_state_sha256=run.state_sha256, axes_sha256=run.dataset.axes_sha256,
                        branches=list(run.branches))
        identities.append(identity)
        confusions[name] = cm
        results.append(dict(identity, scores={b: summarize(cm[j]) for j, b in enumerate(run.branches)},
                            confusion_npz_key=name))
    gt_reads = sum(r['scene_count'] for r in coverage.values())
    receipt = dict(device='cpu', seed=SEED, gt_files_opened=gt_reads, query_labels_read=True,
                   labels_used_only_for_evaluation=True, evaluation_performed=True,
                   all_predictions_verified_before_first_gt_read=True, matrix_profile_sha256=profile_sha)
    result = dict(schema=EVAL_SCHEMA, status='completed', datasets=coverage, runs=results,
                  protocol=dict(point_order='original raw NPY rows', metrics='pooled scene confusion, percent',
                                zero_union_policy='zero_iou_in_all_class_macro', base_classes=BASE,
                                confusion_axes=['branch', 'mapped_gt_class', 'predicted_class']), **receipt)
    out.mkdir(mode=0o700)
    cm_file = io.BytesIO()
    np.savez_compressed(cm_file, **confusions)
    artifacts = {'eval.json': json_bytes(result), 'confusion.npz': cm_file.getvalue()}
    for name, payload in artifacts.items():
        write_exclusive(out / name, payload)
    sealed = dict(schema=EVAL_SEAL_SCHEMA, status='sealed', inputs=identities,
                  files={name: sha(payload) for name, payload in artifacts.items()},
                  evaluator_sha256=sha(Path(__file__).read_bytes()), **receipt)
    pending = out / '.evaluation_seal.pending'
    write_exclusive(pending, json_bytes(sealed))
    pending.rename(out / 'evaluation_seal.json')
    return sealed


def evaluate(inputs, out, scratch=None, *, matrix_profile=None, datasets=None):
    """Score (prediction directory, expected seal SHA-256) pairs; custom datasets are test-only."""
    datasets = DATASETS if datasets is None else datasets
    given = [(absolute(path), digest) for path, digest in inputs]
    out = absolute(out)
    scratch = absolute(scratch) if scratch is not None else out.parent
    protected = {absolute(ds.root) for ds in datasets.values()} | {ds.root.resolve() for ds in datasets.values()}
    need(given and len({p for p, _ in given}) == len(given) and len({d for _, d in given}) == len(given)
         and all(is_sha(d) for _, d in given), 'provide distinct prediction roots and their lowercase CLI seal SHA-256')
    need(not out.exists() and not out.is_symlink(), 'output directory must be new')
    regular_directory(out.parent)
    regular_directory(scratch)
    for path in (out, scratch, *(p for p, _ in given)):
        need(not any(inside(path, ds) for ds in protected), f'artifact resides inside a protected data root: {path}')
    # A prediction root may not contain a dataset either, including through a root alias.
    for path, _ in given:
        regular_directory(path)
        need(not any(overlap(path, ds) for ds in protected) and not overlap(out, path) and not inside(scratch, path),
             f'prediction root overlaps the output, scratch or data: {path}')
    profiles, profile_sha = {}, None
    if matrix_profile is not None:
        profile_path, profile_sha = matrix_profile
        profile_path = absolute(profile_path)
        need(not any(inside(profile_path, ds) for ds in protected)
             and not any(inside(profile_path, path) for path, _ in given),
             'matrix profile must be independent of dataset and prediction roots')
        profiles = load_profile(profile_path, profile_sha)
    runs = [load_run(path, digest, datasets, profiles) for path, digest in given]
    by_dataset = {}
    for run in runs:
        axis = tuple((r.scene, r.points) for r in run.rows)
        need(by_dataset.setdefault(run.dataset.key, axis) == axis, 'sealed runs disagree on ordered point axes')
    with tempfile.TemporaryDirectory(prefix='.multihead_preflight_', dir=scratch) as private:
        snapshots = [Path(private) / f'run_{i}' for i in range(len(runs))]
        for run, dest in zip(runs, snapshots):
            snapshot_predictions(run, dest)
        coverage, matrices = score_verified(runs, snapshots)
    return publish(out, runs, coverage, matrices, profile_sha)


def main(argv=None):
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        print('Invoke with Python -I -B.', file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pred', nargs=2, action='append', required=True, metavar=('DIR', 'SEAL_SHA256'),
                        help='sealed prediction directory and trusted digest; repeat for one preflight barrier')
    parser.add_argument('--out', type=Path, required=True, help='new output directory (parent must exist)')
    parser.add_argument('--scratch-dir', type=Path, help='private snapshot parent; defaults to the output parent')
    parser.add_argument('--matrix-profile', nargs=2, metavar=('FILE', 'SHA256'),
                        help='independently pinned ordered branches for extended matrix scopes')
    args = parser.parse_args(argv)
    try:
        evaluate(args.pred, args.out, args.scratch_dir, matrix_profile=args.matrix_profile)
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'Multihead evaluation failed: {exc}', file=sys.stderr)
        return 1
    seal_path = args.out / 'evaluation_seal.json'
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=sha(seal_path.read_bytes()))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
