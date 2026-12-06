#!/usr/bin/env python3
"""Export budget-limited training labels without exposing other novel GT.

This is a trusted, CPU-only preprocessing program. The resulting adapter is a
read contract, not an operating-system access-control mechanism.
"""

import argparse
import ast
import collections
import datetime
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path, PurePosixPath

import numpy as np


PROJECT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')
OUTPUT_PARENT = PROJECT / 'budget_assets'
LEDGER = PROJECT / 'p0/assets_ledger_20261125T105018135688Z.json'
PREPROCESSING = PROJECT / 'repo/pointcept/datasets/preprocessing'
PUBLIC = Path('/chencen005/server_management/datasets/public')
CHUNK_PREFIX = 'train_grid1mm_chunk6x6_stride3x3'
GEOMETRY_FILES = ('coord.npy', 'color.npy', 'normal.npy')
SPECS = {
    'sc200': {
        'root': PUBLIC / 'ScanNet200',
        'class_file': PREPROCESSING / 'scannet/meta_data/scannet200_constants.py',
        'all_key': 'CLASS_LABELS_200', 'num_all': 200, 'num_novel': 45,
        'train_prefixes': ('train',), 'label_file': 'segment200.npy',
    },
    'scpp': {
        'root': PUBLIC / 'ScanNetpp',
        'class_file': PREPROCESSING / 'scannetpp/metadata/semantic_benchmark/top100.py',
        'all_key': 'CLASS_LABELS_100', 'num_all': 100, 'num_novel': 18,
        'train_prefixes': ('train', CHUNK_PREFIX), 'label_file': 'segment.npy',
    },
}
SAMPLE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*\Z')
RUN_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}\Z')
HEX256 = re.compile(r'[0-9a-f]{64}\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_signature(path):
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), 'expected a regular file')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def file_digest(path):
    before = file_signature(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    require(file_signature(path) == before, 'file changed while hashing')
    return h.hexdigest()


def parse_class_constants(path, all_key):
    """Read literal assignments only, never import or execute the source file."""
    source = path.read_bytes()
    tree = ast.parse(source, filename=str(path))
    wanted = {all_key, 'CLASS_LABELS_BASE', 'CLASS_LABELS_BASE_NOVEL'}
    result = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in wanted:
                require(target.id not in result, 'duplicate class-table assignment')
                value = ast.literal_eval(node.value)
                require(isinstance(value, (tuple, list)), 'class table must be a literal list or tuple')
                result[target.id] = list(value)
    require(set(result) == wanted, 'missing literal class-table assignment')
    return result, digest_bytes(source)


class ClassSpace:
    def __init__(self, names, base, base_novel, expected_all, expected_base, expected_novel):
        for values in (names, base, base_novel):
            require(all(isinstance(x, str) and x for x in values), 'invalid class name')
            require(len(values) == len(set(values)), 'duplicate class name')
        require(len(names) == expected_all, 'incorrect full class count')
        require(len(base) == expected_base, 'incorrect base class count')
        require(set(base).issubset(base_novel), 'base class absent from base-novel table')
        require(set(base_novel).issubset(names), 'unknown class in base-novel table')
        self.all_names = list(names)
        self.base_names = list(base)
        self.novel_names = [name for name in base_novel if name not in set(base)]
        require(len(self.novel_names) == expected_novel, 'incorrect novel class count')
        self.classes = self.base_names + self.novel_names
        name_to_raw = {name: index for index, name in enumerate(self.all_names)}
        self.raw_id_to_basefirst = {name_to_raw[name]: index for index, name in enumerate(self.classes)}
        self.base_raw = {name_to_raw[name]: index for index, name in enumerate(self.base_names)}
        self.novel_raw = {name_to_raw[name] for name in self.novel_names}


def load_class_space(spec):
    tables, source_sha = parse_class_constants(spec['class_file'], spec['all_key'])
    space = ClassSpace(tables[spec['all_key']], tables['CLASS_LABELS_BASE'],
                       tables['CLASS_LABELS_BASE_NOVEL'], spec['num_all'], 12,
                       spec['num_novel'])
    return space, source_sha


def validate_relative_sample(value, prefixes):
    require(isinstance(value, str) and value, 'empty sample path')
    require('\\' not in value and '\x00' not in value, 'invalid sample path')
    path = PurePosixPath(value)
    require(not path.is_absolute() and len(path.parts) == 2, 'sample path must be relative to an allowed train directory')
    require(str(path) == value and all(part not in ('.', '..') for part in path.parts), 'noncanonical sample path')
    require(path.parts[0] in prefixes, 'sample path is outside allowed train directories')
    require(SAMPLE_NAME.fullmatch(path.parts[1]) is not None, 'invalid sample directory name')
    return value


def checked_sample_dir(root, relative, prefixes):
    validate_relative_sample(relative, prefixes)
    root = Path(root).resolve(strict=True)
    prefix, name = PurePosixPath(relative).parts
    train_dir = root / prefix
    require(not train_dir.is_symlink() and train_dir.is_dir(), 'invalid train directory')
    require(train_dir.resolve(strict=True) == train_dir, 'train directory escapes dataset root')
    sample = train_dir / name
    require(not sample.is_symlink() and sample.is_dir(), 'invalid sample directory')
    require(sample.resolve(strict=True) == sample, 'sample directory escapes train directory')
    return sample


def checked_sample_file(sample, filename):
    require('/' not in filename and '\\' not in filename and filename not in ('.', '..'), 'invalid filename')
    path = sample / filename
    require(not path.is_symlink() and path.is_file(), 'missing or linked sample file')
    require(path.resolve(strict=True) == path, 'sample file escapes train directory')
    return path


def read_source_labels(path, dataset, number_of_classes, n_points):
    before = file_signature(path)
    with path.open('rb') as stream:
        data = np.load(stream, allow_pickle=False)
    require(file_signature(path) == before, 'source labels changed while reading')
    require(np.issubdtype(data.dtype, np.integer), 'source labels must use an integer dtype')
    if dataset == 'scpp':
        require(data.ndim == 2 and data.shape[1] >= 1, 'ScanNet++ labels must have a first column')
        labels = data[:, 0]
    else:
        require(data.ndim == 1 or (data.ndim == 2 and data.shape[1] == 1), 'invalid ScanNet200 label shape')
        labels = data.reshape(-1)
    require(labels.shape == (n_points,), 'coordinate and label point counts differ')
    if labels.size:
        require(bool(np.all(labels >= -1)) and bool(np.all(labels < number_of_classes)),
                'source label outside valid class range')
    return labels, before


def project_base(labels, space):
    result = np.full(labels.shape, -1, dtype=np.int16)
    for raw_id, base_id in space.base_raw.items():
        result[labels == raw_id] = base_id
    require(bool(np.all((result == -1) | ((result >= 0) & (result < len(space.base_names))))),
            'base projection produced an invalid value')
    return result


def authorized_mask(labels, raw_id, allowed_raw_ids, space):
    require(raw_id in allowed_raw_ids and raw_id in space.novel_raw,
            'class/sample pair is not authorized for a novel mask')
    return np.asarray(labels == raw_id, dtype=np.bool_)


def gather_by_point_ids(values, point_ids):
    values = np.asarray(values)
    point_ids = np.asarray(point_ids)
    require(values.ndim == 1 and point_ids.ndim == 1, 'point arrays must be one-dimensional')
    require(np.issubdtype(point_ids.dtype, np.integer), 'point IDs must be integers')
    if point_ids.size:
        require(bool(np.all(point_ids >= 0)) and bool(np.all(point_ids < len(values))), 'point ID out of bounds')
    return values[point_ids]


def save_array_exclusive(path, values):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('xb') as stream:
        np.save(stream, values, allow_pickle=False)
    return file_digest(path)


def save_json_exclusive(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')
    with path.open('xb') as stream:
        stream.write(data)
    return digest_bytes(data)


def read_support(entry, spec, space):
    dataset, shot, fold = entry['dataset'], entry['shot'], entry['regis']
    require(dataset in SPECS and type(shot) is int and shot in (1, 5), 'invalid ledger dataset or shot')
    require(type(fold) is int and 1 <= fold <= 5, 'invalid ledger fold')
    row_id = '{}_k{}_r{}'.format(dataset, shot, fold)
    require(entry['id'] == row_id, 'ledger ID does not match its dataset, shot and fold')
    info = entry['support']
    require(info.get('matches_ledger_sha256') is True and info.get('count_and_shots_match') is True,
            'P0 support audit did not pass')
    expected_name = '{}_regis_{}_{}.txt'.format(dataset, shot, fold * 10)
    root = Path(spec['root']).resolve(strict=True)
    path = root / expected_name
    require(info['path'] == str(path) and not path.is_symlink() and path.is_file(), 'unexpected support-list path')
    require(path.resolve(strict=True) == path, 'support list escapes dataset root')
    source = path.read_bytes()
    sha = digest_bytes(source)
    require(HEX256.fullmatch(sha) is not None and sha == info['ledger_sha256'] == info['sha256'],
            'support-list SHA256 mismatch')
    records, counts, pairs = [], collections.Counter(), set()
    for line_number, line in enumerate(source.decode('utf-8').splitlines(), 1):
        require(bool(line.strip()), 'blank line in support list')
        fields = line.split()
        require(len(fields) == 2 and fields[0].isascii() and fields[0].isdigit(), 'malformed support line')
        raw_id = int(fields[0])
        require(str(raw_id) == fields[0] and raw_id in space.novel_raw, 'support class is not an official novel class')
        relative = validate_relative_sample(fields[1], spec['train_prefixes'])
        checked_sample_dir(root, relative, spec['train_prefixes'])
        require((raw_id, relative) not in pairs, 'duplicate class/sample pair within a support list')
        pairs.add((raw_id, relative))
        counts[raw_id] += 1
        records.append({'line': line_number, 'raw_id': raw_id,
                        'basefirst_id': space.raw_id_to_basefirst[raw_id], 'relative_path': relative})
    require(set(counts) == space.novel_raw, 'support class set differs from the official novel set')
    require(len(counts) == spec['num_novel'] and all(v == shot for v in counts.values()), 'incorrect per-class shot count')
    require(len(records) == spec['num_novel'] * shot, 'incorrect support registration count')
    require(info['expected_classes'] == spec['num_novel'] and info['expected_shot'] == shot and
            info['registrations'] == len(records) and info['unique_class_scene_pairs'] == len(pairs) and
            info['per_class_shots'] == {str(k): v for k, v in counts.items()},
            'support lines disagree with the P0 ledger')
    return {'id': row_id, 'dataset': dataset, 'shot': shot, 'fold': fold,
            'support_sha256': sha, 'support_path': path, 'records': records}


def load_registrations(ledger, specs, spaces):
    entries = ledger.get('entries')
    require(isinstance(entries, list) and len(entries) == 20, 'expected 20 P0 ledger entries')
    rows = []
    for entry in entries:
        dataset = entry.get('dataset')
        require(dataset in specs, 'unknown ledger dataset')
        rows.append(read_support(entry, specs[dataset], spaces[dataset]))
    expected = {(d, k, f) for d in specs for k in (1, 5) for f in range(1, 6)}
    actual = {(r['dataset'], r['shot'], r['fold']) for r in rows}
    require(len(actual) == len(rows) and actual == expected, 'ledger does not cover the expected four settings and folds')
    return sorted(rows, key=lambda r: r['id'])


def enumerate_samples(spec):
    root = Path(spec['root']).resolve(strict=True)
    samples = []
    for prefix in spec['train_prefixes']:
        directory = root / prefix
        require(not directory.is_symlink() and directory.is_dir() and directory.resolve(strict=True) == directory,
                'invalid train directory')
        for item in sorted(directory.iterdir(), key=lambda p: p.name):
            if item.is_symlink():
                raise ValueError('linked entries are not allowed in train directories')
            if item.is_dir():
                relative = '{}/{}'.format(prefix, item.name)
                checked_sample_dir(root, relative, spec['train_prefixes'])
                samples.append(relative)
    require(bool(samples), 'no training samples found')
    return samples


def scene_fields(relative):
    prefix, sample = PurePosixPath(relative).parts
    if prefix == CHUNK_PREFIX:
        parts = sample.rsplit('_', 1)
        require(len(parts) == 2 and parts[1].isdigit() and parts[0], 'invalid chunk name')
        return parts[0], relative
    return sample, None


def check_geometry(sample):
    signatures = {}
    n_points = None
    coord_sha = None
    for filename in GEOMETRY_FILES:
        path = checked_sample_file(sample, filename)
        before = file_signature(path)
        array = np.load(str(path), mmap_mode='r', allow_pickle=False)
        require(array.ndim == 2 and array.shape[1] == 3 and np.issubdtype(array.dtype, np.number),
                'geometry array must have shape (N, 3) and numeric dtype')
        if n_points is None:
            n_points = int(array.shape[0])
            require(n_points > 0, 'empty geometry sample')
            coord_sha = file_digest(path)
        else:
            require(array.shape[0] == n_points, 'geometry point counts differ')
        del array
        require(file_signature(path) == before, 'geometry changed during inspection')
        signatures[path] = before
    return n_points, coord_sha, signatures


def export_sample(output, dataset, spec, space, relative, allowed_raw_ids):
    sample = checked_sample_dir(spec['root'], relative, spec['train_prefixes'])
    n_points, coord_sha, signatures = check_geometry(sample)
    label_path = checked_sample_file(sample, spec['label_file'])
    labels, label_signature = read_source_labels(label_path, dataset, len(space.all_names), n_points)
    signatures[label_path] = label_signature
    scene, relative_chunk = scene_fields(relative)
    base = project_base(labels, space)
    masks = {}
    for raw_id in sorted(allowed_raw_ids):
        mask = authorized_mask(labels, raw_id, allowed_raw_ids, space)
        positives = int(np.count_nonzero(mask))
        require(positives > 0, 'registered class has no positive points in the registered sample')
        require(not bool(np.any(mask & (base != -1))), 'novel mask overlaps protected base labels')
        rel = 'masks/{}/{}/{}.npy'.format(dataset, raw_id, relative)
        sha = save_array_exclusive(output / rel, mask)
        saved = np.load(str(output / rel), allow_pickle=False)
        require(saved.dtype == np.bool_ and saved.shape == mask.shape and np.array_equal(saved, mask),
                'written support mask failed verification')
        masks[raw_id] = {'mask_path': rel, 'mask_sha256': sha, 'positive_count': positives}
    base_rel = 'base/{}/{}.npy'.format(dataset, relative)
    base_sha = save_array_exclusive(output / base_rel, base)
    saved = np.load(str(output / base_rel), allow_pickle=False)
    require(saved.dtype == np.int16 and saved.shape == base.shape and np.array_equal(saved, base),
            'written base labels failed verification')
    base_record = {'path': base_rel, 'sha256': base_sha, 'n_points': n_points,
                   'coord_sha256': coord_sha, 'scene': scene, 'relative_chunk': relative_chunk}
    return base_record, masks, signatures


def progress(event, **values):
    print(json.dumps(dict(event=event, **values), sort_keys=True), flush=True)


def create_run(name):
    require(RUN_NAME.fullmatch(name) is not None, 'run name must be a single safe path component')
    require(PROJECT.is_dir() and not PROJECT.is_symlink(), 'invalid project directory')
    if not OUTPUT_PARENT.exists():
        OUTPUT_PARENT.mkdir(mode=0o700)
    require(OUTPUT_PARENT.is_dir() and not OUTPUT_PARENT.is_symlink(), 'invalid output parent')
    require(OUTPUT_PARENT.resolve(strict=True) == PROJECT.resolve(strict=True) / 'budget_assets', 'invalid output location')
    output = OUTPUT_PARENT / name
    output.mkdir(mode=0o700, exist_ok=False)
    return output


def run_export(run_name, smoke=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CUDA_VISIBLE_DEVICES must be explicitly empty')
    os.umask(0o077)
    ledger_bytes = LEDGER.read_bytes()
    ledger_sha = digest_bytes(ledger_bytes)
    ledger = json.loads(ledger_bytes)
    spaces, class_sha = {}, {}
    for dataset, spec in SPECS.items():
        spaces[dataset], class_sha[dataset] = load_class_space(spec)
    rows = load_registrations(ledger, SPECS, spaces)
    inventory = {dataset: enumerate_samples(spec) for dataset, spec in SPECS.items()}
    inventory_sets = {dataset: set(paths) for dataset, paths in inventory.items()}
    allowed = collections.defaultdict(set)
    for row in rows:
        for record in row['records']:
            key = (row['dataset'], record['relative_path'])
            require(key[1] in inventory_sets[key[0]], 'registered sample absent from train inventory')
            allowed[key].add(record['raw_id'])
    output = create_run(run_name)
    progress('validated', output=str(output), registrations=len(rows),
             registration_lines=sum(len(r['records']) for r in rows),
             train_samples={d: len(v) for d, v in inventory.items()}, smoke=smoke)
    selected = None
    if smoke:
        selected = set()
        for dataset in SPECS:
            row = next(r for r in rows if r['dataset'] == dataset and r['shot'] == 1 and r['fold'] == 1)
            rel = row['records'][0]['relative_path']
            selected.add((dataset, rel))
            scene, chunk = scene_fields(rel)
            if chunk is not None:
                original = 'train/' + scene
                require(original in inventory_sets[dataset], 'chunk scene absent from original train inventory')
                selected.add((dataset, original))
    base_records = {d: {} for d in SPECS}
    mask_records = {}
    input_signatures = {}
    total = len(selected) if smoke else sum(len(v) for v in inventory.values())
    completed = 0
    for dataset, spec in SPECS.items():
        for relative in inventory[dataset]:
            key = (dataset, relative)
            if selected is not None and key not in selected:
                continue
            base, masks, signatures = export_sample(output, dataset, spec, spaces[dataset], relative, allowed[key])
            base_records[dataset][relative] = base
            input_signatures.update(signatures)
            for raw_id, mask in masks.items():
                mask_records[(dataset, relative, raw_id)] = mask
            completed += 1
            if smoke or completed == 1 or completed % 25 == 0 or completed == total:
                progress('sample', completed=completed, total=total, dataset=dataset, relative_path=relative,
                         n_points=base['n_points'], authorized_masks=len(masks))
    require(completed == total, 'not all selected samples were exported')
    for path, signature in input_signatures.items():
        require(file_signature(path) == signature, 'training input changed during export')
    require(digest_bytes(LEDGER.read_bytes()) == ledger_sha, 'P0 ledger changed during export')
    for dataset, spec in SPECS.items():
        require(file_digest(spec['class_file']) == class_sha[dataset], 'class table changed during export')
    for row in rows:
        require(file_digest(row['support_path']) == row['support_sha256'], 'support list changed during export')
    if smoke:
        result = {'schema': 'pdcat_budget_smoke_v1', 'complete': False, 'ledger_sha256': ledger_sha,
                  'all_20_lists_validated': True, 'registration_lines_validated': sum(len(r['records']) for r in rows),
                  'samples': base_records,
                  'masks': [dict(dataset=d, relative_path=p, raw_id=c, **m)
                            for (d, p, c), m in sorted(mask_records.items())],
                  'mask_false_semantics': 'unknown, never a general negative'}
        save_json_exclusive(output / 'smoke_report.json', result)
        progress('smoke_complete', output=str(output), samples=completed, masks=len(mask_records))
        return
    registry_index = {}
    for row in rows:
        records = []
        for record in row['records']:
            relative, raw_id = record['relative_path'], record['raw_id']
            base = base_records[row['dataset']][relative]
            mask = mask_records[(row['dataset'], relative, raw_id)]
            records.append(dict(record, **mask, n_points=base['n_points'], coord_sha256=base['coord_sha256'],
                                scene=base['scene'], relative_chunk=base['relative_chunk']))
        registry = {'schema': 'pdcat_budget_registration_v1', 'dataset': row['dataset'],
                    'shot': row['shot'], 'fold': row['fold'], 'support_sha256': row['support_sha256'],
                    'records': records, 'mask_false_semantics': 'unknown, never a general negative'}
        relative = 'registrations/{}.json'.format(row['id'])
        sha = save_json_exclusive(output / relative, registry)
        registry_index[row['id']] = {'path': relative, 'sha256': sha, 'dataset': row['dataset'],
                                     'shot': row['shot'], 'fold': row['fold'], 'support_sha256': row['support_sha256']}
    datasets = {}
    for dataset, spec in SPECS.items():
        space = spaces[dataset]
        datasets[dataset] = {
            'original_geometry_root': str(spec['root']), 'classes': space.classes,
            'base_names': space.base_names, 'novel_names': space.novel_names,
            'raw_id_to_basefirst': {str(k): v for k, v in sorted(space.raw_id_to_basefirst.items())},
            'official_class_table_sha256': class_sha[dataset],
            'geometry_filenames': list(GEOMETRY_FILES), 'allowed_train_prefixes': list(spec['train_prefixes']),
            'base_labels': base_records[dataset],
        }
    adapter = {
        'schema': 'pdcat_budget_adapter_v1', 'complete': True,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_ledger_sha256': ledger_sha, 'exporter_sha256': file_digest(Path(__file__).resolve()),
        'datasets': datasets, 'registrations': registry_index,
        'base_label_schema': 'int16, original point order; -1 means unknown',
        'mask_schema': 'bool, original point order; true is authorized positive, false is unknown',
        'coord_sha256_schema': 'SHA256 of the entire original coord.npy file, including its header',
        'point_ids_schema': 'apply the same original-point indices to geometry, base labels and masks',
        'calibration_policy': 'only authorized positive masks and base GT; mask false is not a general negative',
        'access_policy': 'read only listed geometry files and exported labels; do not read original GT',
    }
    adapter_sha = save_json_exclusive(output / 'adapter.json', adapter)
    progress('complete', output=str(output), samples=completed, unique_masks=len(mask_records),
             registration_lines=sum(len(r['records']) for r in rows), adapter_sha256=adapter_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True, help='new single-component directory name under budget_assets')
    parser.add_argument('--smoke', action='store_true', help='validate all registrations and export three small samples')
    args = parser.parse_args()
    try:
        run_export(args.run_name, args.smoke)
    except Exception as exc:
        print('EXPORT_FAILED: {}: {}'.format(type(exc).__name__, exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
