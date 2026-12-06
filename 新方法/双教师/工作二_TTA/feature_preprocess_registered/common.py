#!/usr/bin/env python3
"""Hash-bound identities and safe I/O for registered feature preprocessing."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_registered_20261108'
PROTOCOL_SHA = 'bee39dff1942105462abc2fb1b6d83e036cd549d0a99948a0139fa52a39d72c8'
LEDGER_SHA = 'e9f60a8d4f35e779b790a1ffb531c6c4873f6185aa7936495a1075f5c66096d0'
SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
SELECT_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
SUPPORT_FILES = {'source_support.npz', 'control_memory.npz', 'manifest.json'}
MANIFEST_FIELDS = {'schema_version', 'common_sha256', 'select_worker_sha256', 'full_worker_sha256',
                   'evaluator_sha256', 'runtime_sha256', 'dispatcher_sha256', 'supervisor_sha256',
                   'protocol_sha256', 'ledger_sha256'}
CODE_KEYS = dict(common='common_sha256', select='select_worker_sha256', full='full_worker_sha256',
                 evaluate='evaluator_sha256', runtime='runtime_sha256',
                 dispatcher='dispatcher_sha256', supervisor='supervisor_sha256')
FIXED = {
    'core': ('work2_feature_preprocess_20261108/code_v1/operators.py', '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39'),
    'adapter': ('work2_feature_preprocess_20261108/code_v1/run.py', '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea'),
    'extractor': ('work2_joint_20261106/code/feature_io.py', '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'),
    'full_reference': ('work2_score_full_20261108/code_v1/run.py', 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9'),
    'cache_worker': ('work2_frozen_cache_20261108/code_v1/run.py', '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c'),
    'reference_evaluator': ('work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py', '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db')}
W_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
OFFICIAL_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def bind(path, expected):
    path = Path(path)
    need(isinstance(expected, str) and HEX.fullmatch(expected) is not None
         and path.is_file() and not path.is_symlink() and sha(path) == expected,
         'missing file or SHA differs: ' + str(path))


def read_json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            need(key not in value, 'duplicate JSON key')
            value[key] = item
        return value
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON constant')))


def write_json(path, value, replace=False):
    import os
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(str(target), str(path))


def write_npz(path, arrays):
    need(all(isinstance(x, np.ndarray) and x.dtype.kind != 'O' for x in arrays.values()), 'unsafe NPZ arrays')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)


def safe_path(root, member):
    root = Path(root)
    need(isinstance(member, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', member)
         and member not in ('.', '..') and root.is_dir() and not root.is_symlink(), 'unsafe member path')
    path = root / member
    need(path.is_file() and not path.is_symlink() and path.resolve().parent == root.resolve(), 'unsafe or missing member')
    return path


def checked_npz(path, expected):
    path = Path(path); bind(path, expected)
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key].copy() for key in data.files}
    need(all(x.dtype.kind != 'O' for x in result.values()), 'object NPZ')
    bind(path, expected)
    return result


def module_at(path, expected, name):
    bind(path, expected)
    spec = importlib.util.spec_from_file_location(name, str(Path(path).resolve()))
    need(spec is not None and spec.loader is not None, 'module import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, expected)
    return module


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def add_arguments(parser):
    parser.add_argument('--regis', type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--out-dir', required=True)
    return parser


def _validate_entry(entry, regis):
    fields = {'regis', 'physical_gpu', 'rows', 'scans', 'rooms', 'config_path', 'config_sha256',
              'checkpoint_path', 'checkpoint_sha256', 'model_state_sha256', 'registration_sha256',
              'plan_path', 'plan_sha256', 'support_dir', 'support_seal_sha256', 'support_files',
              'old_selection_dir', 'old_selection_seal_sha256', 'old_selection_files', 'raw_selection',
              'previous_prediction_dirs', 'previous_prediction_seals', 'provenance'}
    need(isinstance(entry, dict) and set(entry) == fields and type(entry['regis']) is int
         and entry['regis'] == regis and entry['physical_gpu'] == (1 if regis in (2, 4) else 7), 'ledger entry schema')
    for key in ('rows', 'scans', 'rooms'):
        need(type(entry[key]) is int and entry[key] > 0, 'ledger count')
    for key, value in entry.items():
        if key.endswith('_sha256'):
            need(isinstance(value, str) and HEX.fullmatch(value), 'ledger digest')
        if key.endswith('_path') or key.endswith('_dir'):
            need(isinstance(value, str) and PurePosixPath(value).is_absolute(), 'ledger absolute path')
    need(set(entry['support_files']) == SUPPORT_FILES and set(entry['old_selection_files']) == SELECT_FILES
         and set(entry['previous_prediction_dirs']) == set(entry['previous_prediction_seals']) == set(map(str, SEEDS)),
         'ledger member inventory')
    for values in (entry['support_files'], entry['old_selection_files'], entry['previous_prediction_seals']):
        need(all(isinstance(x, str) and HEX.fullmatch(x) for x in values.values()), 'ledger member SHA')
    need(all(PurePosixPath(x).is_absolute() for x in entry['previous_prediction_dirs'].values()), 'prediction directory')
    need(set(entry['raw_selection']) == {'lambda_rel', 'temperature', 'alpha'} and entry['provenance'], 'ledger raw selection')


def load_context(args, role, check=lambda: None):
    need(role in ('select', 'full', 'evaluate') and args.regis in (2, 3, 4, 5), 'worker role')
    manifest_path = Path(args.manifest)
    need(manifest_path == ROOT/'plans_v1/code_manifest_v1.json', 'fixed manifest path')
    bind(manifest_path, args.manifest_sha256); manifest = read_json(manifest_path)
    need(isinstance(manifest, dict) and set(manifest) == MANIFEST_FIELDS
         and type(manifest['schema_version']) is int and manifest['schema_version'] == 1
         and manifest['protocol_sha256'] == PROTOCOL_SHA and manifest['ledger_sha256'] == LEDGER_SHA,
         'manifest schema or fixed identity')
    need(all(isinstance(v, str) and HEX.fullmatch(v) for k, v in manifest.items() if k != 'schema_version'), 'manifest SHA')
    paths = {key: ROOT/'code_v1'/(key+'.py') for key in ('common', 'select', 'full', 'evaluate', 'runtime')}
    paths.update(dispatcher=ROOT/'code_dispatch_v1/dispatch.py', supervisor=ROOT/'supervision_v1/supervise.py',
                 protocol=ROOT/'protocol_v1.md', ledger=ROOT/'plans_v1/source_ledger.json')
    paths.update({key: BASE/value[0] for key, value in FIXED.items()})
    bind(paths['ledger'], LEDGER_SHA); ledger = read_json(paths['ledger'])
    need(set(ledger) == {'schema_version', 'entries'} and ledger['schema_version'] == 1
         and set(ledger['entries']) == {'2', '3', '4', '5'}, 'ledger inventory')
    for number in (2, 3, 4, 5):
        _validate_entry(ledger['entries'][str(number)], number)
    entry = ledger['entries'][str(args.regis)]
    ctx = dict(regis=args.regis, entry=entry, manifest=manifest, manifest_path=manifest_path,
               manifest_sha256=args.manifest_sha256, ledger_sha256=LEDGER_SHA,
               protocol_sha256=PROTOCOL_SHA, paths=paths)
    out = Path(args.out_dir)
    need(out.is_absolute() and out.parent == ROOT/'runs' and not out.is_symlink()
         and out.name.startswith('regis{}_'.format(args.regis)), 'registered output path')
    for path in list(paths.values()) + [entry[k] for k in ('config_path', 'checkpoint_path', 'plan_path', 'support_dir', 'old_selection_dir')]:
        need(not overlaps(out, path), 'output overlaps fixed input')
    rebind_context(ctx, check)
    return ctx


def rebind_context(ctx, check=lambda: None):
    check(); bind(ctx['manifest_path'], ctx['manifest_sha256'])
    for key, field in CODE_KEYS.items():
        check(); bind(ctx['paths'][key], ctx['manifest'][field])
    for key, digest in (('protocol', PROTOCOL_SHA), ('ledger', LEDGER_SHA)):
        check(); bind(ctx['paths'][key], digest)
    for key, (_, digest) in FIXED.items():
        check(); bind(ctx['paths'][key], digest)
    entry = ctx['entry']
    for name in ('config', 'checkpoint', 'plan'):
        check(); bind(Path(entry[name+'_path']), entry[name+'_sha256'])
    bind(ctx['manifest_path'], ctx['manifest_sha256'])


def path_sha(ctx, key):
    if key in CODE_KEYS:
        return ctx['manifest'][CODE_KEYS[key]]
    if key in FIXED:
        return FIXED[key][1]
    if key == 'protocol':
        return ctx['protocol_sha256']
    if key == 'ledger':
        return ctx['ledger_sha256']
    raise ValueError('unknown fixed path: ' + str(key))


def base_inputs(ctx, role):
    need(role in ('select', 'full', 'evaluate'), 'input role')
    entry = ctx['entry']
    return dict(regis=ctx['regis'], manifest=ctx['manifest_sha256'], ledger=ctx['ledger_sha256'],
                protocol=ctx['protocol_sha256'], common=ctx['manifest']['common_sha256'],
                worker=ctx['manifest'][CODE_KEYS[role]], runtime_worker=ctx['manifest']['runtime_sha256'],
                core=FIXED['core'][1], adapter_worker=FIXED['adapter'][1], extractor=FIXED['extractor'][1],
                full_reference=FIXED['full_reference'][1], cache_worker=FIXED['cache_worker'][1],
                reference_evaluator=FIXED['reference_evaluator'][1], config=entry['config_sha256'],
                checkpoint=entry['checkpoint_sha256'], model_state=entry['model_state_sha256'],
                registration=entry['registration_sha256'], plan=entry['plan_sha256'],
                source_support_seal=entry['support_seal_sha256'], support_files=entry['support_files'],
                old_selection_seal=entry['old_selection_seal_sha256'], old_selection_files=entry['old_selection_files'])


def prediction_inputs(ctx, expected, seal):
    need(isinstance(expected, str) and HEX.fullmatch(expected), 'selection seal SHA')
    value = base_inputs(ctx, 'full')
    value.update(selection_seal=expected, selection_files=seal['files'], selection_inputs=seal['inputs'])
    return value


def verify_seal(root, filename, expected, stage=None, regis=None, inputs=None, member_names=None, check=lambda: None):
    path = safe_path(root, filename); bind(path, expected); seal = read_json(path)
    need(isinstance(seal, dict) and seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and isinstance(seal.get('files'), dict), 'seal schema')
    if stage is not None:
        need(seal.get('stage') == stage, 'seal stage')
    if regis is not None:
        need(type(seal.get('regis')) is int and seal['regis'] == regis, 'seal registration')
    if inputs is not None:
        need(seal.get('inputs') == inputs, 'seal input identity')
    if member_names is not None:
        need(set(seal['files']) == set(member_names), 'seal inventory')
    for member, digest in seal['files'].items():
        check(); bind(safe_path(root, member), digest)
    bind(path, expected)
    return seal


def rebind_seal(root, filename, expected, seal, check=lambda: None, skip=()):
    path = safe_path(root, filename); bind(path, expected)
    need(read_json(path) == seal, 'seal changed')
    for member, digest in seal['files'].items():
        if member not in skip:
            check(); bind(safe_path(root, member), digest)
    bind(path, expected)


def load_plan(ctx, check=lambda: None):
    entry = ctx['entry']; path = Path(entry['plan_path']); check(); bind(path, entry['plan_sha256'])
    plan = read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('num_classes') == 57 and plan.get('num_base') == 12
         and plan.get('source_seeds') == list(SEEDS) and plan.get('official_scene_count') == 312
         and plan.get('official_index_sha256') == OFFICIAL_SHA
         and plan.get('registration') == ctx['regis'], 'registered plan identity')
    for key in ('checkpoint_sha256', 'config_sha256', 'model_state_sha256', 'registration_sha256'):
        need(plan.get(key) == entry[key], 'plan source identity: '+key)
    need(plan.get('extractor_sha256') == FIXED['extractor'][1] and plan.get('allowed_support_split') == 'train', 'plan source semantics')
    rows = plan['scenes']; names = [x['scene'] for x in rows]
    need(len(names) == len(set(names)) == 312 and names == sorted(names)
         and len({x['physical_room'] for x in rows}) == 142 and sum(x['points'] for x in rows) == 49540568,
         'plan geometry inventory')
    need(not set(x['physical_room'] for x in rows) & set(plan['train_physical_rooms']), 'support/query room overlap')
    for row in rows:
        need(re.fullmatch(r'scene\d{4}_\d{2}', row['scene']) and row['physical_room'] == row['scene'][:9]
             and type(row['points']) is int and row['points'] > 0 and set(row['geometry']) == {'coord', 'color', 'normal'}, 'plan scene')
        for item in row['geometry'].values():
            need(set(item) == {'path', 'sha256', 'shape', 'dtype', 'bytes'} and Path(item['path']).is_absolute()
                 and HEX.fullmatch(item['sha256']) and type(item['bytes']) is int and item['bytes'] > 0,
                 'geometry descriptor')
    check(); bind(Path(plan['official_index_path']), OFFICIAL_SHA)
    actual = sorted(x.strip() for x in Path(plan['official_index_path']).read_text(encoding='utf-8').splitlines() if x.strip())
    need(actual == names, 'official scene list differs')
    bind(path, entry['plan_sha256'])
    return plan, rows


def load_support(ctx, check=lambda: None):
    entry = ctx['entry']; root = Path(entry['support_dir'])
    seal = verify_seal(root, 'support_seal.json', entry['support_seal_sha256'], stage='full', check=check)
    need(seal.get('query_labels_read') is False and seal.get('same_pass') is True and len(seal['files']) == 6
         and all(seal['files'].get(k) == v for k, v in entry['support_files'].items()), 'support provenance')
    inp = seal['inputs']
    need(inp.get('config') == entry['config_sha256'] and inp.get('checkpoint') == entry['checkpoint_sha256']
         and inp.get('registration') == entry['registration_sha256'] and inp.get('extractor') == FIXED['extractor'][1], 'support model identity')
    source = checked_npz(safe_path(root, 'source_support.npz'), entry['support_files']['source_support.npz'])
    bank = checked_npz(safe_path(root, 'control_memory.npz'), entry['support_files']['control_memory.npz'])
    manifest = read_json(safe_path(root, 'manifest.json'))
    need(manifest.get('regis') == ctx['regis'] and manifest.get('shot') == 5 and manifest.get('num_classes') == 57
         and manifest.get('num_base') == 12 and manifest.get('control_nodes') == entry['rows']
         and manifest.get('source_checkpoint_sha256') == entry['checkpoint_sha256']
         and manifest.get('source_config_sha256') == entry['config_sha256']
         and manifest.get('registration_sha256') == entry['registration_sha256']
         and manifest.get('source_model_state_sha256') == entry['model_state_sha256']
         and manifest.get('same_pass') is True and manifest.get('query_gt_used') is False, 'support manifest identity')
    rebind_seal(root, 'support_seal.json', entry['support_seal_sha256'], seal, check)
    return source, bank, manifest, seal


def load_old_selection(ctx, check=lambda: None):
    entry = ctx['entry']; root = Path(entry['old_selection_dir'])
    seal = verify_seal(root, 'selection_seal.json', entry['old_selection_seal_sha256'],
                       stage='select', member_names=SELECT_FILES, check=check)
    need(seal.get('query_labels_read') is False and seal['files'] == entry['old_selection_files'], 'old selection identity')
    inp = seal['inputs']
    need(inp.get('config') == entry['config_sha256'] and inp.get('checkpoint') == entry['checkpoint_sha256']
         and inp.get('registration') == entry['registration_sha256']
         and inp.get('source_model_state') == entry['model_state_sha256']
         and inp.get('support_seal') == entry['support_seal_sha256']
         and inp.get('plan') == entry['plan_sha256'], 'old selection source')
    selection = read_json(safe_path(root, 'selection.json'))
    models = checked_npz(safe_path(root, 'models.npz'), seal['files']['models.npz'])
    oof = checked_npz(safe_path(root, 'support_oof.npz'), seal['files']['support_oof.npz'])
    raw = selection['variants']['linear']
    need(all(raw[k] == v for k, v in entry['raw_selection'].items()), 'old raw tuple')
    rebind_seal(root, 'selection_seal.json', entry['old_selection_seal_sha256'], seal, check)
    return seal, selection, models, oof


def load_selection(ctx, root, expected, check=lambda: None):
    root = Path(root); path = safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('regis') == ctx['regis'] and seal.get('query_labels_read') is False
         and seal.get('inputs') == base_inputs(ctx, 'select') and set(seal.get('files', {})) == SELECT_FILES,
         'new selection identity')
    for member, digest in seal['files'].items():
        if member != 'support_oof.npz':
            check(); bind(safe_path(root, member), digest)
    selection = read_json(safe_path(root, 'selection.json'))
    models = checked_npz(safe_path(root, 'models.npz'), seal['files']['models.npz'])
    need(selection.get('regis') == ctx['regis'] and selection.get('query_labels_read') is False
         and set(selection.get('variants', {})) == {'raw', 'l2', 'cl2'} and len(selection.get('grid', [])) == 37,
         'selection structural identity')
    rebind_seal(root, 'selection_seal.json', expected, seal, check, skip=('support_oof.npz',))
    return selection, models, seal
