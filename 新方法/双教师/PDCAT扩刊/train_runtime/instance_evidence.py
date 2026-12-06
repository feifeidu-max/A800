#!/usr/bin/env python3
"""CPU-only instance evidence projection; no original labels are read.

`audit` writes geometry diagnostics with all evidence marked unknown. `project`
requires a per-file-bound producer manifest and a reviewed support-independent
lineage; historical caches lacking that proof cannot be used for strict output.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

import numpy as np

PROJECT = Path('/chencen005/users/duqifei/pdcat_ext_train_v1')
BUDGET = PROJECT / 'budget_assets/full_20261125T110940Z/adapter.json'
BUDGET_SHA_EXPECTED = '672e8304e3f77d0beec783b0c2dea819c1b86c6f15f05b14a954fa200a3f05bb'
OUTPUT_ROOT = PROJECT / 'instance_evidence'
CACHE = Path('/chencen005/users/duqifei/open3dis_cache')
SOURCES = {
    'sc200_raw': ('sc200', CACHE / 'point_evidence_v4/isb/train'),
    'sc200_rescore': ('sc200', CACHE / 'p2_fix_rescore_v2/isb_train'),
    'sc200_bprime': ('sc200', CACHE / 'p2_bprime_v1/regis2'),
    'scpp_raw': ('scpp', CACHE / 'scannetpp_full/point_evidence_v1_scannetpp'),
    'sc200_reprojected': ('sc200', OUTPUT_ROOT / 'source_sc200_cpu_20261125_02'),
    'scpp_reprojected': ('scpp', OUTPUT_ROOT / 'source_scpp_cpu_20261125_02'),
}
CLASS_FILES = {
    'sc200': PROJECT / 'repo/pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py',
    'scpp': PROJECT / 'repo/pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py',
}
PRODUCERS = {
    'sc200': Path('/chencen005/users/duqifei/open3dis_repo/tools/extract_point_evidence_v1.py'),
    'scpp': Path('/chencen005/users/duqifei/open3dis_repo/tools/extract_point_evidence_scannetpp_v1.py'),
}
SAFE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*\Z')
HEX256 = re.compile(r'[0-9a-f]{64}\Z')
# Populated only after a source manifest and its complete lineage are independently reviewed.
APPROVED_SOURCE_MANIFEST_SHA256 = frozenset()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def digest(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'missing or linked file: {}'.format(path))
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            'file changed while hashing: {}'.format(path))
    return h.hexdigest()


def names_digest(names):
    return hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def load_json(path):
    with Path(path).open('r', encoding='utf-8') as stream:
        return json.load(stream)


def save_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
    with Path(path).open('xb') as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def save_array(path, value):
    with Path(path).open('xb') as stream:
        np.save(stream, value, allow_pickle=False)
    return digest(path)


def literal_assignment(path, name):
    tree = ast.parse(Path(path).read_bytes(), filename=str(path))
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            values.append(ast.literal_eval(node.value))
    require(len(values) == 1 and isinstance(values[0], (tuple, list)), 'invalid class list: {}'.format(name))
    return list(values[0])


def name_bijection(source_names, target_names):
    for names in (source_names, target_names):
        require(isinstance(names, list) and all(isinstance(n, str) and n for n in names), 'invalid class names')
        require(len(names) == len(set(names)), 'duplicate class names')
    require(len(source_names) == len(target_names) and set(source_names) == set(target_names),
            'class spaces are not name-bijective')
    index = {name: i for i, name in enumerate(target_names)}
    return np.asarray([index[n] for n in source_names], dtype=np.int16)


def class_contract(dataset, ds):
    path = CLASS_FILES[dataset]
    sha = digest(path)
    require(sha == ds['official_class_table_sha256'], 'official class table differs from budget')
    canonical = literal_assignment(path, 'CLASS_LABELS_BASE_NOVEL')
    base = literal_assignment(path, 'CLASS_LABELS_BASE')
    target = ds['classes']
    mapping = name_bijection(canonical, target)
    require(base == ds['base_names'] and target == ds['base_names'] + ds['novel_names'], 'budget class tables disagree')
    return {'canonical_names': canonical, 'basefirst_names': target,
            'canonical_names_sha256': names_digest(canonical), 'basefirst_names_sha256': names_digest(target),
            'canonical_to_basefirst': mapping.tolist(), 'official_class_table': str(path),
            'official_class_table_sha256': sha}


def safe_relative(value):
    require(isinstance(value, str) and '\\' not in value, 'invalid sample path')
    p = PurePosixPath(value)
    require(not p.is_absolute() and len(p.parts) == 2 and str(p) == value and
            all(SAFE_NAME.fullmatch(part) for part in p.parts), 'invalid sample path')
    return p


def read_geometry(ds, relative):
    p = safe_relative(relative)
    require(p.parts[0] in ds['allowed_train_prefixes'], 'sample outside training prefixes')
    root = Path(ds['original_geometry_root']).resolve(strict=True)
    path = root.joinpath(*p.parts, 'coord.npy')
    require(path.is_file() and not path.is_symlink() and inside(path.resolve(strict=True), root), 'missing geometry')
    record = ds['base_labels'][relative]
    require(digest(path) == record['coord_sha256'], 'geometry SHA256 differs from budget')
    a = np.load(str(path), mmap_mode='r', allow_pickle=False)
    require(a.dtype == np.dtype('float32') and a.shape == (record['n_points'], 3), 'geometry must be float32 Nx3')
    require(bool(np.isfinite(a).all()), 'nonfinite geometry')
    return a


def scalar(z, key):
    require(key in z.files and z[key].ndim == 0, 'missing or nonscalar {}'.format(key))
    return z[key].item()


def load_evidence(path, scene, n_points, variant='raw'):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'missing cache: {}'.format(path))
    sha = digest(path)
    with np.load(str(path), allow_pickle=False) as z:
        fields = list(z.files)
        require(scalar(z, 'scene_id') == scene, 'cache scene name mismatch')
        require(int(scalar(z, 'n' if variant == 'rescore' else 'n_vertices')) == n_points, 'cache point count mismatch')
        keys = ('top1_plain_s150', 'conf_plain_s150', 'valid_orig') if variant == 'rescore' else ('top1', 'conf', 'valid')
        require(all(k in fields for k in keys), 'missing required teacher field')
        labels, conf, valid = [np.asarray(z[k]) for k in keys]
        require(labels.shape == conf.shape == valid.shape == (n_points,), 'teacher array length mismatch')
        require(np.issubdtype(labels.dtype, np.signedinteger) and conf.dtype == np.float32 and valid.dtype == np.bool_,
                'unexpected teacher array dtype')
        original_valid = valid.copy()
        if variant == 'rescore':
            require(bool((labels >= -1).all()), 'invalid rescore label sentinel')
            valid = valid & (labels >= 0)
        else:
            require(bool((labels[valid] >= 0).all()), 'valid teacher label is negative')
        require(bool(np.isfinite(conf[valid]).all()) and bool(((conf[valid] >= 0) & (conf[valid] <= 1)).all()),
                'invalid teacher confidence')
        aux = None
        if 'instance_fc' in fields:
            aux = np.asarray(z['instance_fc'])
            require(aux.shape == (n_points,) and np.issubdtype(aux.dtype, np.signedinteger), 'invalid opaque instance_fc')
        embedded_space = scalar(z, 'class_space') if 'class_space' in fields else None
        embedded_names = z['class_names'].tolist() if 'class_names' in fields else None
    return {'label': labels, 'conf': conf, 'valid': valid, 'original_valid': original_valid,
            'aux': aux, 'path': str(path), 'sha256': sha,
            'fields': fields, 'embedded_space': embedded_space, 'embedded_names': embedded_names}


def coord_keys(coords):
    a = np.asarray(coords)
    require(a.ndim == 2 and a.shape[1] == 3 and a.dtype == np.float32, 'coordinates must be float32 Nx3')
    require(bool(np.isfinite(a).all()), 'nonfinite coordinates')
    bits = np.ascontiguousarray(a).copy().view(np.uint32).reshape(-1, 3)
    bits[(bits & np.uint32(0x7fffffff)) == 0] = 0
    dtype = np.dtype([('x', np.uint32), ('y', np.uint32), ('z', np.uint32)])
    return bits.view(dtype).reshape(-1)


def prepare_join(parent, evidence):
    pk = coord_keys(parent)
    require(len(pk) == len(evidence['valid']) and len(pk) > 0, 'parent evidence count mismatch')
    order = np.argsort(pk, kind='stable')
    ordered = pk[order]
    valid = evidence['valid'][order]
    equal = valid[1:] == valid[:-1]
    both_valid = valid[1:] & valid[:-1]
    labels, conf = evidence['label'][order], evidence['conf'][order]
    same = (labels[1:] == labels[:-1]) & (conf[1:] == conf[:-1])
    if evidence['aux'] is not None:
        aux = evidence['aux'][order]
        same &= aux[1:] == aux[:-1]
    equal &= ~both_valid | same
    edges = (ordered[1:] == ordered[:-1]) & ~equal
    prefix = np.empty(len(pk), dtype=np.int64)
    prefix[0] = 0
    np.cumsum(edges, dtype=np.int64, out=prefix[1:])
    return ordered, order, prefix


def query_join(prepared, child):
    ordered, order, prefix = prepared
    ck = coord_keys(child)
    left = np.searchsorted(ordered, ck, side='left')
    right = np.searchsorted(ordered, ck, side='right')
    found = left < right
    status = np.full(len(ck), 2, dtype=np.uint8)
    status[found] = 0
    status[found & ((right - left) > 1)] = 1
    dup = np.flatnonzero(found & ((right - left) > 1))
    if len(dup):
        status[dup[prefix[right[dup] - 1] != prefix[left[dup]]]] = 3
    indices = np.full(len(ck), -1, dtype=np.int64)
    ok = status < 2
    indices[ok] = order[left[ok]]
    return indices, status


def exact_join(parent, child, evidence):
    """Status codes 0/1/2/3: unique/equivalent duplicate/missing/conflict."""
    return query_join(prepare_join(parent, evidence), child)


def validate_space(space, names, contract):
    choices = {'gfs57_interleaved': contract['canonical_names'], 'gfs30_interleaved': contract['canonical_names'],
               'scannetpp_gfs30_basefirst': contract['basefirst_names'], 'gfs30_basefirst': contract['basefirst_names'],
               'basefirst': contract['basefirst_names']}
    require(space in choices and names == choices[space], 'invalid or unverified class space')
    if space.startswith('gfs57'):
        require(len(names) == 57, 'invalid gfs57 size')
    if 'gfs30' in space:
        require(len(names) == 30, 'invalid gfs30 size')
    return name_bijection(names, contract['basefirst_names'])


def verify_source_manifest(path, cache_dir, contract, approved_review_sha=None):
    """Validate the producer manifest and the explicitly reviewed lineage references."""
    path = Path(path)
    manifest_sha = digest(path)
    m = load_json(path)
    require(m.get('schema') == 'pdcat_instance_source_manifest_v1', 'unknown source manifest schema')
    require(Path(m.get('source_cache_dir', '')).resolve() == Path(cache_dir).resolve(), 'source cache binding mismatch')
    require(m.get('official_class_table_sha256') == contract['official_class_table_sha256'], 'class table binding mismatch')
    mapping = validate_space(m.get('class_space'), m.get('class_names'), contract)
    require(digest(m.get('producer_path', '')) == m.get('producer_sha256'), 'producer SHA256 mismatch')
    proof = m.get('support_independence')
    require(isinstance(proof, dict) and proof.get('status') == 'proven' and
            isinstance(proof.get('review'), str) and proof['review'].strip() and
            isinstance(proof.get('lineage'), list) and proof['lineage'], 'support independence is not proven')
    for item in proof['lineage']:
        require(isinstance(item, dict) and digest(item.get('path', '')) == item.get('sha256'),
                'lineage SHA256 mismatch')
    require(isinstance(m.get('files'), dict) and m['files'], 'source manifest lacks per-file hashes')
    require(m.get('source_kind') == 'derived_raw_prediction' and isinstance(m.get('predictions'), dict),
            'source manifest lacks per-scene raw prediction provenance')
    if approved_review_sha:
        require(HEX256.fullmatch(approved_review_sha) and m.get('approved_review_sha256') == approved_review_sha,
                'approved source review SHA256 mismatch')
        review_path = Path(m.get('approved_review_path', ''))
        require(digest(review_path) == approved_review_sha, 'review candidate SHA256 mismatch')
        candidate = load_json(review_path)
        require(candidate.get('producer_sha256') == m.get('producer_sha256') and
                candidate.get('artifact_kind') == 'CPU_reprojection_of_annotation_free_predictions' and
                candidate.get('support_inputs_used') is False and candidate.get('gt_inputs_used') is False,
                'review candidate does not bind the producer')
        require(m.get('complete') is True, 'source reprojection is incomplete')
    else:
        require(manifest_sha in APPROVED_SOURCE_MANIFEST_SHA256, 'source manifest has not passed independent review')
    return m, mapping, manifest_sha


def check_bound_cache(manifest, scene, evidence):
    expected = manifest['files'].get(scene)
    require(isinstance(expected, str) and HEX256.fullmatch(expected) and expected == evidence['sha256'],
            'cache is not content-bound by source manifest')


def project_arrays(evidence, indices, mapping):
    known = indices >= 0
    valid = np.zeros(len(indices), dtype=np.bool_)
    valid[known] = evidence['valid'][indices[known]]
    labels = np.full(len(indices), -1, dtype=np.int16)
    conf = np.zeros(len(indices), dtype=np.float32)
    source_ids = evidence['label'][indices[valid]]
    require(bool(((source_ids >= 0) & (source_ids < len(mapping))).all()), 'teacher ID outside proven class space')
    labels[valid] = mapping[source_ids]
    conf[valid] = evidence['conf'][indices[valid]]
    return labels, conf, valid


def load_budget(registration):
    budget_sha = digest(BUDGET)
    require(budget_sha == BUDGET_SHA_EXPECTED, 'budget adapter SHA256 mismatch')
    budget = load_json(BUDGET)
    require(budget.get('schema') == 'pdcat_budget_adapter_v1' and budget.get('complete') is True, 'incomplete budget')
    require(registration in budget['registrations'], 'unknown registration')
    reg = budget['registrations'][registration]
    path = BUDGET.parent / reg['path']
    require(inside(path.resolve(), BUDGET.parent.resolve()) and digest(path) == reg['sha256'], 'support registry SHA mismatch')
    registry = load_json(path)
    require(all(registry.get(k) == reg[k] for k in ('dataset', 'shot', 'fold', 'support_sha256')),
            'support registry binding mismatch')
    ds = budget['datasets'][reg['dataset']]
    support = []
    for r in registry['records']:
        relative = str(safe_relative(r['relative_path']))
        require(relative in ds['base_labels'] and r['coord_sha256'] == ds['base_labels'][relative]['coord_sha256'],
                'support sample is not bound to budget geometry')
        support.append({'line': r['line'], 'raw_id': r['raw_id'], 'basefirst_id': r['basefirst_id'],
                        'relative_path': relative, 'original_geometry_path': str(Path(ds['original_geometry_root']) / relative),
                        'coord_sha256': r['coord_sha256']})
    return budget, reg, support, budget_sha


def parent_relative(ds, relative):
    parent = 'train/' + ds['base_labels'][relative]['scene']
    require(parent in ds['base_labels'] and ds['base_labels'][parent]['relative_chunk'] is None, 'missing parent geometry')
    return parent


def audit_context(dataset, contract):
    producer = PRODUCERS[dataset]
    result = {'producer_path': str(producer), 'producer_sha256': digest(producer), 'cache_class_space_proven': False,
              'reason': 'historical cache lacks a producer-owned per-file binding manifest',
              'instance_fc_semantics': 'opaque; current producer describes confidence rank but cache binding is unproven'}
    if dataset == 'sc200':
        candidate = literal_assignment(producer, 'GFS57')
        result.update({'producer_class_names': candidate, 'producer_class_names_sha256': names_digest(candidate),
                       'producer_matches_canonical': candidate == contract['canonical_names']})
        p = SOURCES['sc200_bprime'][1] / '_manifest.json'
        m = load_json(p)
        result['bprime_manifest'] = {'path': str(p), 'sha256': digest(p), 'contents': m}
        p = Path(m['region_dir']) / 'manifest.json'
        if p.is_file():
            result['bprime_region_manifest'] = {'path': str(p), 'sha256': digest(p),
                                                'config_file': load_json(p).get('config_file')}
    else:
        p = CACHE / 'scannetpp_full/fc_map_gfs30_v2.json'
        m = load_json(p)
        result['candidate_mapping_asset'] = {'path': str(p), 'sha256': digest(p), 'space': m.get('space'),
                                             'class_names': m.get('gfs30_names'),
                                             'matches_basefirst': m.get('gfs30_names') == contract['basefirst_names'],
                                             'mapped_count': len(m.get('map', {}))}
        p = CACHE / 'scannetpp_full/evidence_full.log'
        result['extraction_log'] = {'path': str(p), 'sha256': digest(p)}
    return result


def compare_sc200(scene, n, raw):
    result = {'support_independence': 'unknown', 'comparisons_do_not_prove_independence': True}
    values = {}
    for name, variant in [('sc200_rescore', 'rescore'), ('sc200_bprime', 'raw')]:
        path = SOURCES[name][1] / (scene + '.npz')
        if not path.is_file():
            result[name] = {'missing': True}
            continue
        other = load_evidence(path, scene, n, variant)
        values[name] = other
        result[name] = {'sha256': other['sha256'], 'fields': other['fields'],
                        'label_diff_vs_raw': int(np.count_nonzero(other['label'] != raw['label'])),
                        'conf_diff_vs_raw': int(np.count_nonzero(other['conf'] != raw['conf'])),
                        'valid_diff_vs_raw': int(np.count_nonzero(other['valid'] != raw['valid']))}
    if len(values) == 2:
        a, b = values['sc200_bprime'], values['sc200_rescore']
        result['bprime_vs_rescore_plain_s150'] = {'label_diff': int(np.count_nonzero(a['label'] != b['label'])),
                                                 'conf_diff': int(np.count_nonzero(a['conf'] != b['conf'])),
                                                 'valid_diff': int(np.count_nonzero(a['valid'] != b['valid']))}
    return result


def output_directory(name):
    require(SAFE_NAME.fullmatch(name) is not None, 'invalid output name')
    OUTPUT_ROOT.mkdir(mode=0o700, exist_ok=True)
    require(not OUTPUT_ROOT.is_symlink() and OUTPUT_ROOT.resolve() == PROJECT.resolve() / 'instance_evidence', 'unsafe output root')
    output = OUTPUT_ROOT / name
    output.mkdir(mode=0o700, exist_ok=False)
    return output


def manifest_base(registration, reg, support, contract, budget_sha):
    return {'schema': 'pdcat_instance_evidence_v1', 'complete': False, 'full_success': False,
            'training_strict_ready': False, 'adapter_sha256': budget_sha, 'instance_evidence_code_sha256': digest(Path(__file__)),
            'dataset': reg['dataset'], 'registration': registration, 'shot': reg['shot'], 'fold': reg['fold'],
            'support_sha256': reg['support_sha256'], 'support_registry_path': reg['path'],
            'support_registry_sha256': reg['sha256'], 'support_registry_rawpaths': support,
            'classes': contract['basefirst_names'], 'class_contract': contract, 'records': {}}


def run_audit(registration, relative, output_name):
    budget, reg, support, budget_sha = load_budget(registration)
    dataset, ds = reg['dataset'], budget['datasets'][reg['dataset']]
    require(relative in ds['base_labels'], 'sample not in budget')
    contract = class_contract(dataset, ds)
    parent = parent_relative(ds, relative)
    parent_coord = read_geometry(ds, parent)
    sample_coord = parent_coord if parent == relative else read_geometry(ds, relative)
    scene = ds['base_labels'][relative]['scene']
    source = 'sc200_raw' if dataset == 'sc200' else 'scpp_raw'
    evidence = load_evidence(SOURCES[source][1] / (scene + '.npz'), scene, len(parent_coord))
    if evidence['embedded_space'] is not None or evidence['embedded_names'] is not None:
        validate_space(evidence['embedded_space'], evidence['embedded_names'], contract)
    if parent == relative:
        indices = np.arange(len(parent_coord), dtype=np.int64)
        status = np.zeros(len(indices), dtype=np.uint8)
    else:
        indices, status = exact_join(parent_coord, sample_coord, evidence)
    output = output_directory(output_name)
    index_sha = save_array(output / 'parent_index.npy', indices)
    status_sha = save_array(output / 'join_status.npy', status)
    unknown = np.ones(len(indices), dtype=np.bool_)
    unknown_sha = save_array(output / 'unknown_mask.npy', unknown)
    audit = {'schema': 'pdcat_instance_evidence_geometry_audit_v1', 'sample': relative, 'parent': parent,
             'parent_coord_sha256': ds['base_labels'][parent]['coord_sha256'],
             'coord_sha256': ds['base_labels'][relative]['coord_sha256'], 'n_points': len(indices),
             'source': source, 'source_path': evidence['path'], 'source_sha256': evidence['sha256'],
             'source_fields': evidence['fields'], 'source_embedded_space': evidence['embedded_space'],
             'source_valid_count': int(evidence['valid'].sum()),
             'join_status_codes': {'unique': 0, 'duplicate_equivalent': 1, 'missing': 2, 'conflict': 3},
             'join_counts': {str(i): int(np.count_nonzero(status == i)) for i in range(4)},
             'parent_index_sha256': index_sha, 'join_status_sha256': status_sha, 'unknown_mask_sha256': unknown_sha,
             'unknown_count': int(unknown.sum()), 'index_semantics': 'lowest parent index is only a representative for equivalent duplicates',
             'provenance': audit_context(dataset, contract)}
    if dataset == 'sc200':
        audit['sc200_comparison'] = compare_sc200(scene, len(parent_coord), evidence)
    audit_sha = save_json(output / 'audit.json', audit)
    manifest = manifest_base(registration, reg, support, contract, budget_sha)
    manifest.update({'status': 'partial_provenance_unknown', 'diagnostic_path': 'audit.json',
                     'diagnostic_sha256': audit_sha, 'source': source,
                     'errors': ['source class space and support independence are not content-bound and verified']})
    save_json(output / 'manifest.json', manifest)
    print(json.dumps({'output': str(output), 'status': manifest['status'], 'join_counts': audit['join_counts'],
                      'unknown_count': audit['unknown_count'], 'complete': False}, sort_keys=True), flush=True)


def abstention_evidence(n):
    require(type(n) is int and n > 0, 'invalid abstention point count')
    return {'label': np.full(n, -1, dtype=np.int32), 'conf': np.zeros(n, dtype=np.float32),
            'valid': np.zeros(n, dtype=np.bool_), 'original_valid': np.zeros(n, dtype=np.bool_),
            'aux': None, 'sha256': None, 'embedded_space': None, 'embedded_names': None}


def resolve_project_evidence(source, scene, n, policy):
    path = SOURCES[source][1] / (scene + '.npz')
    if not path.is_file():
        require(policy == 'explicit_abstention' and source in ('scpp_raw', 'scpp_reprojected') and scene == '280b83fcf3',
                'missing cache: {}'.format(path))
        prediction = CACHE / 'scannetpp_full/dualteacher_train_refined/final_result_hier_agglo' / (scene + '.pth')
        require(not prediction.exists(), 'expected missing prediction is now present')
        return abstention_evidence(n), 'unavailable_original_prediction'
    variant = 'rescore' if source == 'sc200_rescore' else 'raw'
    evidence = load_evidence(path, scene, n, variant)
    if source in ('sc200_raw', 'sc200_reprojected') and scene == 'scene0533_00':
        prediction = Path('/chencen005/users/duqifei/open3dis_exp/train_isb_v1/final_result_hier_agglo') / (scene + '.pth')
        require(not prediction.exists() and not bool(evidence['valid'].any()), '0533 is not the audited all-invalid placeholder')
        return evidence, 'original_all_invalid'
    return evidence, 'derived_raw_prediction'


def write_project_files(path, sidecar, labels, conf, valid, index, status):
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, instance_label=labels, instance_conf=conf, instance_valid=valid)
    with sidecar.open('xb') as stream:
        np.savez_compressed(stream, parent_index=index, join_status=status, unknown_mask=~valid)
    return digest(path), digest(sidecar)


def run_project(registration, source, proof_path, missing_policy, approved_review_sha):
    budget, reg, support, budget_sha = load_budget(registration)
    dataset, ds = reg['dataset'], budget['datasets'][reg['dataset']]
    require(source in SOURCES and SOURCES[source][0] == dataset, 'source does not match dataset')
    require(source != 'sc200_bprime', 'historical Bprime is not proven support-independent')
    contract = class_contract(dataset, ds)
    manifest, mapping, proof_sha = verify_source_manifest(proof_path, SOURCES[source][1], contract, approved_review_sha)
    samples = ds['base_labels']
    for relative, record in samples.items():
        scene = record['scene']
        present = (SOURCES[source][1] / (scene + '.npz')).is_file()
        if not present:
            require(missing_policy == 'explicit_abstention' and source in ('scpp_raw', 'scpp_reprojected') and
                    scene == '280b83fcf3', 'missing cache for {}'.format(relative))
        else:
            require(scene in manifest['files'], 'source manifest lacks scene {}'.format(scene))
    output = output_directory(registration)
    result = manifest_base(registration, reg, support, contract, budget_sha)
    result.update({'source': source, 'source_manifest': str(proof_path), 'source_manifest_sha256': proof_sha,
                   'source_class_space': manifest['class_space'], 'source_class_names': manifest['class_names'],
                   'source_to_basefirst': mapping.tolist(), 'support_independence': manifest['support_independence'],
                   'support_independent': True, 'source_provenance': manifest,
                   'missing_teacher_policy': missing_policy, 'artifact_inventory_complete': False,
                   'prediction_coverage_complete': False, 'unavailable_scenes': [], 'geometry_incomplete_scenes': [],
                   'status': 'partial', 'errors': []})
    geom_unresolved = 0
    unknown_total = 0
    try:
        current_scene, prepared = None, None
        for relative, record in sorted(samples.items(), key=lambda item: (item[1]['scene'], item[0])):
            parent = parent_relative(ds, relative)
            scene = record['scene']
            if scene != current_scene:
                parent_coord = read_geometry(ds, parent)
                evidence, source_status = resolve_project_evidence(source, scene, len(parent_coord), missing_policy)
                if source_status != 'unavailable_original_prediction':
                    check_bound_cache(manifest, scene, evidence)
                if source_status == 'derived_raw_prediction':
                    prediction = manifest['predictions'].get(scene)
                    require(isinstance(prediction, dict) and digest(prediction.get('path', '')) == prediction.get('sha256'),
                            'raw prediction is not content-bound for {}'.format(scene))
                    alignment = manifest.get('geometry_alignment', {}).get(scene)
                    require(isinstance(alignment, dict) and alignment.get('target_coord_sha256') == ds['base_labels'][parent]['coord_sha256'] and
                            alignment.get('target_n_points') == len(parent_coord), 'source geometry binding mismatch')
                    require(digest(alignment.get('source_geometry_resolved_path', '')) == alignment.get('source_geometry_sha256'),
                            'source geometry SHA256 mismatch')
                    for pkey, hkey in (('parent_to_teacher_path', 'parent_to_teacher_sha256'),
                                       ('join_status_path', 'join_status_sha256')):
                        p = SOURCES[source][1] / alignment[pkey]
                        require(inside(p.resolve(), SOURCES[source][1].resolve()) and digest(p) == alignment[hkey],
                                'source geometry map SHA256 mismatch')
                else:
                    alignment = None
                if evidence['embedded_space'] is not None or evidence['embedded_names'] is not None:
                    require(evidence['embedded_space'] == manifest['class_space'] and
                            evidence['embedded_names'] == manifest['class_names'], 'embedded class space mismatch')
                current_scene, prepared = scene, None
            if source_status != 'derived_raw_prediction':
                result['unavailable_scenes'].append(relative)
            elif alignment['unresolved_count']:
                result['geometry_incomplete_scenes'].append(relative)
            if parent == relative:
                index = np.arange(len(parent_coord), dtype=np.int64)
                status = np.zeros(len(index), dtype=np.uint8)
            else:
                child_coord = read_geometry(ds, relative)
                if prepared is None:
                    prepared = prepare_join(parent_coord, evidence)
                index, status = query_join(prepared, child_coord)
            labels, conf, valid = project_arrays(evidence, index, mapping)
            relpath = PurePosixPath('payloads') / (relative + '.npz')
            path = output.joinpath(*relpath.parts)
            sidecar_rel = PurePosixPath('joins') / (relative + '.npz')
            sidecar = output.joinpath(*sidecar_rel.parts)
            payload_sha, sidecar_sha = write_project_files(path, sidecar, labels, conf, valid, index, status)
            unresolved = int(np.count_nonzero(status >= 2))
            geom_unresolved += unresolved
            unknown_total += int((~valid).sum())
            result['records'][relative] = {'path': str(relpath), 'sha256': payload_sha, 'n_points': len(index),
                                           'coord_sha256': record['coord_sha256'], 'valid_count': int(valid.sum()),
                                           'geometry_unresolved_count': unresolved, 'source_sha256': evidence['sha256'],
                                           'source_status': source_status,
                                           'source_geometry_unresolved_count': alignment['unresolved_count'] if alignment else None,
                                           'join_path': str(sidecar_rel), 'join_sha256': sidecar_sha, 'parent': parent}
            print(json.dumps({'event': 'projected', 'registration': registration, 'sample': relative}, sort_keys=True), flush=True)
        result['artifact_inventory_complete'] = len(result['records']) == len(samples)
        result['prediction_coverage_complete'] = not result['unavailable_scenes'] and not result['geometry_incomplete_scenes']
        result['complete'] = result['artifact_inventory_complete']
        result['training_strict_ready'] = result['complete']
        result['full_success'] = (result['training_strict_ready'] and geom_unresolved == 0 and
                                  unknown_total == 0 and result['prediction_coverage_complete'])
        result['status'] = 'complete' if result['complete'] else 'partial'
        result['geometry_unresolved_count'], result['unknown_count'] = geom_unresolved, unknown_total
    except Exception as exc:
        result['errors'].append('{}: {}'.format(type(exc).__name__, exc))
        save_json(output / 'manifest.json', result)
        raise
    save_json(output / 'manifest.json', result)


def wrap_registration(source_registration, registration):
    budget, reg, support, budget_sha = load_budget(registration)
    require(SAFE_NAME.fullmatch(source_registration) and source_registration != registration, 'invalid source registration')
    source_root = OUTPUT_ROOT / source_registration
    source_manifest = source_root / 'manifest.json'
    source_sha = digest(source_manifest)
    source = load_json(source_manifest)
    ds = budget['datasets'][reg['dataset']]
    contract = class_contract(reg['dataset'], ds)
    require(source.get('schema') == 'pdcat_instance_evidence_v1' and source.get('complete') is True and
            source.get('training_strict_ready') is True and source.get('support_independent') is True and
            source.get('dataset') == reg['dataset'] and source.get('adapter_sha256') == budget_sha and
            source.get('classes') == contract['basefirst_names'] and
            set(source.get('records', {})) == set(ds['base_labels']), 'source registration is incomplete or incompatible')
    output = output_directory(registration)
    result = manifest_base(registration, reg, support, contract, budget_sha)
    for key in ('source', 'source_manifest', 'source_manifest_sha256', 'source_class_space', 'source_class_names',
                'source_to_basefirst', 'support_independence', 'support_independent', 'source_provenance',
                'missing_teacher_policy', 'prediction_coverage_complete', 'unavailable_scenes', 'geometry_incomplete_scenes',
                'geometry_unresolved_count', 'unknown_count'):
        result[key] = source[key]
    result.update({'artifact_inventory_complete': False, 'status': 'partial', 'errors': [],
                   'shared_source_registration': source_registration, 'shared_source_manifest_sha256': source_sha})
    try:
        for relative, record in sorted(source['records'].items()):
            expected = ds['base_labels'][relative]
            require(record['n_points'] == expected['n_points'] and record['coord_sha256'] == expected['coord_sha256'],
                    'shared payload geometry differs from budget')
            for path_key, sha_key in (('path', 'sha256'), ('join_path', 'join_sha256')):
                rel = PurePosixPath(record[path_key])
                require(not rel.is_absolute() and all(p not in ('.', '..') for p in rel.parts), 'invalid shared artifact path')
                src = source_root.joinpath(*rel.parts)
                require(inside(src.resolve(), source_root.resolve()) and digest(src) == record[sha_key],
                        'shared artifact digest mismatch')
                dst = output.joinpath(*rel.parts)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(str(src), str(dst))
                require(os.path.samefile(str(src), str(dst)), 'shared artifact hardlink mismatch')
            result['records'][relative] = dict(record)
        result['artifact_inventory_complete'] = len(result['records']) == len(ds['base_labels'])
        result['complete'] = result['artifact_inventory_complete']
        result['training_strict_ready'] = result['complete']
        result['full_success'] = source['full_success'] and result['complete']
        result['status'] = 'complete' if result['complete'] else 'partial'
    except Exception as exc:
        result['errors'].append('{}: {}'.format(type(exc).__name__, exc))
        save_json(output / 'manifest.json', result)
        raise
    save_json(output / 'manifest.json', result)
    print(json.dumps({'event': 'registration_wrapped', 'registration': registration, 'source': source_registration,
                      'complete': result['complete']}, sort_keys=True), flush=True)


def restricted_prediction_load(path):
    import pickle
    import torch

    allowed = {('_codecs', 'encode'), ('collections', 'OrderedDict'), ('numpy', 'dtype'),
               ('numpy', 'ndarray'), ('numpy.core.multiarray', '_reconstruct'),
               ('torch', 'FloatStorage'), ('torch', 'LongStorage'), ('torch._utils', '_rebuild_tensor_v2')}

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError('disallowed prediction global: {}.{}'.format(module, name))
            return super().find_class(module, name)

    class RestrictedPickle:
        __name__ = 'restricted_pickle'
        Unpickler = RestrictedUnpickler

    return torch.load(str(path), map_location='cpu', pickle_module=RestrictedPickle, weights_only=False)


def rle_mask(rle, n):
    require(isinstance(rle, dict) and int(rle.get('length', -1)) == n, 'prediction RLE length mismatch')
    counts = rle.get('counts')
    if isinstance(counts, str):
        counts = counts.split()
    counts = np.asarray(counts, dtype=np.int64)
    require(counts.ndim == 1 and len(counts) % 2 == 0, 'malformed prediction RLE')
    starts, lengths = counts[0::2] - 1, counts[1::2]
    require(bool((starts >= 0).all()) and bool((lengths >= 0).all()) and
            bool((starts <= n).all()) and bool((lengths <= n - starts).all()), 'prediction RLE out of bounds')
    mask = np.zeros(n, dtype=np.bool_)
    for start, length in zip(starts, lengths):
        mask[int(start):int(start + length)] = True
    return mask


def reconstruct_scpp(prediction, class_map, contract, n):
    names = class_map.get('gfs30_names')
    mapping = validate_space(class_map.get('space'), names, contract)
    lookup = class_map.get('map')
    require(isinstance(lookup, dict) and lookup, 'prediction class map is missing')
    require(isinstance(prediction, dict) and set(prediction) == {'ins', 'conf', 'final_class'},
            'unexpected prediction schema')
    masks = prediction['ins']
    conf = prediction['conf'].cpu().float().numpy()
    final_class = prediction['final_class'].cpu().numpy()
    require(isinstance(masks, list) and len(masks) > 0 and conf.shape == final_class.shape == (len(masks),),
            'invalid prediction lengths')
    require(bool(np.isfinite(conf).all()) and bool(((conf >= 0) & (conf <= 1)).all()), 'invalid prediction confidence')
    label = np.full(n, -1, dtype=np.int16)
    score = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=np.bool_)
    opaque_rank = np.full(n, -1, dtype=np.int64)
    for rank, k in enumerate(np.argsort(-conf)):
        entry = lookup.get(str(int(final_class[k])))
        if entry is None:
            continue
        source_id = int(entry['gfs_id'])
        require(0 <= source_id < len(mapping), 'prediction class map ID out of bounds')
        take = rle_mask(masks[k], n) & ~valid
        label[take] = mapping[source_id]
        score[take] = conf[k]
        valid[take] = True
        opaque_rank[take] = rank
    return label, score, valid, opaque_rank


def teacher_geometry_path(dataset, scene):
    require(SAFE_NAME.fullmatch(scene), 'invalid teacher scene name')
    if dataset == 'sc200':
        root = Path('/chencen005/users/duqifei/open3dis_data/Scannet200_3D/original_ply_files')
    else:
        require(dataset == 'scpp', 'invalid teacher geometry dataset')
        root = Path('/chencen005/users/duqifei/open3dis_repo/data/Scannetpp/Scannetpp_3D/train/original_ply_files')
    return root / (scene + '.ply')


def read_teacher_geometry(path):
    """Read only XYZ from binary PLY vertices; reject label-bearing properties."""
    path = Path(path)
    require(path.is_file(), 'missing teacher PLY: {}'.format(path))
    vertex_n, properties, element, binary = None, [], None, False
    allowed = {'x', 'y', 'z', 'red', 'green', 'blue', 'alpha', 'nx', 'ny', 'nz'}
    dtypes = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8',
              'uchar': 'u1', 'uint8': 'u1'}
    with path.open('rb') as stream:
        require(stream.readline().strip() == b'ply', 'not a PLY file')
        for _ in range(200):
            raw = stream.readline()
            require(raw and len(raw) < 1024, 'invalid PLY header')
            line = raw.decode('ascii').strip()
            fields = line.split()
            if fields[:2] == ['format', 'binary_little_endian']:
                binary = True
            elif fields and fields[0] == 'element':
                require(len(fields) == 3 and fields[1] in ('vertex', 'face'), 'unsupported PLY element')
                element = fields[1]
                if element == 'vertex':
                    require(vertex_n is None, 'duplicate PLY vertex element')
                    vertex_n = int(fields[2])
            elif fields and fields[0] == 'property' and element == 'vertex':
                require(len(fields) == 3 and fields[1] in dtypes and fields[2] in allowed,
                        'PLY has unsupported or label-bearing vertex property')
                properties.append((fields[2], dtypes[fields[1]]))
            elif fields and fields[0] == 'property':
                require(element == 'face' and fields == ['property', 'list', 'uchar', 'int', 'vertex_indices'],
                        'PLY has unsupported or label-bearing nonvertex property')
            elif line == 'end_header':
                offset = stream.tell()
                break
        else:
            raise ValueError('PLY header has no end_header')
    names = [name for name, _ in properties]
    require(binary and vertex_n is not None and vertex_n > 0 and len(names) == len(set(names)) and
            all(name in names for name in ('x', 'y', 'z')), 'invalid PLY vertex schema')
    dtype = np.dtype(properties)
    require(path.stat().st_size >= offset + vertex_n * dtype.itemsize, 'truncated PLY vertices')
    vertices = np.memmap(str(path), mode='r', dtype=dtype, offset=offset, shape=(vertex_n,))
    coords = np.empty((vertex_n, 3), dtype=np.float32)
    for i, name in enumerate(('x', 'y', 'z')):
        require(np.issubdtype(vertices[name].dtype, np.floating), 'PLY coordinates must be floating point')
        coords[:, i] = vertices[name]
        require(bool(np.isfinite(coords[:, i]).all()) and bool((coords[:, i].astype(np.float64) == vertices[name]).all()),
                'PLY coordinates cannot be represented exactly as float32')
    return coords


def align_teacher_geometry(source_xyz, target_xyz, evidence):
    indices, status = exact_join(source_xyz, target_xyz, evidence)
    valid = np.zeros(len(indices), dtype=np.bool_)
    matched = indices >= 0
    valid[matched] = evidence['valid'][indices[matched]]
    labels = np.full(len(indices), -1, dtype=np.int16)
    conf = np.zeros(len(indices), dtype=np.float32)
    rank = np.full(len(indices), -1, dtype=np.int64)
    labels[valid] = evidence['label'][indices[valid]]
    conf[valid] = evidence['conf'][indices[valid]]
    if evidence['aux'] is not None:
        rank[valid] = evidence['aux'][indices[valid]]
    return labels, conf, valid, rank, indices, status


def review_candidate(output_name):
    budget_sha = digest(BUDGET)
    require(budget_sha == BUDGET_SHA_EXPECTED, 'budget adapter SHA256 mismatch')
    budget = load_json(BUDGET)
    paths = [Path('/chencen005/users/duqifei/open3dis_repo/tools/generate_3d_inst.py'),
             Path('/chencen005/users/duqifei/open3dis_repo/tools/grounding_2d.py'),
             Path('/chencen005/users/duqifei/open3dis_repo/tools/refine_grounding_feat.py')]
    candidate = {'schema': 'pdcat_instance_source_review_candidate_v1', 'status': 'pending_review',
                 'artifact_kind': 'CPU_reprojection_of_annotation_free_predictions',
                 'support_inputs_used': False, 'gt_inputs_used': False,
                 'statement_scope': 'new CPU reprojection only; not a historical per-PTH attestation',
                 'historical_run_config': None,
                 'limitation': 'historical configuration and run nonce are not cryptographically bound per PTH',
                 'geometry_policy': 'source PLY XYZ to budget XYZ by exact float32 identity; missing/conflicting points unknown',
                 'historical_comparison_policy': 'record differences; frozen current PTH is not claimed to reproduce H',
                 'adapter_sha256': budget_sha, 'producer_path': str(Path(__file__).resolve()),
                 'producer_sha256': digest(Path(__file__)),
                 'historical_scripts': [{'path': str(p), 'sha256': digest(p)} for p in paths], 'datasets': {}}
    for dataset in ('sc200', 'scpp'):
        contract = class_contract(dataset, budget['datasets'][dataset])
        cp = (Path('/chencen005/users/duqifei/open3dis_repo/open3dis/dataset/scannet200.py') if dataset == 'sc200'
              else CACHE / 'scannetpp_full/fc_map_gfs30_v2.json')
        config = Path('/chencen005/users/duqifei/open3dis_repo/configs') / (
            'scannet200_train_v1.yaml' if dataset == 'sc200' else 'scannetpp_train.yaml')
        prediction_dir = (Path('/chencen005/users/duqifei/open3dis_exp/train_isb_v1/final_result_hier_agglo')
                          if dataset == 'sc200' else
                          CACHE / 'scannetpp_full/dualteacher_train_refined/final_result_hier_agglo')
        candidate['datasets'][dataset] = {'classes': contract, 'map_path': str(cp), 'map_sha256': digest(cp),
                                          'extractor_path': str(PRODUCERS[dataset]),
                                          'extractor_sha256': digest(PRODUCERS[dataset]),
                                          'candidate_config_path': str(config), 'candidate_config_sha256': digest(config),
                                          'prediction_dir': str(prediction_dir)}
    output = output_directory(output_name)
    path = output / 'source_review_candidate.json'
    sha = save_json(path, candidate)
    print(json.dumps({'candidate_path': str(path), 'sha256': sha, 'status': 'pending_review'}, sort_keys=True), flush=True)


def build_source(dataset, review_path, review_sha):
    require(isinstance(review_sha, str) and HEX256.fullmatch(review_sha) and digest(review_path) == review_sha,
            'approved review candidate SHA256 mismatch')
    candidate = load_json(review_path)
    require(candidate.get('schema') == 'pdcat_instance_source_review_candidate_v1' and
            candidate.get('producer_sha256') == digest(Path(__file__)) and
            candidate.get('support_inputs_used') is False and candidate.get('gt_inputs_used') is False,
            'review candidate does not bind this CPU producer')
    for ref in candidate['historical_scripts']:
        require(digest(ref['path']) == ref['sha256'], 'reviewed historical source changed')
    reviewed = candidate['datasets'][dataset]
    require(digest(reviewed['map_path']) == reviewed['map_sha256'] and
            digest(reviewed['candidate_config_path']) == reviewed['candidate_config_sha256'] and
            digest(reviewed['extractor_path']) == reviewed['extractor_sha256'], 'reviewed source inputs changed')
    budget_sha = digest(BUDGET)
    require(budget_sha == BUDGET_SHA_EXPECTED, 'budget adapter SHA256 mismatch')
    budget = load_json(BUDGET)
    require(budget.get('complete') is True and dataset in ('sc200', 'scpp'), 'invalid dataset or budget')
    ds = budget['datasets'][dataset]
    contract = class_contract(dataset, ds)
    source = dataset + '_reprojected'
    output = output_directory(SOURCES[source][1].name)
    producer_sha = digest(Path(__file__))
    prediction_dir = (Path('/chencen005/users/duqifei/open3dis_exp/train_isb_v1/final_result_hier_agglo')
                      if dataset == 'sc200' else
                      CACHE / 'scannetpp_full/dualteacher_train_refined/final_result_hier_agglo')
    old_dir = SOURCES[dataset + '_raw'][1]
    if dataset == 'sc200':
        class_path = Path('/chencen005/users/duqifei/open3dis_repo/open3dis/dataset/scannet200.py')
        detector_names = literal_assignment(class_path, 'INSTANCE_CAT_SCANNET_200')
        lookup = {n: i for i, n in enumerate(contract['basefirst_names'])}
        class_map = {'space': 'basefirst', 'gfs30_names': contract['basefirst_names'],
                     'map': {str(i): {'gfs_id': lookup[name]} for i, name in enumerate(detector_names) if name in lookup}}
    else:
        class_path = CACHE / 'scannetpp_full/fc_map_gfs30_v2.json'
        class_map = load_json(class_path)
    require(class_map['gfs30_names'] == contract['basefirst_names'], 'prediction class names differ from budget')
    producer_files = [PRODUCERS[dataset],
                      Path('/chencen005/users/duqifei/open3dis_repo/tools/generate_3d_inst.py'),
                      Path('/chencen005/users/duqifei/open3dis_repo/tools/grounding_2d.py'),
                      Path('/chencen005/users/duqifei/open3dis_repo/tools/refine_grounding_feat.py')]
    config = Path('/chencen005/users/duqifei/open3dis_repo/configs') / (
        'scannet200_train_v1.yaml' if dataset == 'sc200' else 'scannetpp_train.yaml')
    refs = [{'path': str(p), 'sha256': digest(p)} for p in producer_files + [class_path, config]]
    provenance = {'artifact_kind': 'CPU_reprojection_of_annotation_free_predictions',
                  'support_inputs_used': False, 'gt_inputs_used': False,
                  'scope': 'this CPU reprojection; audited historical Open3DIS producer and candidate configuration',
                  'producer_source_hashes': refs[:-2], 'map_hash': refs[-2], 'candidate_config_hash': refs[-1],
                  'historical_run_config': None,
                  'limitation': 'historical per-prediction configuration and run nonce are not cryptographically bound',
                  'geometry_policy': 'exact float32 source PLY XYZ to budget XYZ; missing or conflicting evidence unknown',
                  'historical_comparison_policy': 'record differences from historical NPZ; no reproduction claim',
                  'audit': 'current extraction reads only final prediction, fixed class names/map and budget geometry; '
                           'audited historical Open3DIS scripts have no registration/support input; '
                           'candidate configuration disables ground-truth evaluation'}
    result = {'schema': 'pdcat_instance_source_manifest_v1', 'complete': False, 'dataset': dataset,
              'source_cache_dir': str(output), 'source_kind': 'derived_raw_prediction', 'class_space': 'basefirst',
              'class_names': contract['basefirst_names'], 'official_class_table_sha256': contract['official_class_table_sha256'],
              'producer_path': str(Path(__file__).resolve()), 'producer_sha256': producer_sha,
              'adapter_sha256': budget_sha, 'source_provenance': provenance,
              'approved_review_path': str(Path(review_path).resolve()), 'approved_review_sha256': review_sha,
              'support_independence': {'status': 'proven', 'review': provenance['audit'], 'lineage': refs},
              'files': {}, 'predictions': {}, 'original_cache_sha256': {}, 'source_status': {},
              'geometry_alignment': {}, 'historical_differences': {},
              'unavailable_parent_scenes': [], 'errors': []}
    parents = sorted((r, v) for r, v in ds['base_labels'].items() if v['relative_chunk'] is None)
    try:
        for relative, record in parents:
            scene = record['scene']
            target_coords = read_geometry(ds, relative)
            n = len(target_coords)
            pred_path = prediction_dir / (scene + '.pth')
            old_path = old_dir / (scene + '.npz')
            if not pred_path.is_file():
                if dataset == 'scpp' and scene == '280b83fcf3':
                    require(not old_path.exists(), 'missing prediction unexpectedly has a teacher cache')
                    result['unavailable_parent_scenes'].append(scene)
                    result['source_status'][scene] = 'unavailable_original_prediction'
                    print(json.dumps({'event': 'abstain', 'dataset': dataset, 'scene': scene}), flush=True)
                    continue
                require(dataset == 'sc200' and scene == 'scene0533_00', 'unexpected missing raw prediction: ' + scene)
                old = load_evidence(old_path, scene, n)
                require(not bool(old['valid'].any()), 'original placeholder unexpectedly contains valid predictions')
                labels = np.full(n, -1, dtype=np.int16)
                conf, valid, rank = np.zeros(n, np.float32), np.zeros(n, np.bool_), np.full(n, -1, np.int64)
                result['source_status'][scene] = 'original_all_invalid'
                result['unavailable_parent_scenes'].append(scene)
                result['geometry_alignment'][scene] = {'status': 'no_original_prediction',
                                                        'target_coord_sha256': record['coord_sha256']}
            else:
                prediction_sha = digest(pred_path)
                prediction = restricted_prediction_load(pred_path)
                ply_path = teacher_geometry_path(dataset, scene)
                ply_real = ply_path.resolve(strict=True)
                ply_before = ply_real.stat()
                source_coords = read_teacher_geometry(ply_path)
                ply_sha = digest(ply_real)
                ply_after = ply_real.stat()
                require((ply_before.st_dev, ply_before.st_ino, ply_before.st_size, ply_before.st_mtime_ns) ==
                        (ply_after.st_dev, ply_after.st_ino, ply_after.st_size, ply_after.st_mtime_ns),
                        'teacher geometry changed during reading')
                source_n = len(source_coords)
                require(isinstance(prediction.get('ins'), list) and prediction['ins'] and
                        all(isinstance(x, dict) and int(x.get('length', -1)) == source_n for x in prediction['ins']),
                        'teacher prediction RLE and source PLY point counts differ')
                src_labels, src_conf, src_valid, src_rank = reconstruct_scpp(prediction, class_map, contract, source_n)
                require(digest(pred_path) == prediction_sha, 'prediction changed during CPU reprojection')
                result['predictions'][scene] = {'path': str(pred_path), 'sha256': prediction_sha}
                old = load_evidence(old_path, scene, source_n)
                old_labels = np.full(source_n, -1, dtype=np.int16)
                if dataset == 'sc200':
                    m = np.asarray(contract['canonical_to_basefirst'], dtype=np.int16)
                    require(bool(((old['label'][old['valid']] >= 0) & (old['label'][old['valid']] < len(m))).all()),
                            'historical label outside canonical space')
                    old_labels[old['valid']] = m[old['label'][old['valid']]]
                else:
                    old_labels[old['valid']] = old['label'][old['valid']]
                result['historical_differences'][scene] = {
                    'label': int(np.count_nonzero(src_labels != old_labels)),
                    'confidence': int(np.count_nonzero(src_conf != old['conf'])),
                    'valid': int(np.count_nonzero(src_valid != old['valid'])),
                    'opaque_rank': int(np.count_nonzero(src_rank != old['aux'])),
                    'max_abs_confidence': float(np.max(np.abs(src_conf - old['conf']))),
                    'historical_class_space_basis': 'current extractor declaration; historical cache has no embedded space',
                    'historical_prediction_reproduction_claimed': False}
                source_evidence = {'label': src_labels, 'conf': src_conf, 'valid': src_valid, 'aux': src_rank}
                labels, conf, valid, rank, indices, join_status = align_teacher_geometry(source_coords, target_coords, source_evidence)
                maps = output / 'geometry'
                maps.mkdir(exist_ok=True)
                index_path = maps / (scene + '_parent_to_teacher.npy')
                status_path = maps / (scene + '_status.npy')
                index_sha = save_array(index_path, indices)
                status_sha = save_array(status_path, join_status)
                counts = {str(i): int(np.count_nonzero(join_status == i)) for i in range(4)}
                result['geometry_alignment'][scene] = {
                    'source_geometry_path': str(ply_path), 'source_geometry_resolved_path': str(ply_real),
                    'source_geometry_sha256': ply_sha, 'source_n_points': source_n,
                    'target_coord_sha256': record['coord_sha256'], 'target_n_points': n,
                    'parent_to_teacher_path': str(index_path.relative_to(output)), 'parent_to_teacher_sha256': index_sha,
                    'join_status_path': str(status_path.relative_to(output)), 'join_status_sha256': status_sha,
                    'join_counts': counts, 'unresolved_count': counts['2'] + counts['3'],
                    'source_valid_count': int(src_valid.sum()), 'target_valid_count': int(valid.sum())}
                result['source_status'][scene] = 'derived_raw_prediction'
            result['original_cache_sha256'][scene] = old['sha256']
            path = output / (scene + '.npz')
            with path.open('xb') as stream:
                np.savez_compressed(stream, scene_id=np.array(scene), n_vertices=np.array(n, dtype=np.int64),
                                    top1=labels.astype(np.int32), conf=conf, valid=valid, instance_fc=rank,
                                    class_space=np.array('basefirst'), class_names=np.array(contract['basefirst_names']))
            result['files'][scene] = digest(path)
            print(json.dumps({'event': 'source_reprojected', 'dataset': dataset, 'scene': scene,
                              'valid_count': int(valid.sum())}, sort_keys=True), flush=True)
        require(digest(Path(__file__)) == producer_sha, 'producer changed during CPU reprojection')
        result['complete'] = True
    except Exception as exc:
        result['errors'].append('{}: {}'.format(type(exc).__name__, exc))
        save_json(output / 'manifest.json', result)
        raise
    save_json(output / 'manifest.json', result)
    print(json.dumps({'event': 'source_complete', 'dataset': dataset, 'output': str(output),
                      'unavailable': result['unavailable_parent_scenes']}), flush=True)


def run_reconstruct_scpp(registration, scene, output_name):
    budget, reg, support, budget_sha = load_budget(registration)
    require(reg['dataset'] == 'scpp' and SAFE_NAME.fullmatch(scene), 'invalid ScanNet++ registration or scene')
    ds = budget['datasets']['scpp']
    relative = 'train/' + scene
    require(relative in ds['base_labels'], 'parent scene absent from budget')
    geom = read_geometry(ds, relative)
    contract = class_contract('scpp', ds)
    prediction_path = CACHE / 'scannetpp_full/dualteacher_train_refined/final_result_hier_agglo' / (scene + '.pth')
    prediction_sha = digest(prediction_path)
    map_path = CACHE / 'scannetpp_full/fc_map_gfs30_v2.json'
    map_sha = digest(map_path)
    class_map = load_json(map_path)
    labels, conf, valid, rank = reconstruct_scpp(restricted_prediction_load(prediction_path), class_map, contract, len(geom))
    old_path = SOURCES['scpp_raw'][1] / (scene + '.npz')
    comparison = None
    if old_path.is_file():
        old = load_evidence(old_path, scene, len(geom))
        comparison = {'path': str(old_path), 'sha256': old['sha256'],
                      'label_diff': int(np.count_nonzero(labels != old['label'])),
                      'confidence_diff': int(np.count_nonzero(conf != old['conf'])),
                      'valid_diff': int(np.count_nonzero(valid != old['valid'])),
                      'opaque_instance_fc_diff': int(np.count_nonzero(rank != old['aux'])) if old['aux'] is not None else None}
    output = output_directory(output_name)
    path = output / 'candidate_reconstruction.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, instance_label=labels, instance_conf=conf, instance_valid=valid)
    info = {'schema': 'pdcat_instance_reconstruction_audit_v1', 'scene': scene, 'sample': relative,
            'n_points': len(geom), 'valid_count': int(valid.sum()), 'prediction_path': str(prediction_path),
            'prediction_sha256': prediction_sha, 'class_map_path': str(map_path), 'class_map_sha256': map_sha,
            'source_class_space': class_map['space'], 'source_class_names': class_map['gfs30_names'],
            'source_to_basefirst': name_bijection(class_map['gfs30_names'], contract['basefirst_names']).tolist(),
            'source_to_basefirst_names_sha256': names_digest(class_map['gfs30_names']),
            'producer_path': str(PRODUCERS['scpp']), 'producer_sha256': digest(PRODUCERS['scpp']),
            'reconstruction_code_sha256': digest(Path(__file__)), 'candidate_sha256': digest(path),
            'comparison': comparison, 'support_independence': 'unknown',
            'note': 'diagnostic only; prediction cache lineage has not been independently audited'}
    audit_sha = save_json(output / 'reconstruction.json', info)
    result = manifest_base(registration, reg, support, contract, budget_sha)
    result.update({'status': 'partial_detector_lineage_unknown', 'diagnostic_path': 'reconstruction.json',
                   'diagnostic_sha256': audit_sha, 'errors': ['prediction support independence is not established']})
    save_json(output / 'manifest.json', result)
    print(json.dumps({'output': str(output), 'valid_count': int(valid.sum()), 'comparison': comparison,
                      'complete': False}, sort_keys=True), flush=True)


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CUDA_VISIBLE_DEVICES must be explicitly empty')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('--registration', required=True)
    audit.add_argument('--sample', required=True)
    audit.add_argument('--output-name', required=True)
    project = sub.add_parser('project')
    project.add_argument('--registration', required=True)
    project.add_argument('--source', choices=sorted(SOURCES), required=True)
    project.add_argument('--source-manifest', required=True)
    project.add_argument('--approved-review-sha256', required=True)
    project.add_argument('--missing-teacher-policy', choices=['explicit_abstention'], default='explicit_abstention')
    reconstruct = sub.add_parser('reconstruct-scpp-sample')
    reconstruct.add_argument('--registration', required=True)
    reconstruct.add_argument('--scene', required=True)
    reconstruct.add_argument('--output-name', required=True)
    review = sub.add_parser('review-candidate')
    review.add_argument('--output-name', required=True)
    build = sub.add_parser('build-source')
    build.add_argument('--dataset', choices=['sc200', 'scpp'], required=True)
    build.add_argument('--approved-review', required=True)
    build.add_argument('--approved-review-sha256', required=True)
    wrap = sub.add_parser('wrap-registration')
    wrap.add_argument('--source-registration', required=True)
    wrap.add_argument('--registration', required=True)
    args = parser.parse_args()
    if args.command == 'audit':
        run_audit(args.registration, args.sample, args.output_name)
    elif args.command == 'project':
        run_project(args.registration, args.source, args.source_manifest, args.missing_teacher_policy,
                    args.approved_review_sha256)
    elif args.command == 'reconstruct-scpp-sample':
        run_reconstruct_scpp(args.registration, args.scene, args.output_name)
    elif args.command == 'review-candidate':
        review_candidate(args.output_name)
    elif args.command == 'build-source':
        build_source(args.dataset, args.approved_review, args.approved_review_sha256)
    else:
        wrap_registration(args.source_registration, args.registration)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('ERROR: {}'.format(exc), file=sys.stderr)
        sys.exit(1)
