"""Read-only PDCAT training-asset audit; never execute configs or load checkpoints."""

import ast
import collections
import datetime
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np


USER = Path('/chencen005/users/duqifei')
REPO = Path('/duqifei/duqifei/fewshot/HOP3D')
HOME_REPO = USER / 'from_home/fewshot/HOP3D'
LEDGER = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/plans_v1/source_ledger.json'
PUBLIC = Path('/chencen005/server_management/datasets/public')
OUT = USER / 'pdcat_ext_train_v1/p0'
BANK_SCHEMAS = {'dualteach_f2_anchor_target_v1', 'dualteach_f2_anchor_target_v1_v2c'}
CAL_SCHEMA = 'dualteach_registration_crossfit_calibration_v1'
REGION_SCHEMA = 'dualteach_regionplc_train_keyed_v1'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_info(path, hash_file=True):
    path = Path(path)
    result = {'path': str(path), 'exists': path.is_file()}
    if result['exists']:
        result['bytes'] = path.stat().st_size
        if hash_file:
            result['sha256'] = sha(path.read_bytes())
    return result


def read_json(path):
    info = file_info(path)
    if not info['exists']:
        return info, None
    try:
        obj = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(obj, dict):
            raise ValueError('top-level JSON is not an object')
        info['status'] = 'read'
        info['keys'] = sorted(obj)
        info['schema'] = obj.get('schema')
        return info, obj
    except (ValueError, OSError) as exc:
        info.update(status='unknown', error=str(exc))
        return info, None


def resolve_repo_path(text):
    p = Path(text)
    if p.is_absolute():
        candidates = [p]
        try:
            candidates.append(HOME_REPO / p.relative_to(REPO))
        except ValueError:
            pass
    else:
        candidates = [REPO / p, HOME_REPO / p]
    return list(dict.fromkeys(candidates))


def simple_value(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id)
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None


def parse_config(path, regis):
    path = Path(path)
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(path))
    names = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = simple_value(node.value, names)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = value
    shots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == 'regis' + str(regis):
            if isinstance(node.value, ast.Call):
                for field in node.value.keywords:
                    if field.arg == 'k_shot':
                        shots.append({'line': field.value.lineno,
                                      'expression': ast.get_source_segment(source, field.value),
                                      'value': simple_value(field.value, names)})
    return {'backbone_weight': names.get('backbone_weight'),
            'vlm_3d_weight': names.get('vlm_3d_weight'),
            'data_root': names.get('data_root'),
            'global_k_shot': names.get('k_shot'), 'regis_k_shot': shots,
            'base_inheritance': names.get('_base_')}


def phase1_source(path):
    model_dir = Path(path).parent
    run_dir = model_dir.parent
    return {'run_directory': str(run_dir), 'run_directory_exists': run_dir.is_dir(),
            'realpath': os.path.realpath(str(run_dir)),
            'run_config': file_info(run_dir / 'config.py'),
            'train_log_exists': (run_dir / 'train.log').is_file(),
            'model_directory': str(model_dir), 'model_directory_exists': model_dir.is_dir(),
            'model_directory_is_symlink': model_dir.is_symlink(),
            'model_directory_link_target': os.readlink(str(model_dir)) if model_dir.is_symlink() else None,
            'model_directory_realpath': os.path.realpath(str(model_dir)),
            'provenance_note': 'directory and config are observed; checkpoint generation is not independently proven'}


def configs(row):
    snapshot = file_info(row['config_path'])
    original = file_info(row['original_config_path'])
    expected = row.get('config_sha256')
    for item in (snapshot, original):
        item['matches_ledger_sha256'] = (item.get('sha256') == expected) if item['exists'] and expected else None
    eq = None
    if snapshot['exists'] and original['exists']:
        eq = (snapshot['bytes'] == original['bytes'] and snapshot['sha256'] == original['sha256'])
    out = {'ledger_sha256': expected, 'snapshot': snapshot, 'original': original,
           'original_vs_snapshot_bytes_and_sha_equal': eq,
           'historical_bytes_recorded_in_ledger': row.get('config_bytes')}
    if snapshot['exists']:
        try:
            cfg = parse_config(snapshot['path'], row['regis'])
            out['ast'] = cfg
            literal = cfg['backbone_weight']
            if isinstance(literal, str) and literal:
                paths = resolve_repo_path(literal)
                out['phase1'] = {'config_literal': literal,
                                 'candidates': [file_info(p, False) for p in paths],
                                 'source_directories': [phase1_source(p) for p in paths],
                                 'tensors_loaded': False, 'sha256': 'not_computed'}
            else:
                out['phase1'] = {'status': 'unknown', 'reason': 'backbone_weight is not a literal string'}
            vlm = cfg['vlm_3d_weight']
            if isinstance(vlm, str) and vlm:
                out['vlm_3d'] = {'config_literal': vlm,
                                 'candidates': [file_info(p, False) for p in resolve_repo_path(vlm)],
                                 'tensors_loaded': False, 'sha256': 'not_computed'}
            else:
                out['vlm_3d'] = {'status': 'unknown_nonliteral'}
        except (SyntaxError, OSError, UnicodeError) as exc:
            out['ast'] = {'status': 'unknown', 'error': str(exc)}
            out['phase1'] = {'status': 'unknown'}
    else:
        out['phase1'] = {'status': 'missing_config'}
    ck = file_info(row['checkpoint_path'], False)
    ck.update(ledger_bytes=row.get('checkpoint_bytes'), ledger_sha256=row.get('checkpoint_sha256'),
              matches_ledger_bytes=(ck.get('bytes') == row.get('checkpoint_bytes')) if ck['exists'] else None,
              sha256_status='not_computed_large_checkpoint', tensors_loaded=False)
    out['historical_phase2_checkpoint'] = ck
    return out


def support(row):
    root = PUBLIC / ('ScanNet200' if row['dataset'] == 'sc200' else 'ScanNetpp')
    path = root / Path(row['support_path']).name
    info = file_info(path)
    info.update(original_path=row['support_path'], ledger_sha256=row.get('support_sha256'),
                matches_ledger_sha256=(info.get('sha256') == row.get('support_sha256')) if info['exists'] else None)
    if not info['exists']:
        info['status'] = 'missing'
        return info
    counts = collections.Counter()
    pairs = []
    malformed = []
    for num, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].startswith(('train/', 'train_grid1mm_chunk6x6_stride3x3/')) or '..' in Path(parts[1]).parts:
            malformed.append(num)
            continue
        counts[parts[0]] += 1
        pairs.append((parts[0], parts[1]))
    expected_classes = 45 if row['dataset'] == 'sc200' else 18
    info.update(status='parsed' if not malformed else 'unsupported_lines', malformed_lines=malformed,
                registrations=len(pairs), unique_class_scene_pairs=len(set(pairs)),
                unique_sample_paths=len({s for _, s in pairs}), class_count=len(counts),
                per_class_shots=dict(sorted(counts.items(), key=lambda x: int(x[0]))),
                expected_classes=expected_classes, expected_shot=row['shot'],
                expected_registration_count=expected_classes * row['shot'],
                count_and_shots_match=(not malformed and len(pairs) == expected_classes * row['shot']
                                       and len(set(pairs)) == len(pairs) and len(counts) == expected_classes
                                       and all(v == row['shot'] for v in counts.values())))
    return info


def bank_sample(path, scene_record):
    result = {'path': str(path), 'array_headers': {}, 'content_read': ['anchor only']}
    with zipfile.ZipFile(path) as archive:
        for item in archive.namelist():
            if not item.endswith('.npy'):
                result.setdefault('unsupported_members', []).append(item)
                continue
            with archive.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
                result['array_headers'][item[:-4]] = {'shape': list(shape), 'dtype': str(dtype), 'fortran_order': fortran}
    if 'anchor' not in result['array_headers']:
        result['anchor_status'] = 'missing'
        return result
    with np.load(path, allow_pickle=False) as data:
        arr = data['anchor']
        if arr.dtype.kind not in 'iu' or arr.ndim != 1:
            result['anchor_status'] = 'unsupported_shape_or_dtype'
            return result
        values, counts = np.unique(arr, return_counts=True)
        result['anchor_counts_by_basefirst_id'] = {str(int(k)): int(v) for k, v in zip(values, counts) if k >= 0}
        result['unanchored_count'] = int(counts[values == -1].sum())
        result['other_negative_count'] = int(counts[values < -1].sum())
        candidate = sha(arr.tobytes())
    expected = scene_record.get('anchor_sha256') if scene_record else None
    result['anchor_raw_bytes_sha256_candidate'] = candidate
    result['manifest_anchor_sha256'] = expected
    result['manifest_hash_match'] = candidate == expected if expected else None
    result['hash_semantics'] = ('raw anchor.tobytes per known original builder; for repackaged variants a mismatch is unknown, not proof of corruption')
    result['anchor_status'] = 'inspected'
    return result


def region_teacher(row):
    if row['dataset'] == 'sc200':
        rel = 'regionplc_train_evidence/v1'
    else:
        rel = 'regionplc_train_evidence_pp/' + ('v1' if row['shot'] == 1 else 'v5_k5')
    directory = USER / rel / ('regis' + str(row['regis']))
    info, manifest = read_json(directory / 'manifest.json')
    out = {'directory': str(directory), 'manifest': info,
           'prototype_budget_status': 'unknown', 'bank_link_status': 'unknown'}
    if manifest is None:
        return out
    out['schema_status'] = 'recognized' if manifest.get('schema') == REGION_SCHEMA else 'unknown'
    out['manifest_regis'] = manifest.get('regis')
    out['manifest_regis_matches'] = manifest.get('regis') == 'regis' + str(row['regis'])
    out['manifest_out_dir'] = manifest.get('out_dir')
    scenes = manifest.get('scenes')
    if isinstance(scenes, list):
        out['manifest_scene_entries'] = len(scenes)
        out['manifest_scene_status_counts'] = dict(collections.Counter(
            x.get('status', 'unknown') if isinstance(x, dict) else 'unsupported' for x in scenes))
    else:
        out['manifest_scene_status_counts'] = 'unknown'
    if directory.is_dir():
        files = {p.stem for p in directory.iterdir() if p.is_file() and p.suffix == '.npz'}
        out['directory_npz_count'] = len(files)
        if isinstance(scenes, list):
            ok = {x['scene'] for x in scenes if isinstance(x, dict)
                  and x.get('status') == 'ok' and isinstance(x.get('scene'), str)}
            named = {x['scene'] for x in scenes if isinstance(x, dict)
                     and isinstance(x.get('scene'), str)}
            out['manifest_ok_npz_missing'] = sorted(ok - files)
            out['npz_not_named_in_manifest_count'] = len(files - named)
            out['coverage_note'] = 'manifest may cover only one shard or historical run'
    rel_config = manifest.get('config_file')
    out['manifest_config_file'] = rel_config
    if not isinstance(rel_config, str) or not rel_config:
        return out
    paths = resolve_repo_path(rel_config)
    out['config_candidates'] = [file_info(p) for p in paths]
    selected = next((p for p in paths if p.is_file()), None)
    if selected is None:
        out['prototype_budget_status'] = 'unknown_config_missing'
        return out
    try:
        cfg = parse_config(selected, row['regis'])
    except (SyntaxError, OSError, UnicodeError) as exc:
        out['config_error'] = str(exc)
        return out
    out['config_ast'] = cfg
    shots = cfg['regis_k_shot']
    if len(shots) != 1 or not isinstance(shots[0]['value'], int):
        out['prototype_budget_status'] = 'unknown_regis_k_shot_not_statically_resolved'
    elif shots[0]['value'] != row['shot']:
        out['prototype_budget_status'] = 'cross_budget_config'
    else:
        out['prototype_budget_status'] = 'same_budget_config_generation_version_unverified'
    out['config_immutability'] = 'unknown_manifest_does_not_record_config_sha256'
    out['prototype_source'] = ('known dump script builds cfg.data[regis] and calls extract_3d_vlm_proto; '
                               'the manifest does not cryptographically bind the generation-time config')
    return out


def evidence(directory):
    path = Path(directory)
    out = {'directory': str(path), 'exists': path.is_dir(), 'manifest_status': 'unknown'}
    if not path.is_dir():
        return out
    manifests = [path / '_manifest.json', path / 'manifest.json']
    existing = [p for p in manifests if p.is_file()]
    if not existing:
        out['manifest_status'] = 'missing_or_external_unknown'
        return out
    info, m = read_json(existing[0])
    out['manifest'] = info
    if m is not None:
        out['manifest_status'] = 'read_schema_unrecognized'
        if m.get('schema') == 'dualteach_bprime_point_evidence_v1':
            out['manifest_status'] = 'recognized'
        for key in ('region_dir', 'rescore_dir', 'source_ev_b', 'class_space', 'n_scenes', 'class_space_table_sha256'):
            if key in m:
                out[key] = m[key]
    return out


def bank_and_calibration(row):
    directory = Path(row['anchor_path'])
    manifest_path = directory / 'manifest.json' if row['dataset'] == 'sc200' else directory.parent / ('manifest_' + directory.name + '.json')
    info, manifest = read_json(manifest_path)
    bank = {'directory': str(directory), 'directory_exists': directory.is_dir(), 'manifest': info,
            'schema_status': 'unknown', 'integrity_scope': 'manifest bytes, inventory names and one sample only'}
    calibration = {'status': 'unknown', 'strict_budget_status': 'not_strict_historical_calibration_workflow',
                   'strict_budget_reason': ('Known calibration scripts read full support-scene GT, not only the registered class mask; '
                                            'exact producer version is not cryptographically established.')}
    open3dis = {'status': 'unknown_no_provenance'}
    if manifest is None:
        return bank, calibration, open3dis
    bank['schema_status'] = 'recognized' if manifest.get('schema') in BANK_SCHEMAS else 'unknown'
    for key in ('target_mode', 'split', 'label_provenance', 'n_scenes', 'anchor_points', 'total_points',
                'anchor_coverage', 'class_space', 'parameters', 'parent_manifest', 'conf_source', 'package_granularity'):
        if key in manifest:
            bank[key] = manifest[key]
    scenes = manifest.get('scenes')
    scene_rows = [s for s in scenes if isinstance(s, dict) and isinstance(s.get('scene'), str)] if isinstance(scenes, list) else []
    scene_map = {s['scene']: s for s in scene_rows}
    bank['manifest_scene_rows'] = len(scene_rows)
    bank['manifest_unique_scene_names'] = len(scene_map)
    bank['scene_set_sha256_recorded'] = manifest.get('scene_set_sha256')
    if scene_rows:
        digest = sha('\n'.join(sorted(scene_map)).encode('utf-8'))
        bank['scene_set_sha256_candidate'] = digest
        bank['scene_set_candidate_matches'] = digest == manifest.get('scene_set_sha256') if manifest.get('scene_set_sha256') else None
        bank['scene_set_semantics'] = 'sorted scene names joined by newline per known original builder; repackaged versions unverified'
    if directory.is_dir():
        names = sorted(p.name for p in directory.iterdir() if p.is_file() and p.suffix == '.npz')
        bank['npz_count'] = len(names)
        expected = {x + '.npz' for x in scene_map}
        bank['missing_manifest_named_npz_count'] = len(expected - set(names)) if scene_rows else None
        bank['extra_npz_count'] = len(set(names) - expected) if scene_rows else None
        if names:
            sample = directory / names[0]
            try:
                bank['sample'] = bank_sample(sample, scene_map.get(sample.stem))
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                bank['sample'] = {'path': str(sample), 'status': 'unknown', 'error': str(exc)}
        else:
            bank['sample'] = {'status': 'missing'}
    cp = manifest.get('calibration_json')
    if not isinstance(cp, str) or not cp:
        return bank, calibration, open3dis
    ci, cm = read_json(cp)
    calibration['file'] = ci
    calibration['manifest_sha256'] = manifest.get('calibration_sha256')
    calibration['matches_manifest_sha256'] = (ci.get('sha256') == manifest.get('calibration_sha256')
                                              if ci.get('sha256') and manifest.get('calibration_sha256') else None)
    if cm is None:
        calibration['status'] = 'missing_or_unreadable'
        return bank, calibration, open3dis
    calibration['status'] = 'recognized' if cm.get('schema') == CAL_SCHEMA else 'unknown_schema'
    calibration['class_space'] = cm.get('class_space')
    calibration['schema_note'] = cm.get('schema_note')
    calibration['provenance'] = cm.get('provenance')
    provenance = cm.get('provenance') if isinstance(cm.get('provenance'), dict) else {}
    support_file = provenance.get('support_file')
    calibration['support_basename_matches'] = (Path(support_file).name == Path(row['support_path']).name
                                                if isinstance(support_file, str) else None)
    if calibration['support_basename_matches'] is True and Path(support_file).suffix == '.txt':
        calibration['provenance_support_file'] = file_info(support_file)
        support_info = calibration['provenance_support_file']
        calibration['provenance_support_sha_matches_ledger'] = (
            support_info.get('sha256') == row.get('support_sha256') if support_info['exists'] else None)
    if row['dataset'] == 'scpp':
        expected = USER / 'open3dis_cache/scannetpp_full/calib_pp_v2' / (directory.name + '.json')
        calibration['expected_external_path'] = str(expected)
        calibration['expected_external_path_matches'] = Path(cp) == expected
    calibration['class_table_hash_semantics'] = 'unknown_unless_identical_full_digest_with_known_generator'
    ev = provenance.get('evidence_dir')
    if isinstance(ev, str) and ev:
        open3dis = evidence(ev)
    return bank, calibration, open3dis


def audit_one(name, row):
    result = {'id': name, 'dataset': row['dataset'], 'shot': row['shot'], 'regis': row['regis'],
              'source_ledger_dual_teacher_strict_claim': row.get('dual_teacher_strict')}
    result['config'] = configs(row)
    result['support'] = support(row)
    result['bank'], result['calibration'], result['open3dis_evidence'] = bank_and_calibration(row)
    result['regionplc_teacher'] = region_teacher(row)
    rg = result['open3dis_evidence'].get('region_dir')
    if isinstance(rg, str):
        result['regionplc_teacher']['bank_link_status'] = ('linked_via_calibration_evidence_manifest' if rg == result['regionplc_teacher']['directory'] else 'different_region_dir')
    problems = []
    cfg, sup = result['config'], result['support']
    bank, cal, teacher = result['bank'], result['calibration'], result['regionplc_teacher']
    if cfg['snapshot'].get('matches_ledger_sha256') is not True or cfg['original'].get('matches_ledger_sha256') is not True:
        problems.append('config_missing_mismatch_or_unknown')
    if sup.get('matches_ledger_sha256') is not True or sup.get('count_and_shots_match') is not True:
        problems.append('support_missing_mismatch_or_unknown')
    if not any(item['exists'] for item in cfg.get('phase1', {}).get('candidates', [])):
        problems.append('phase1_missing_at_checked_paths_or_unknown')
    if not any(item['exists'] for item in cfg.get('vlm_3d', {}).get('candidates', [])):
        problems.append('vlm_3d_missing_at_checked_paths_or_unknown')
    if bank.get('schema_status') != 'recognized' or not bank.get('directory_exists'):
        problems.append('bank_schema_or_directory_unknown')
    if bank.get('missing_manifest_named_npz_count') != 0 or bank.get('extra_npz_count') != 0:
        problems.append('bank_inventory_mismatch_or_unknown')
    sample = bank.get('sample', {})
    if sample.get('manifest_hash_match') is not True:
        problems.append('sample_anchor_hash_mismatch_or_unknown')
    missing_fields = sorted({'anchor_conf', 'anchor_teacher'} - set(sample.get('array_headers', {})))
    sample['missing_confidence_or_teacher_fields'] = missing_fields
    if missing_fields:
        problems.append('sample_lacks_confidence_or_teacher_fields')
    if cal.get('status') != 'recognized' or cal.get('matches_manifest_sha256') is not True:
        problems.append('calibration_missing_schema_or_hash_unknown')
    if cal.get('support_basename_matches') is not True or cal.get('provenance_support_sha_matches_ledger') is not True:
        problems.append('calibration_support_content_mismatch_or_unknown')
    if row['dataset'] == 'scpp' and cal.get('expected_external_path_matches') is not True:
        problems.append('scpp_calibration_expected_path_mismatch_or_unknown')
    if teacher.get('prototype_budget_status') != 'same_budget_config_generation_version_unverified':
        problems.append('regionplc_prototype_budget_cross_or_unknown')
    if teacher.get('bank_link_status') != 'linked_via_calibration_evidence_manifest':
        problems.append('regionplc_calibration_evidence_link_unknown_or_different')
    if teacher.get('manifest_ok_npz_missing'):
        problems.append('regionplc_manifest_ok_files_missing')
    if teacher.get('npz_not_named_in_manifest_count', 0):
        problems.append('regionplc_manifest_is_not_full_directory_inventory')
    if result['open3dis_evidence'].get('manifest_status') != 'recognized':
        problems.append('open3dis_evidence_manifest_missing_or_unknown')
    problems.append('historical_calibration_not_strict')
    result['issues'] = problems
    result['strict_budget_status'] = 'not_strict_historical_calibration_workflow'
    result['strict_training_ready'] = False
    return result


def shared_dependencies():
    yaml = 'pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml'
    text_model = 'pointcept/models/PLA/pcseg/models/text_networks/text_models.py'
    embed = 'text_embed/scannet_clip-ViT-B32_lseg.pth'
    cache = Path.home() / '.cache/clip'
    return {'source_scope': 'recovery repo trainer and PLA source, not independently verified against original trainer',
            'vlm_yaml_candidates': [file_info(p) for p in resolve_repo_path(yaml)],
            'clip_text_model_source_candidates': [file_info(p) for p in resolve_repo_path(text_model)],
            'clip_backbone_in_yaml': 'ViT-B/32',
            'clip_cache_directory': str(cache), 'clip_cache_directory_exists': cache.is_dir(),
            'clip_default_model_candidate': file_info(cache / 'ViT-B-32.pt', False),
            'clip_download_behavior': 'recovery text_models.py calls clip._download with ~/.cache/clip',
            'yaml_precomputed_embedding_candidates': [file_info(p, False) for p in resolve_repo_path(embed)],
            'embedding_note': 'recovery trainer sets EXTRACT_EMBED=True; YAML precomputed path is not proof of runtime use'}


def recovery_inventory():
    base = USER / 'work2_recovery_20261118_v1'
    pattern = re.compile(r'phase.?1|sparse.?unet|vit.?b.?32|ogd', re.I)
    out = {}
    for part in ('downloads', 'caches', 'reports', 'backups'):
        root = base / part
        record = {'root': str(root), 'exists': root.is_dir(), 'items': 0,
                  'matching_names': [], 'matching_small_manifests': [], 'small_manifests_checked': 0}
        if root.is_dir():
            for directory, dirs, files in os.walk(str(root), followlinks=False):
                dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__')]
                for name in dirs + files:
                    p = Path(directory) / name
                    record['items'] += 1
                    if pattern.search(name):
                        item = {'path': str(p), 'is_symlink': p.is_symlink()}
                        if p.is_file() and not p.is_symlink():
                            item['bytes'] = p.stat().st_size
                            item['sha256_status'] = 'not_computed_candidate_requires_review'
                        record['matching_names'].append(item)
                    if ('manifest' in name.lower() and p.suffix.lower() in ('.json', '.txt', '.log')
                            and p.is_file() and not p.is_symlink() and p.stat().st_size <= 2000000):
                        try:
                            text = p.read_text(encoding='utf-8')
                            record['small_manifests_checked'] += 1
                            if pattern.search(text):
                                record['matching_small_manifests'].append(file_info(p))
                        except (OSError, UnicodeError):
                            record.setdefault('unreadable_manifests', []).append(str(p))
        out[part] = record
    return out


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA_VISIBLE_DEVICES must be explicitly empty')
    raw = LEDGER.read_bytes()
    payload = json.loads(raw)
    entries = payload.get('entries')
    if not isinstance(entries, dict) or len(entries) != 20:
        raise ValueError('expected exactly 20 ledger entries')
    results = []
    for name, row in sorted(entries.items()):
        try:
            results.append(audit_one(name, row))
        except Exception as exc:
            results.append({'id': name, 'dataset': row.get('dataset'), 'shot': row.get('shot'),
                            'regis': row.get('regis'), 'strict_training_ready': False,
                            'strict_budget_status': 'unknown_audit_error',
                            'audit_error': type(exc).__name__ + ': ' + str(exc)})
    def count(predicate):
        return sum(bool(predicate(r)) for r in results)
    summary = {'rows': len(results), 'errors': count(lambda r: 'audit_error' in r),
               'config_snapshot_matches_ledger': count(lambda r: r.get('config', {}).get('snapshot', {}).get('matches_ledger_sha256') is True),
               'config_original_matches_ledger': count(lambda r: r.get('config', {}).get('original', {}).get('matches_ledger_sha256') is True),
               'original_vs_snapshot_equal': count(lambda r: r.get('config', {}).get('original_vs_snapshot_bytes_and_sha_equal') is True),
               'support_hash_matches_ledger': count(lambda r: r.get('support', {}).get('matches_ledger_sha256') is True),
               'support_expected_counts': count(lambda r: r.get('support', {}).get('count_and_shots_match') is True),
               'phase1_at_least_one_candidate_exists': count(lambda r: any(x['exists'] for x in r.get('config', {}).get('phase1', {}).get('candidates', []))),
               'vlm_3d_at_least_one_candidate_exists': count(lambda r: any(x['exists'] for x in r.get('config', {}).get('vlm_3d', {}).get('candidates', []))),
               'bank_manifest_recognized': count(lambda r: r.get('bank', {}).get('schema_status') == 'recognized'),
               'bank_sample_anchor_hash_matches': count(lambda r: r.get('bank', {}).get('sample', {}).get('manifest_hash_match') is True),
               'bank_inventory_exact': count(lambda r: r.get('bank', {}).get('missing_manifest_named_npz_count') == 0 and r.get('bank', {}).get('extra_npz_count') == 0),
               'sample_missing_confidence_or_teacher_fields': count(lambda r: bool(r.get('bank', {}).get('sample', {}).get('missing_confidence_or_teacher_fields'))),
               'calibration_manifest_hash_matches': count(lambda r: r.get('calibration', {}).get('matches_manifest_sha256') is True),
               'calibration_provenance_support_hash_matches': count(lambda r: r.get('calibration', {}).get('provenance_support_sha_matches_ledger') is True),
               'region_teacher_budget_status_counts': dict(collections.Counter(r.get('regionplc_teacher', {}).get('prototype_budget_status', 'unknown') for r in results)),
               'region_teacher_bank_link_status_counts': dict(collections.Counter(r.get('regionplc_teacher', {}).get('bank_link_status', 'unknown') for r in results)),
               'issue_counts': dict(collections.Counter(issue for r in results for issue in r.get('issues', []))),
               'strict_budget_status_counts': dict(collections.Counter(r.get('strict_budget_status', 'unknown') for r in results)),
               'strict_training_ready': count(lambda r: r.get('strict_training_ready') is True)}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    meta = {'generated_utc': stamp, 'source_ledger': str(LEDGER), 'source_ledger_sha256': sha(raw),
            'script_sha256': sha(Path(__file__).read_bytes()), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
            'python': sys.version, 'numpy': np.__version__, 'query_or_val_gt_read': False,
            'checkpoint_tensors_loaded': False, 'checkpoint_sha256_computed': False,
            'scope': 'read-only training assets; metadata plus one bank anchor array per row',
            'shared_dependencies': shared_dependencies(),
            'recovery_inventory': recovery_inventory(),
            'historical_evidence': {'region_dump_sc200': 'dump_regionplc_train_keyed_v1.py:139-165',
                                    'region_dump_scpp': 'dump_regionplc_train_keyed_pp_v1.py',
                                    'calibration_sc200': 'calibrate_f2_crossfit_v2_isotonic.py:109-157',
                                    'calibration_scpp': 'calibrate_f2_crossfit_pp_v2.py:83-106,135-140'}}
    ledger_output = OUT / ('assets_ledger_' + stamp + '.json')
    summary_output = OUT / ('assets_summary_' + stamp + '.json')
    with ledger_output.open('x', encoding='utf-8') as f:
        json.dump({'meta': meta, 'entries': results}, f, indent=2, ensure_ascii=False)
        f.write('\n')
    with summary_output.open('x', encoding='utf-8') as f:
        json.dump({'meta': meta, 'ledger_output': str(ledger_output), 'summary': summary}, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'ledger_output': str(ledger_output), 'summary_output': str(summary_output),
                      'summary': summary}, ensure_ascii=False, indent=2))
    return 1 if summary['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
