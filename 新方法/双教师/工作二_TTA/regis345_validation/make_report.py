#!/usr/bin/env python3
"""Audit saved regis3/4/5 artifacts and generate one Chinese report, without GT or model execution."""
import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

_parts_spec = importlib.util.spec_from_file_location('report_parts', Path(__file__).resolve().with_name('report_parts.py'))
_parts_module = importlib.util.module_from_spec(_parts_spec)
_parts_spec.loader.exec_module(_parts_module)
present_report = _parts_module.present_report

SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
SCALAR_EXTRA = ('present_target_base_iou', 'present_target_novel_iou', 'present_target_mean_iou')
CLASSES, BASE, SCENES, TOL = 57, 12, 312, 1e-9
SUPPORT_FILES = {'control_memory.npz', 'source_support.npz', 'manifest.json', 'input_identity.json', 'runtime.json', 'cost.json'}
SELECTION_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
EVAL_FILES = {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'timeout.json', 'failure_cost.json'}
COMPARISONS = (('linear', 'vs_source', 'source'), ('random_linear', 'vs_source', 'source'),
               ('random_relu', 'vs_source', 'source'), ('random_relu', 'vs_zero_update', 'zero_update'),
               ('random_relu', 'vs_linear', 'linear'), ('random_relu', 'vs_random_linear', 'random_linear'))
RAW_CLASS_IDS = (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
                 5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31,
                 42, 81, 25, 36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65)
CLASS_NAMES = ('refrigerator', 'desk', 'curtain', 'bookshelf', 'bed', 'table', 'window', 'cabinet',
               'door', 'chair', 'floor', 'wall', 'trash can', 'ceiling', 'doorframe', 'object', 'shelf',
               'sink', 'picture', 'backpack', 'couch', 'box', 'pillow', 'radiator', 'mirror', 'whiteboard',
               'lamp', 'toilet', 'book', 'monitor', 'towel', 'tv', 'clothes', 'coffee table', 'office chair',
               'nightstand', 'bag', 'dresser', 'toilet paper', 'recycling bin', 'kitchen cabinet', 'bathtub',
               'telephone', 'plant', 'stool', 'keyboard', 'shoe', 'jacket', 'shower curtain', 'armchair',
               'microwave', 'computer tower', 'bathroom vanity', 'kitchen counter', 'shower wall',
               'paper towel dispenser', 'file cabinet')
CLASS_ZH = (
    '冰箱', '书桌', '窗帘', '书架', '床', '桌子', '窗户', '柜子', '门', '椅子', '地板', '墙',
    '垃圾桶', '天花板', '门框', '物体', '搁架', '水槽', '画', '背包', '沙发', '箱子', '枕头',
    '暖气片', '镜子', '白板', '灯', '马桶', '书', '显示器', '毛巾', '电视', '衣物', '茶几',
    '办公椅', '床头柜', '包', '梳妆柜', '卫生纸', '回收桶', '厨房橱柜', '浴缸', '电话', '植物',
    '凳子', '键盘', '鞋', '夹克', '浴帘', '扶手椅', '微波炉', '电脑主机', '浴室盥洗柜',
    '厨房台面', '淋浴间墙面', '纸巾分配器', '文件柜')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def member(root, name):
    need(isinstance(name, str) and name not in ('', '.', '..')
         and '/' not in name and '\\' not in name and ':' not in name, '不安全的成员名: ' + str(name))
    root = root.resolve()
    path = root / name
    need(not path.is_symlink() and path.is_file() and path.resolve().parent == root,
         '成员不存在、为链接或超出目录: ' + str(path))
    return path


def bind(path, expected):
    need(valid_sha(expected), 'SHA-256 必须为 64 位小写十六进制')
    need(not path.is_symlink() and path.is_file() and sha(path) == expected, 'SHA-256 不符: ' + str(path))


def load(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'JSON 重复键: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('JSON 非有限数: ' + value)
    with path.open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique, parse_constant=invalid)


def overlaps(a, b):
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


def audit_stages(args):
    specs = {
        'support': (args.support_dir, 'support_seal.json', args.support_seal_sha256, SUPPORT_FILES),
        'selection': (args.selection_dir, 'selection_seal.json', args.selection_seal_sha256, SELECTION_FILES),
        str(SEEDS[0]): (args.seed06_dir, 'prediction_seal.json', args.seed06_seal_sha256, None),
        str(SEEDS[1]): (args.seed07_dir, 'prediction_seal.json', args.seed07_seal_sha256, None),
        'evaluation': (args.evaluation_dir, 'evaluation_seal.json', args.evaluation_seal_sha256, EVAL_FILES),
    }
    roots = [Path(spec[0]).absolute() for spec in specs.values()]
    out = Path(args.out_dir).absolute()
    need(not out.exists() and not out.is_symlink(), '输出目录必须不存在')
    need(out.parent.is_dir(), '输出目录的父目录必须已存在')
    for i, root in enumerate(roots):
        need(root.is_dir() and not root.is_symlink(), '输入必须是真实产物目录: ' + str(root))
        need(not overlaps(out, root), '输出和输入目录重叠: ' + str(root))
        need(all(not overlaps(root, other) for other in roots[:i]), '各阶段目录必须互不重叠')
    need(not overlaps(out, Path(__file__).resolve()), '输出目录不得包含本脚本')
    stages = {}
    for key, (folder, seal_name, expected, fixed) in specs.items():
        root = Path(folder).absolute()
        seal_path = member(root, seal_name)
        bind(seal_path, expected)
        seal = load(seal_path)
        files = seal.get('files')
        need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and isinstance(files, dict),
             key + ' 封存格式')
        if fixed is not None:
            need(set(files) == fixed, key + ' 封存清单')
        else:
            rows = seal.get('scene_predictions')
            need(isinstance(rows, list) and len(rows) == SCENES and all(isinstance(row, dict) for row in rows),
                 key + ' 扫描数')
            names = [row.get('scene') for row in rows]
            need(all(isinstance(s, str) and re.fullmatch(r'scene\d{4}_\d{2}', s) for s in names)
                 and names == sorted(set(names)), key + ' 扫描顺序')
            expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
            for row in rows:
                scene = row['scene']
                paths = {'prediction': 'predictions_' + scene + '.npz', 'sample': 'sample_' + scene + '.npz',
                         'checks': 'checks_' + scene + '.json'}
                hashes = row.get('sha256')
                need(type(row.get('points')) is int and row['points'] > 0 and row.get('paths') == paths
                     and isinstance(hashes, dict) and set(hashes) == set(paths)
                     and all(files.get(name) == hashes[kind] for kind, name in paths.items()), key + ' 扫描绑定 ' + scene)
                expected_files.update(paths.values())
            need(set(files) == expected_files and seal.get('stage') == 'full' and seal.get('seed') == int(key)
                 and seal.get('branches') == list(BRANCHES) and seal.get('query_labels_read') is False
                 and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False
                 and seal.get('no_full_probability_saved') is True, key + ' 预测封存结构')
        actual_names = {p.name for p in root.iterdir() if p.name not in MUTABLE | {seal_name}}
        need(actual_names == set(files), key + ' 文件清单与封存不符')
        count = 0
        for name, digest in files.items():
            bind(member(root, name), digest)
            count += 1
        bind(seal_path, expected)
        stages[key] = dict(path=root, seal=seal, seal_name=seal_name, expected=expected, count=count)
    need([stages[k]['count'] for k in ('support', 'selection', str(SEEDS[0]), str(SEEDS[1]), 'evaluation')]
         == [6, 6, 939, 939, 5] and sum(x['count'] for x in stages.values()) == 1895, '封存成员数异常')
    evaluation = stages['evaluation']['seal']
    support, selection = stages['support']['seal'], stages['selection']['seal']
    identity = load(member(stages['evaluation']['path'], 'input_identity.json'))
    need(evaluation.get('stage') == 'regis{}_full_inference_rng2'.format(args.regis)
         and evaluation.get('regis') == args.regis and evaluation.get('query_labels_read') is True
         and evaluation.get('inputs') == identity and identity.get('regis') == args.regis
         and support.get('stage') == 'full' and support.get('same_pass') is True
         and support.get('query_labels_read') is False and selection.get('stage') == 'select'
         and selection.get('seed') == SEEDS[0] and selection.get('query_labels_read') is False, '阶段身份或范围')
    expected_preds = {str(seed): stages[str(seed)]['expected'] for seed in SEEDS}
    need(identity.get('support_seal_sha256') == stages['support']['expected']
         and identity.get('selection_seal_sha256') == stages['selection']['expected']
         and identity.get('prediction_seal_sha256') == expected_preds, '评价 seal 与外部 seal 未绑定')
    sin, cin = support.get('inputs', {}), selection.get('inputs', {})
    pin = identity.get('prediction_inputs')
    need(isinstance(pin, dict) and pin == dict(cin, selection_seal=stages['selection']['expected'])
         and cin.get('support_seal') == stages['support']['expected']
         and all(stages[str(seed)]['seal'].get('inputs') == pin for seed in SEEDS), '选择与预测输入绑定')
    need(sin.get('regis') == cin.get('regis') == args.regis
         and all(sin.get(k) == cin.get(k) for k in ('config', 'checkpoint', 'registration', 'extractor', 'cache_worker', 'protocol', 'source_ledger'))
         and identity.get('source_ledger_sha256') == sin.get('source_ledger') == evaluation.get('source_ledger_sha256')
         and identity.get('model_state_sha256') == cin.get('source_model_state')
         and identity.get('plan_sha256') == cin.get('plan')
         and identity.get('checkpoint_sha256') == sin.get('checkpoint')
         and identity.get('config_sha256') == sin.get('config')
         and identity.get('registration_sha256') == sin.get('registration'), '跨阶段注册/源身份不符')
    for key in ('support', 'selection', str(SEEDS[0]), str(SEEDS[1])):
        expected_summary = identity[key + '_summary_sha256'] if key in ('support', 'selection') else identity['prediction_summary_sha256'][key]
        path = member(stages[key]['path'], 'summary.json')
        bind(path, expected_summary)
        summary = load(path)
        seal_key = {'support': 'support_seal_sha256', 'selection': 'selection_seal_sha256'}.get(key, 'prediction_seal_sha256')
        need(summary.get('status') == 'completed' and summary.get('completed') is True
             and summary.get('engineering_passed') is True and summary.get('regis') == args.regis
             and summary.get(seal_key) == stages[key]['expected'] and summary.get('query_labels_read') is False
             and summary.get('source_model_update_count') == 0 and summary.get('secondary_errors') == [], key + ' summary')
        stages[key]['summary'] = summary
    result_summary = load(member(stages['evaluation']['path'], 'results_summary.json'))
    summary = load(member(stages['evaluation']['path'], 'summary.json'))
    need(summary == dict(result_summary, evaluation_seal_sha256=stages['evaluation']['expected'])
         and summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('regis') == args.regis and summary.get('query_labels_read') is True, '评价 summary 回链或内容')
    stages['evaluation']['summary'] = summary
    stages['evaluation']['identity'] = identity
    return stages, out


def verify_metadata(stages, regis):
    support = stages['support']
    root = support['path']
    manifest = load(member(root, 'manifest.json'))
    sin = load(member(root, 'input_identity.json'))
    select_root = stages['selection']['path']
    select_id = load(member(select_root, 'input_identity.json'))
    selection = load(member(select_root, 'selection.json'))
    counts = manifest.get('per_class_counts', {})
    room_counts = manifest.get('physical_room_counts_by_class', {})
    scenes = manifest.get('memory_scenes', [])
    need(manifest.get('status') == 'completed' and manifest.get('stage') == 'full' and manifest.get('regis') == regis
         and manifest.get('shot') == 5 and manifest.get('num_classes') == CLASSES and manifest.get('num_base') == BASE
         and manifest.get('same_pass') is True and manifest.get('query_gt_used') is False
         and manifest.get('source_model_saw_support') is True and manifest.get('train_validation_physical_room_overlap') == []
         and manifest.get('support_validation_physical_room_overlap') == []
         and sin.get('inputs') == support['seal']['inputs'] and sin.get('regis') == regis
         and sin.get('model_state_sha256') == select_id.get('source_model_state_sha256')
         == manifest.get('source_model_state_sha256') == stages['evaluation']['identity'].get('model_state_sha256')
         and manifest.get('source_checkpoint_sha256') == sin['inputs'].get('checkpoint')
         and manifest.get('source_config_sha256') == sin['inputs'].get('config')
         and manifest.get('registration_sha256') == sin['inputs'].get('registration')
         and sin.get('support_labels_authorized') is True and sin.get('query_labels_read') is False, '支持元数据')
    need(isinstance(scenes, list) and len(scenes) == len(set(scenes))
         and all(isinstance(s, str) and re.fullmatch(r'scene\d{4}_\d{2}', s) for s in scenes)
         and set(counts) == set(room_counts) == {str(i) for i in range(CLASSES)}
         and all(type(counts[str(i)]) is int and counts[str(i)] > 0 and type(room_counts[str(i)]) is int
                 and room_counts[str(i)] >= 2 for i in range(CLASSES)), '支持覆盖元数据')
    n, rooms = sum(counts.values()), len({s[:9] for s in scenes})
    need(manifest.get('control_nodes') == n == support['summary'].get('nodes') == select_id.get('support_nodes')
         and len(scenes) == support['summary'].get('scene_count') and rooms == select_id.get('physical_rooms')
         and manifest.get('occurrence_count') - manifest.get('duplicate_occurrences_removed') == n
         and select_id.get('support_room_counts_by_class') == [room_counts[str(i)] for i in range(CLASSES)]
         and select_id.get('support_query_room_overlap') == 0
         and select_id.get('inputs') == stages['selection']['seal']['inputs']
         and select_id.get('regis') == regis and select_id.get('query_labels_read') is False, '支持统计与选择输入不符')
    need(selection.get('query_labels_read') is False and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False
         and set(selection.get('variants', {})) == set(VARIANTS), '选择来源')
    chosen = {}
    for branch in VARIANTS:
        item = selection['variants'][branch]
        alpha, ridge, temperature = (item.get(k) for k in ('alpha', 'lambda_rel', 'temperature'))
        need(type(alpha) in (int, float) and alpha in (0., .05, .1, .2, .4)
             and ((alpha == 0 and ridge is None and temperature is None)
                  or (alpha != 0 and ridge in (.01, .1, 1.) and type(temperature) in (int, float)
                      and math.isfinite(temperature) and 1e-4 <= temperature <= 1e4)), branch + ' 选择元组')
        need(all(type(item.get(k)) in (int, float) and math.isfinite(item[k])
                 for k in ('baseline_nll', 'selected_nll', 'improvement'))
             and abs(item['baseline_nll'] - item['selected_nll'] - item['improvement']) <= 1e-10, branch + ' 选择记录')
        chosen[branch] = dict(alpha=alpha, lambda_rel=ridge, temperature=temperature)
    need(selection.get('any_nonzero') == any(chosen[b]['alpha'] != 0 for b in VARIANTS), '选择分支状态')
    costs = {key: load(member(value['path'], 'cost.json')) for key, value in stages.items()}
    scost, ccost, ecost = costs['support'], costs['selection'], costs['evaluation']
    need(ecost.get('device') == 'cpu' and ecost.get('query_labels_read') is True
         and ecost.get('evaluation_fit_count') == ecost.get('query_fit_count')
         == ecost.get('evaluation_model_forward_count') == ecost.get('source_model_update_count') == 0
         and ecost.get('verified_prediction_scenes') == 2 * SCENES
         and ecost.get('target_scenes_attempted') == SCENES, '评价成本记录')
    oof = ccost.get('oof_ridge_solve_count')
    final = ccost.get('final_model_count')
    need(oof == 9 * rooms == len(ccost.get('solve_events', []))
         and final == 1 + sum(chosen[b]['alpha'] != 0 for b in VARIANTS)
         and ccost.get('fit_count') == ccost.get('closed_form_solve_count') == oof + final
         == stages['selection']['summary'].get('fit_count')
         and ccost.get('temperature_fit_count') == len(ccost.get('temperature_events', [])) == 9
         and scost.get('fit_count') == 0 and scost.get('source_forward_fragment_calls')
         == support['summary'].get('source_forward_fragment_calls'), '支持/选择成本')
    for seed in SEEDS:
        key = str(seed)
        cost, summary = costs[key], stages[key]['summary']
        rows = cost.get('scenes')
        need(isinstance(rows, list) and len(rows) == SCENES
             and sum(r.get('source_forward_fragment_calls', 0) for r in rows) == cost.get('source_forward_fragment_calls')
             == summary.get('source_forward_fragment_calls')
             and cost.get('fit_count') == cost.get('closed_form_solve_count') == cost.get('temperature_fit_count') == 0
             and cost.get('query_labels_read') is False and cost.get('full_probability_saved') is False, key + ' 查询成本')
        pred_id = load(member(stages[key]['path'], 'input_identity.json'))
        need(pred_id.get('inputs') == stages[key]['seal']['inputs'] and pred_id.get('inference_seed') == seed
             and pred_id.get('regis') == regis and pred_id.get('query_labels_read') is False, key + ' 查询身份')
    return dict(manifest=manifest, support_nodes=n, support_scenes=len(scenes), support_rooms=rooms,
                counts=counts, room_counts=room_counts, selection=selection, chosen=chosen, costs=costs)


def metrics(cm):
    target, intersection = cm.sum(axis=1), np.diag(cm)
    union = target + cm.sum(axis=0) - intersection
    iou = np.zeros(CLASSES, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:BASE].mean()), float(iou[BASE:].mean())
    present = target > 0
    def present_mean(start, end):
        selected = present[start:end]
        return float(100 * iou[start:end][selected].mean()) if selected.any() else None
    points, correct = int(target.sum()), int(intersection.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                mean_iou=float(100 * iou.mean()), accuracy=float(100 * correct / points) if points else None,
                present_target_base_iou=present_mean(0, BASE), present_target_novel_iou=present_mean(BASE, CLASSES),
                present_target_mean_iou=present_mean(0, CLASSES), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), intersection=intersection.tolist(),
                target=target.tolist(), union=union.tolist(), iou=(100 * iou).tolist(),
                evaluated_points=points, correct_points=correct)


def coverage(cm, total):
    target = cm.sum(1)
    present = np.flatnonzero(target > 0).tolist()
    count = int(target.sum())
    base = sum(i < BASE for i in present)
    return dict(total_points=total, evaluated_points=count, ignored_points=total - count,
                base_present_count=base, novel_present_count=len(present) - base,
                base_coverage=base / BASE, novel_coverage=(len(present) - base) / (CLASSES - BASE),
                present_class_indices=present)


class Comparator:
    def __init__(self):
        self.max_error = 0.0
        self.float_comparisons = 0

    def compare(self, actual, saved, label):
        if isinstance(actual, dict):
            need(isinstance(saved, dict) and set(actual) == set(saved), label + ' 字段')
            for key in actual:
                self.compare(actual[key], saved[key], label + '.' + str(key))
        elif isinstance(actual, (list, tuple)):
            need(isinstance(saved, (list, tuple)) and len(actual) == len(saved), label + ' 长度')
            for i, (left, right) in enumerate(zip(actual, saved)):
                self.compare(left, right, label + '[' + str(i) + ']')
        elif isinstance(actual, (float, np.floating)):
            need(type(saved) in (int, float) and math.isfinite(float(saved)), label + ' 数值')
            delta = abs(float(actual) - float(saved))
            need(delta <= TOL, label + ' 误差 ' + str(delta))
            self.max_error = max(self.max_error, delta)
            self.float_comparisons += 1
        else:
            need(type(actual) == type(saved) and actual == saved, label + ' 不一致')


def audit_predictions(stages, scenes, chosen):
    stats = dict(scans=0, sample_points=0, invalid=0, compared_all_points={}, diagnostics={})
    for seed in SEEDS:
        key = str(seed)
        stage = stages[key]
        rows = stage['seal']['scene_predictions']
        need([r['scene'] for r in rows] == list(scenes), key + ' 扫描轴')
        changes, diagnostics = {}, {}
        for row in rows:
            scene, n, paths = row['scene'], row['points'], row['paths']
            with np.load(member(stage['path'], paths['prediction']), allow_pickle=False) as z:
                need(len(z.files) == 4 and set(z.files) == {'scene', 'point_id', 'pred', 'branches'}, key + ' 标签字段')
                name, ids, pred, branches = (z[k] for k in ('scene', 'point_id', 'pred', 'branches'))
                need(name.shape == () and str(name) == scene and tuple(branches) == BRANCHES
                     and ids.dtype == np.int64 and ids.shape == (n,)
                     and np.array_equal(ids, np.arange(n, dtype=np.int64))
                     and pred.dtype == np.uint8 and pred.shape == (5, n)
                     and np.all(pred < CLASSES) and np.array_equal(pred[0], pred[1]), key + ' 标签 ' + scene)
                first = pred[:, :min(n, 16)].copy()
                invalid_fallback = np.all(pred[1:] == pred[0], axis=0)
                changes[scene] = {(b, ref): int(np.count_nonzero(pred[BRANCHES.index(b)] != pred[BRANCHES.index(ref)]))
                                  for b, _, ref in COMPARISONS}
                for b in VARIANTS:
                    if chosen[b]['alpha'] == 0:
                        need(np.array_equal(pred[BRANCHES.index(b)], pred[0]), key + ' 零 alpha 标签')
            checks = load(member(stage['path'], paths['checks']))
            adapter = checks.get('adapter_checks', {})
            hashes, fmt = checks.get('probability_sha256', {}), checks.get('probability_hash_format', {})
            invalid = adapter.get('invalid_feature_rows')
            need(isinstance(invalid, list) and all(type(i) is int and 0 <= i < n for i in invalid)
                 and invalid == sorted(set(invalid)) and len(invalid) == row.get('invalid_feature_count')
                 == adapter.get('invalid_feature_count') and checks.get('query_labels_read') is False
                 and checks.get('full_probability_saved') is False and adapter.get('query_labels_read') is False
                 and adapter.get('selection') == chosen and adapter.get('source_zero_exact') is True
                 and adapter.get('source_zero_argmax_equal') is True and adapter.get('source_model_update_count') == 0
                 and set(hashes) == set(BRANCHES) and all(valid_sha(v) for v in hashes.values())
                 and hashes['source'] == hashes['zero_update'] and fmt.get('algorithm') == 'sha256'
                 and fmt.get('dtype') == 'float32' and fmt.get('byte_order') == 'little' and fmt.get('order') == 'C'
                 and fmt.get('shape') == [n, CLASSES] and fmt.get('branches') == list(BRANCHES), key + ' checks ' + scene)
            need(np.all(invalid_fallback[invalid]), key + ' 无效特征全量标签回退 ' + scene)
            with np.load(member(stage['path'], paths['sample']), allow_pickle=False) as z:
                m = min(16, n)
                need(len(z.files) == 4 and set(z.files) == {'scene', 'point_id', 'prob', 'branches'}, key + ' 样本字段')
                name, ids, prob, branches = (z[k] for k in ('scene', 'point_id', 'prob', 'branches'))
                need(name.shape == () and str(name) == scene and tuple(branches) == BRANCHES
                     and ids.dtype == np.int64 and np.array_equal(ids, np.arange(m, dtype=np.int64))
                     and prob.dtype == np.float32 and prob.shape == (5, m, CLASSES)
                     and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
                     and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0)
                     and np.array_equal(prob.argmax(axis=2), first)
                     and prob[0].tobytes() == prob[1].tobytes(), key + ' 样本 ' + scene)
                for branch in VARIANTS:
                    index = BRANCHES.index(branch)
                    if chosen[branch]['alpha'] == 0:
                        need(prob[index].tobytes() == prob[0].tobytes()
                             and hashes[branch] == hashes['source'], key + ' 零 alpha 样本')
                    invalid_sample = [i for i in invalid if i < m]
                    need(np.array_equal(prob[index, invalid_sample].view(np.uint32),
                                        prob[0, invalid_sample].view(np.uint32)), key + ' 无效特征样本回退')
            diagnostics[scene] = dict(invalid_feature_count=len(invalid), probability_sha256=hashes,
                                      independently_rechecked_sample_points=m, full_probability_saved=False)
            stats['scans'] += 1
            stats['sample_points'] += m
            stats['invalid'] += len(invalid)
        stats['compared_all_points'][seed] = changes
        stats['diagnostics'][seed] = diagnostics
    return stats


def audit_confusion(stages, regis, meta):
    root = stages['evaluation']['path']
    ev = load(member(root, 'evaluation.json'))
    saved_summary = load(member(root, 'results_summary.json'))
    identity = stages['evaluation']['identity']
    need(ev.get('schema_version') == 1 and ev.get('stage') == 'regis{}_full_inference_rng2'.format(regis)
         and ev.get('regis') == ev.get('support_registration') == regis and ev.get('primary_candidate') == 'linear'
         and ev.get('controls') == ['random_linear', 'random_relu'] and ev.get('branches') == list(BRANCHES)
         and ev.get('inference_rng_seeds') == list(SEEDS) and ev.get('training_model_count') == 1
         and ev.get('historical_validation_exposure') is True and ev.get('blind_test') is False
         and ev.get('full_probability_saved') is False and ev.get('full_probability_independently_verifiable') is False
         and ev.get('predictions_fully_sealed_before_target_read') is True and ev.get('labels_used_only_for_evaluation') is True
         and ev.get('zero_union_policy') == 'zero_iou_in_all_class_macro'
         and ev.get('leave_one_scope') == 'one scan, not one physical room'
         and ev.get('support_seal_sha256') == stages['support']['expected']
         and ev.get('selection_seal_sha256') == stages['selection']['expected']
         and ev.get('prediction_seal_sha256') == identity['prediction_seal_sha256']
         and ev.get('prediction_summary_sha256') == identity['prediction_summary_sha256']
         and ev.get('support_summary_sha256') == identity['support_summary_sha256']
         and ev.get('selection_summary_sha256') == identity['selection_summary_sha256']
         and ev.get('prediction_inputs') == identity['prediction_inputs']
         and ev.get('source_ledger_sha256') == identity['source_ledger_sha256']
         and ev.get('source_model_update_count') == ev.get('evaluation_fit_count')
         == ev.get('query_fit_count') == ev.get('evaluation_model_forward_count') == 0
         and ev.get('auto_select_branch') is False
         and ev.get('selection') == meta['selection'] and ev.get('support_cost') == meta['costs']['support']
         and ev.get('selection_cost') == meta['costs']['selection']
         and ev.get('prediction_cost') == {str(seed): meta['costs'][str(seed)] for seed in SEEDS}, '评价身份/范围')
    names, raw = ev.get('class_names'), ev.get('raw_class_ids')
    need(names == list(CLASS_NAMES) and raw == list(RAW_CLASS_IDS)
         and len(CLASS_ZH) == CLASSES, '类别名称或原始类别 ID 轴不符')
    with np.load(member(root, 'confusion.npz'), allow_pickle=False) as z:
        need(len(z.files) == 5 and set(z.files) == {'scene_confusion', 'confusion', 'seeds', 'scenes', 'branches'}, '混淆矩阵字段')
        cm, total = z['scene_confusion'], z['confusion']
        scenes = tuple(str(x) for x in z['scenes'])
        need(cm.dtype == total.dtype == np.int64 and cm.shape == (2, SCENES, 5, CLASSES, CLASSES)
             and total.shape == (2, 5, CLASSES, CLASSES) and np.all(cm >= 0)
             and np.array_equal(cm.sum(axis=1), total) and tuple(z['seeds']) == SEEDS
             and tuple(z['branches']) == BRANCHES and list(scenes) == ev['scenes'], '混淆矩阵轴或求和')
        cm, total = cm.copy(), total.copy()
    need(np.array_equal(cm[0, :, 0].sum(axis=2), cm[1, :, 0].sum(axis=2)), '两 RNG 目标计数不同')
    pred_stats = audit_predictions(stages, scenes, meta['chosen'])
    cmp = Comparator()
    results = {}
    for si, seed in enumerate(SEEDS):
        key = str(seed)
        run = ev['runs'][key]
        need(set(run['per_scene']) == set(run['leave_one_scene']) == set(scenes), key + ' 逐扫描清单')
        aggregate = {b: metrics(total[si, i]) for i, b in enumerate(BRANCHES)}
        per_scene, loo = {}, {}
        for j, scene in enumerate(scenes):
            row = run['per_scene'][scene]
            n = stages[key]['seal']['scene_predictions'][j]['points']
            need(row['n_points'] == n and np.array_equal(cm[si, j, 0], cm[si, j, 1]), key + ' source/zero CM')
            need(all(np.array_equal(cm[si, j, i].sum(1), cm[si, j, 0].sum(1)) for i in range(5)), key + ' 逐扫描目标边际')
            cmp.compare(coverage(cm[si, j, 0], n), row['target_present'], key + scene + '.coverage')
            cmp.compare(pred_stats['diagnostics'][seed][scene], row['prediction_diagnostics'], key + scene + '.diagnostics')
            per_scene[scene] = {b: metrics(cm[si, j, i]) for i, b in enumerate(BRANCHES)}
            loo[scene] = {b: metrics(total[si, i] - cm[si, j, i]) for i, b in enumerate(BRANCHES)}
            for b in BRANCHES:
                cmp.compare(per_scene[scene][b], row['branches'][b]['metrics'], key + scene + b)
                saved_loo = run['leave_one_scene'][scene][b]
                cmp.compare({k: loo[scene][b][k] for k in METRICS}, saved_loo['metrics'], key + scene + b + '.loo')
                delta = {k: None if loo[scene][b][k] is None or loo[scene]['source'][k] is None
                         else loo[scene][b][k] - loo[scene]['source'][k] for k in METRICS}
                cmp.compare(delta, saved_loo['delta_pp_vs_source'], key + scene + b + '.loo_delta')
            for branch, name, reference in COMPARISONS:
                saved = row['branches'][branch]['comparisons'][name]
                need(saved['reference_branch'] == reference, key + scene + ' 对照分支')
                delta = {k: None if per_scene[scene][branch][k] is None or per_scene[scene][reference][k] is None
                         else per_scene[scene][branch][k] - per_scene[scene][reference][k] for k in METRICS}
                cmp.compare(delta, saved['delta_pp'], key + scene + branch + name + '.delta')
                trans = saved['transition']
                net = per_scene[scene][branch]['correct_points'] - per_scene[scene][reference]['correct_points']
                need(trans['changed_all_points'] == pred_stats['compared_all_points'][seed][scene][(branch, reference)]
                     and trans['net_corrected'] == trans['corrected'] - trans['damaged'] == net
                     and trans['evaluated_points'] == per_scene[scene][branch]['evaluated_points']
                     and 0 <= trans['corrected'] + trans['damaged'] <= trans['changed'] <= trans['changed_all_points'] <= n,
                     key + scene + branch + name + ' transition')
        for b in BRANCHES:
            cmp.compare(aggregate[b], run['aggregate'][b]['metrics'], key + b + '.aggregate')
        total_points = sum(r['points'] for r in stages[key]['seal']['scene_predictions'])
        cmp.compare(coverage(total[si, 0], total_points), run['target_present'], key + '.coverage')
        transitions = {}
        for branch, name, reference in COMPARISONS:
            saved = run['aggregate'][branch]['comparisons'][name]
            need(saved['reference_branch'] == reference, key + branch + name + ' 对照分支')
            delta = {k: None if aggregate[branch][k] is None or aggregate[reference][k] is None
                     else aggregate[branch][k] - aggregate[reference][k] for k in METRICS}
            cmp.compare(delta, saved['delta_pp'], key + branch + name + '.aggregate_delta')
            trans = saved['transition']
            need(all(type(v) is int for v in trans.values()), 'transition 整数')
            for field, value in trans.items():
                need(sum(run['per_scene'][scene]['branches'][branch]['comparisons'][name]['transition'][field]
                         for scene in scenes) == value, key + branch + name + ' transition 求和')
            net = aggregate[branch]['correct_points'] - aggregate[reference]['correct_points']
            need(trans['net_corrected'] == trans['corrected'] - trans['damaged'] == net, 'transition 净正确数')
            transitions[(branch, reference)] = trans
        gates = {}
        for branch in VARIANTS:
            m, source = aggregate[branch], aggregate['source']
            hp, bp = m['hm'] >= source['hm'] + .5, m['base_iou'] >= source['base_iou'] - .3
            gates[branch] = dict(hm_delta_pp=m['hm'] - source['hm'], base_delta_pp=m['base_iou'] - source['base_iou'],
                                 hm_pass=hp, base_pass=bp, overall_pass=hp and bp)
        gates['primary_candidate'] = dict(branch='linear', overall_pass=gates['linear']['overall_pass'])
        strongest = max(('linear', 'random_linear'), key=lambda b: aggregate[b]['hm'])
        diff = aggregate['random_relu']['hm'] - aggregate[strongest]['hm']
        gates['random_relu_extra'] = dict(strongest_linear_branch=strongest, strongest_linear_hm=aggregate[strongest]['hm'],
                                          hm_delta_pp=diff, extra_pass=diff >= .3,
                                          overall_and_extra_pass=gates['random_relu']['overall_pass'] and diff >= .3)
        cmp.compare(gates, run['gates'], key + '.gates')
        need(saved_summary['aggregate'][key] == run['aggregate'] and saved_summary['gates'][key] == run['gates'],
             key + ' 评价摘要')
        results[seed] = dict(aggregate=aggregate, per_scene=per_scene, loo=loo, gates=gates, transitions=transitions,
                             coverage=run['target_present'])
    means = {b: {k: sum(results[s]['aggregate'][b][k] for s in SEEDS) / len(SEEDS)
                 if all(results[s]['aggregate'][b][k] is not None for s in SEEDS) else None for k in METRICS}
             for b in BRANCHES}
    cmp.compare(means, ev['mean_across_inference_rng_seeds'], 'RNG 均值')
    cmp.compare(means, saved_summary['mean_across_inference_rng_seeds'], '摘要 RNG 均值')
    return ev, scenes, results, means, pred_stats, cmp


def recheck_stages(stages):
    identity = stages['evaluation']['identity']
    for key, stage in stages.items():
        for name, digest in stage['seal']['files'].items():
            bind(member(stage['path'], name), digest)
        bind(member(stage['path'], stage['seal_name']), stage['expected'])
        if key != 'evaluation':
            digest = identity[key + '_summary_sha256'] if key in ('support', 'selection') else identity['prediction_summary_sha256'][key]
            bind(member(stage['path'], 'summary.json'), digest)
        else:
            summary = load(member(stage['path'], 'summary.json'))
            need(summary == stage['summary'], '评价 summary 在审计期间改变')


def fmt(value, digits=6):
    return '无' if value is None else ('%.*f' % (digits, value))


def passed(value):
    return '通过' if value else '未通过'


def make_report(regis, stages, meta, ev, scenes, result, means, predictions, cmp):
    lines = []
    add = lines.append
    add('# 第{}支持注册已保存结果复算与实验报告'.format(regis))
    add('')
    add('## 一、范围与口径')
    add('')
    add('主候选为 raw linear（存储分支 `linear`）；`random_linear` 和 `random_relu` 为预定控制。'
        '不依据查询结果更换主候选。本报告只读取已下载封存数据，不读取原始查询 GT、加载模型、拟合或执行前向。')
    add('每个 RNG 先累加 312 个扫描的 57×57 混淆矩阵，再对固定 12 Base/45 Novel 类算宏 IoU 与 HM；'
        'union=0 按 0 计。留一扫描仅减去该扫描的矩阵，不是留一整个物理房间，也不是重训练。')
    add('该验证集合已有历史开发曝光，不是盲测；本注册对应一份训练好的双教师学生及一套支持，'
        '两个 RNG 只表示推理随机性，不是两个独立训练种子。未验证五注册整体、未曝光测试或跨数据集泛化。')
    add('')
    add('## 二、支持与选择')
    add('')
    counts = meta['counts']; manifest = meta['manifest']; rc = meta['room_counts']
    add('封存 manifest 记录授权支持 {:,} 个唯一点、{} 个训练扫描、{} 个物理房间；Base {:,} 点、Novel {:,} 点；'
        '各类覆盖 {}–{} 个物理房间。原记录 {:,} 次采样出现，去重 {:,} 次。支持与验证物理房间交集为空是封存元数据记载，'
        '本次未重新检查原始数据。'.format(meta['support_nodes'], meta['support_scenes'], meta['support_rooms'],
            sum(counts[str(i)] for i in range(BASE)), sum(counts[str(i)] for i in range(BASE, CLASSES)),
            min(rc.values()), max(rc.values()), manifest['occurrence_count'], manifest['duplicate_occurrences_removed']))
    add('源学生已见训练支持，支持 OOF 隔离的是新增适配部分，不是源编码器未见样本的无偏评估。'
        '以下选择和 NLL 为原封存记录，本次不重新拟合或重新选择。')
    add('')
    add('| 分支 | λ_rel | 温度 T | α | 基线 OOF NLL | 选中 OOF NLL |')
    add('|---|---:|---:|---:|---:|---:|')
    for b in VARIANTS:
        v = meta['selection']['variants'][b]
        add('| {} | {} | {} | {} | {:.9f} | {:.9f} |'.format(b, v['lambda_rel'], v['temperature'], v['alpha'],
                                                               v['baseline_nll'], v['selected_nll']))
    add('')
    add('## 三、累计指标与预定门')
    add('')
    add('指标为百分数，差值为百分点（pp），点准确率在有效评价点上计算。源门逐 RNG 要求 HM ≥ source +0.5 pp 且 Base ≥ source −0.3 pp。')
    add('')
    add('| 推理 RNG | 分支 | Base | Novel | HM | mIoU | 点准确率 | ΔBase 对源 | ΔHM 对源 | 净正确点对源 | 源门 |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for seed in SEEDS:
        a = result[seed]['aggregate']; src = a['source']
        for b in BRANCHES:
            m = a[b]
            gate = passed(result[seed]['gates'][b]['overall_pass']) if b in VARIANTS else '不适用'
            add('| {} | {} | {} | {} | {} | {} | {} | {:+.6f} | {:+.6f} | {:+,} | {} |'.format(
                seed, b, fmt(m['base_iou']), fmt(m['novel_iou']), fmt(m['hm']), fmt(m['mean_iou']), fmt(m['accuracy']),
                m['base_iou'] - src['base_iou'], m['hm'] - src['hm'], m['correct_points'] - src['correct_points'], gate))
    add('')
    for seed in SEEDS:
        g = result[seed]['gates']['random_relu_extra']
        cov = result[seed]['coverage']
        add('- RNG {}：原始点 {:,}，有效点 {:,}，忽略点 {:,}；目标类别覆盖 Base {}/12、Novel {}/45。'.format(
            seed, cov['total_points'], cov['evaluated_points'], cov['ignored_points'], cov['base_present_count'], cov['novel_present_count']))
        add('- RNG {}：ReLU 相对最强线性分支 {} 的 HM 为 {:+.6f} pp，附加 ≥ +0.3 pp 门{}；'
            '源门与附加门同时{}。'.format(seed, g['strongest_linear_branch'], g['hm_delta_pp'], passed(g['extra_pass']),
                                       passed(g['overall_and_extra_pass'])))
    add('')
    add('| 两 RNG 算术均值 | Base | Novel | HM | mIoU | 点准确率 | ΔHM 对源 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for b in BRANCHES:
        m = means[b]
        add('| {} | {} | {} | {} | {} | {} | {:+.6f} |'.format(b, fmt(m['base_iou']), fmt(m['novel_iou']),
            fmt(m['hm']), fmt(m['mean_iou']), fmt(m['accuracy']), m['hm'] - means['source']['hm']))
    add('均值仅为两个 RNG 各自指标的算术均值，不替代逐 RNG 判门，也不是合并两个混淆矩阵后重算。')
    add('')
    add('## 四、点级变化')
    add('')
    add('纠正和损伤只引用原评价封存的逐点配对 transition，逐扫描求和已与累计记录核对；'
        '净正确数另由混淆矩阵对角线之差核验。不能由两份边际混淆矩阵分别恢复纠正或损伤。')
    add('')
    add('| RNG | 分支 | 对照 | 有效点改变 | 纠正 | 损伤 | 净正确变化 | 全部点改变 |')
    add('|---|---|---|---:|---:|---:|---:|---:|')
    for seed in SEEDS:
        for b, _, ref in COMPARISONS:
            t = result[seed]['transitions'][(b, ref)]
            add('| {} | {} | {} | {:,} | {:,} | {:,} | {:+,} | {:,} |'.format(
                seed, b, ref, t['changed'], t['corrected'], t['damaged'], t['net_corrected'], t['changed_all_points']))
    add('')
    add('## 五、核验与真实成本')
    add('')
    add('五个外部预期 seal SHA 为信任根，实际逐成员核验：{}，合计 {:,} 个；四个前置阶段 summary 的 SHA 由评价 seal 绑定。'
        '评价 summary 本身不在封存成员中，已核对其 seal 回链以及与已封存 results_summary 的完整内容。'.format(
            '、'.join('{} {}/{}'.format(k, stages[k]['count'], stages[k]['count'])
                     for k in ('support', 'selection', str(SEEDS[0]), str(SEEDS[1]), 'evaluation')),
            sum(s['count'] for s in stages.values())))
    add('累计、逐扫描、逐类、留一扫描和 RNG 均值与封存统计的浮点最大绝对差 {:.17g}，容差 {}；整数及类别轴精确比较。'.format(cmp.max_error, TOL))
    add('共 {} 份扫描预测的 source/zero 全部已保存标签逐点相同；{} 个已保存样本点的五分支 argmax 与标签一致，'
        'source/zero 样本概率字节一致；invalid 特征计数合计 {}。'.format(predictions['scans'], predictions['sample_points'], predictions['invalid']))
    add('完整查询概率未保存；checks 中的完整概率摘要只核对格式与记录间一致性，不能据此重建全概率或独立复核其逐元素值。'
        '本次没有独立读取 GT 或模型状态；为逐成员 SHA 核验，models.npz 仅按原始文件字节哈希，不加载、解析或执行模型。')
    c = meta['costs']; ss = stages['support']['summary']; sel = stages['selection']['summary']; ec = c['evaluation']
    add('- 支持建库：原 summary 墙钟 {:.6f} 秒，源 fragment 前向 {:,} 次，拟合 0。'.format(
        ss['elapsed_seconds'], ss['source_forward_fragment_calls']))
    add('- 支持选择：原 summary 墙钟 {:.6f} 秒，OOF 岭解 {:,} 次，终解 {} 次，共闭式解 {:,} 次；温度拟合 {} 次。'.format(
        sel['elapsed_seconds'], c['selection']['oof_ridge_solve_count'], c['selection']['final_model_count'],
        c['selection']['closed_form_solve_count'], c['selection']['temperature_fit_count']))
    for seed in SEEDS:
        s = stages[str(seed)]['summary']
        add('- RNG {} 联合查询：原 summary 墙钟 {:.6f} 秒，源 fragment 前向 {:,} 次；查询拟合和源参数更新记录均为 0。'.format(
            seed, s['elapsed_seconds'], s['source_forward_fragment_calls']))
    add('- 后置 CPU 评价：原 summary 墙钟 {:.6f} 秒，评价前向 {} 次、评价拟合 {} 次；原评价读取了查询标签。'.format(
        stages['evaluation']['summary']['elapsed_seconds'], ec['evaluation_model_forward_count'], ec['evaluation_fit_count']))
    add('以上是原阶段记录，并非本次报告计算耗时；五分支共享源提取的联合墙钟不能相减冒充独立单臂成本。')
    add('')
    add('## 六、逐扫描与留一扫描')
    add('')
    add('每格依次为 Base / Novel / HM / 有效点准确率（%），固定类别宏平均；留一扫描是累计矩阵减该扫描。')
    for seed in SEEDS:
        for kind, title in (('per_scene', '逐扫描'), ('loo', '留一扫描')):
            add('')
            add('### RNG {}：{}'.format(seed, title))
            add('')
            add('| 扫描 | source B/N/H/准确率 | zero B/N/H/准确率 | raw linear B/N/H/准确率 | random linear B/N/H/准确率 | random ReLU B/N/H/准确率 |')
            add('|---|---:|---:|---:|---:|---:|')
            for scene in scenes:
                row = result[seed][kind][scene]
                entries = [' / '.join(fmt(row[b][k], 4) for k in ('base_iou', 'novel_iou', 'hm', 'accuracy')) for b in BRANCHES]
                add('| {} | {} |'.format(scene, ' | '.join(entries)))
    add('')
    add('## 七、逐类累计')
    add('')
    add('每类 IoU 由所有扫描累计混淆矩阵计算；主候选净正确数是对角线之差，不是纠正数。')
    for seed in SEEDS:
        a = result[seed]['aggregate']; source, main = a['source'], a['linear']
        add('')
        add('### RNG {}'.format(seed))
        add('')
        add('| 类别 | 组 | 有效目标点 | source IoU | zero IoU | raw linear IoU | random linear IoU | random ReLU IoU | 主候选 ΔIoU | 主候选净正确数 |')
        add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for i, name in enumerate(ev['class_names']):
            add('| {}（{}） | {} | {:,} | {} | {:+.4f} | {:+,} |'.format(
                CLASS_ZH[i], name, 'Base' if i < BASE else 'Novel', source['target'][i],
                ' | '.join(fmt(a[b]['iou'][i], 4) for b in BRANCHES),
                main['iou'][i] - source['iou'][i], main['intersection'][i] - source['intersection'][i]))
    add('')
    add('## 八、封存索引')
    add('')
    for key in ('support', 'selection', str(SEEDS[0]), str(SEEDS[1]), 'evaluation'):
        add('- {}：`{}`，实际核验 {} 个成员。'.format(key, stages[key]['expected'], stages[key]['count']))
    return '\n'.join(lines) + '\n'


def parser():
    ap = argparse.ArgumentParser(description='从本地封存结果复算注册 3/4/5 并生成中文报告；不访问 GT 或加载模型。')
    ap.add_argument('--regis', required=True, type=int, choices=(3, 4, 5))
    for name in ('support', 'selection', 'seed06', 'seed07', 'evaluation'):
        ap.add_argument('--' + name + '-dir', required=True, help='该阶段本地 artifacts 目录')
        ap.add_argument('--' + name + '-seal-sha256', required=True, help='外部提供的预期 seal SHA-256')
    ap.add_argument('--out-dir', required=True, help='必须不存在的新输出目录，其父目录须存在')
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    stages, out = audit_stages(args)
    meta = verify_metadata(stages, args.regis)
    ev, scenes, result, means, predictions, cmp = audit_confusion(stages, args.regis, meta)
    recheck_stages(stages)
    report = make_report(args.regis, stages, meta, ev, scenes, result, means, predictions, cmp)
    audit = dict(regis=args.regis, seals={k: s['expected'] for k, s in stages.items()},
                 verified_members={k: s['count'] for k, s in stages.items()},
                 total_verified_members=sum(s['count'] for s in stages.values()),
                 scene_prediction_checks=predictions['scans'], sample_points=predictions['sample_points'],
                 invalid_feature_count=predictions['invalid'], max_absolute_float_error=cmp.max_error,
                 float_comparisons=cmp.float_comparisons, tolerance=TOL,
                 per_rng={str(seed): dict(metrics={b: {k: result[seed]['aggregate'][b][k] for k in METRICS}
                                                   for b in BRANCHES}, gates=result[seed]['gates']) for seed in SEEDS},
                 mean_across_inference_rng_seeds=means)
    out.mkdir(exist_ok=False)
    present_report(report, out)
    with (out / 'saved_audit.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status='completed', report=str(out / '中文实验报告.md'), audit=str(out / 'saved_audit.json'),
                          verified_members=audit['verified_members'], total_verified_members=audit['total_verified_members'],
                          max_absolute_float_error=cmp.max_error), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as error:
        print('保存复算失败: {}: {}'.format(type(error).__name__, error), file=sys.stderr)
        raise SystemExit(1)
