#!/usr/bin/env python3
"""Summarize five externally bound, previously audited evaluations without re-auditing members."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

SEEDS = (20261106, 20261107)
BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
VARIANTS = ('raw', 'l2', 'cl2')
BRANCH_BY_VARIANT = dict(raw='original_linear', l2='l2_linear', cl2='cl2_linear')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
DISPLAY = ('base_iou', 'novel_iou', 'hm', 'accuracy')
EVAL_FILES = {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}
HEX = re.compile(r'[0-9a-f]{64}\Z')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, expected):
    need(isinstance(expected, str) and HEX.fullmatch(expected) is not None
         and path.is_file() and not path.is_symlink() and sha(path) == expected,
         'missing file or SHA mismatch: ' + str(path))


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    with path.open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid number: ' + value)))


def metric_values(value):
    need(isinstance(value, dict) and all(k in value for k in METRICS), 'metric keys')
    result = {}
    for key in METRICS:
        x = value[key]
        need(type(x) in (int, float) and math.isfinite(x), 'nonfinite or missing metric: ' + key)
        result[key] = float(x)
    return result


def equal_numbers(actual, saved, where):
    need(isinstance(actual, dict) and isinstance(saved, dict) and set(actual) == set(saved), where + ': keys')
    for key in actual:
        a, b = actual[key], saved[key]
        need(type(a) in (int, float) and type(b) in (int, float) and math.isfinite(a) and math.isfinite(b)
             and abs(a - b) <= 1e-9, where + ': ' + key)


def metric_delta(values, reference):
    return {key: values[key] - reference[key] for key in METRICS}


def mean_metric(records):
    need(records, 'empty metric sample')
    return {key: sum(item[key] for item in records) / len(records) for key in METRICS}


def pair_counts(values):
    return dict(positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values),
                zero=sum(x == 0 for x in values))


def selected_branch(selection):
    need(isinstance(selection, dict) and isinstance(selection.get('winner'), dict)
         and isinstance(selection.get('variants'), dict) and set(selection['variants']) == set(VARIANTS), 'selection identity')
    winner = selection['winner']
    need(set(winner) == {'variant', 'lambda_rel', 'temperature', 'alpha', 'nll'}
         and type(winner['alpha']) in (int, float) and winner['alpha'] in (0, .05, .1, .2, .4)
         and type(winner['nll']) in (int, float) and math.isfinite(winner['nll']), 'selection winner')
    if winner['alpha'] == 0:
        need(winner['variant'] is None and winner['lambda_rel'] is None and winner['temperature'] is None, 'source winner')
        return 'source'
    v = winner['variant']
    need(v in VARIANTS and winner['lambda_rel'] in (.01, .1, 1.) and type(winner['temperature']) in (int, float)
         and math.isfinite(winner['temperature']) and winner['temperature'] > 0
         and all(winner[k] == selection['variants'][v][k] for k in ('alpha', 'lambda_rel', 'temperature')), 'variant winner')
    return BRANCH_BY_VARIANT[v]


def history_check(audit, regis, seal, seal_sha):
    expected_counts = ({'smoke': 6, 'full_seed20261106': 939, 'full_seed20261107': 939, 'evaluate': 5}
                       if regis == 1 else
                       {'select': 6, 'smoke': 6, 'full_seed20261106': 939, 'full_seed20261107': 939, 'evaluate': 5})
    need(audit.get('schema_version') == 1 and audit.get('sealed_member_count') == sum(expected_counts.values())
         and audit.get('members_by_stage') == expected_counts and audit.get('member_sha256_passed') is True
         and (regis == 1 or audit.get('regis') == regis), 'historical saved audit inventory')
    difference = audit.get('metrics_max_abs_diff')
    need(type(difference) in (int, float) and math.isfinite(difference) and difference == 0,
         'historical saved audit metric difference must be zero')
    ext = audit.get('external_seal_sha256')
    need(isinstance(ext, dict) and set(ext) == set(expected_counts)
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in ext.values())
         and ext['evaluate'] == seal_sha
         and ext['full_seed20261106'] == seal.get('first_prediction_seal_sha256')
         and ext['full_seed20261107'] == seal.get('second_prediction_seal_sha256')
         and (regis == 1 or ext['select'] == seal.get('selection_seal_sha256')), 'historical audit seal bindings')


def load_evaluation(regis, directory, audit_path, expected):
    seal_path = directory / 'evaluation_seal.json'
    need(not directory.is_symlink() and not audit_path.is_symlink(), 'symlink input')
    bind(seal_path, expected)
    seal = read(seal_path)
    stage = 'feature_preprocess_full_inference_rng2' if regis == 1 else 'feature_preprocess_registered_rng2'
    files = seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and (regis == 1 or seal.get('regis') == regis) and isinstance(files, dict) and set(files) == EVAL_FILES
         and all(isinstance(v, str) and HEX.fullmatch(v) for v in files.values()), 'evaluation seal inventory')
    # Only these two members are rehashed. The other three are sealed indices, not re-audited inputs.
    for name in ('evaluation.json', 'results_summary.json'):
        bind(directory / name, files[name])
    evaluation, summary = (read(directory / x) for x in ('evaluation.json', 'results_summary.json'))
    need(evaluation.get('schema_version') == 1 and evaluation.get('status') == 'completed'
         and evaluation.get('stage') == stage and summary.get('status') == 'completed' and summary.get('stage') == stage
         and (regis == 1 or (evaluation.get('regis') == regis and summary.get('regis') == regis))
         and evaluation.get('branches') == list(BRANCHES) and evaluation.get('inference_rng_seeds') == list(SEEDS)
         and evaluation.get('source_train') == 'regis' + str(regis)
         and evaluation.get('training_model_count') == 1 and evaluation.get('support_registration_count') == 1
         and evaluation.get('historical_validation_exposure') is True and evaluation.get('blind') is False
         and evaluation.get('auto_select_branch') is False and evaluation.get('full_probability_saved') is False
         and evaluation.get('predictions_fully_sealed_before_target_read') is True, 'evaluation identity')
    selection = evaluation.get('selection'); selected = selected_branch(selection)
    by_seed = evaluation.get('by_seed')
    need(isinstance(by_seed, dict) and set(by_seed) == set(map(str, SEEDS))
         and set(summary.get('by_seed', {})) == set(map(str, SEEDS)), 'seed inventory')
    seed_metrics = {}
    for seed in SEEDS:
        key = str(seed); aggregate = by_seed[key]['aggregate']
        need(set(aggregate) == set(BRANCHES) and summary['by_seed'][key]['aggregate'] == aggregate, 'aggregate summary')
        values = {branch: metric_values(aggregate[branch]['metrics']) for branch in BRANCHES}
        for branch in BRANCHES:
            item = aggregate[branch]
            need(set(item['comparisons']) == {'vs_source', 'vs_original_linear'}, 'comparison inventory')
            for name, ref in (('vs_source', 'source'), ('vs_original_linear', 'original_linear')):
                comp = item['comparisons'][name]
                need(comp['reference_branch'] == ref, 'comparison reference')
                equal_numbers(metric_delta(values[branch], values[ref]), comp['delta_pp'], key + branch + name)
            equal_numbers(metric_delta(values[branch], values['original_linear']), item['delta_pp_vs_original_linear'], key + branch + ' raw')
        equal_numbers(values['zero_update'], values['source'], 'source zero')
        equal_numbers(values['support_selected'], values[selected], 'support selected')
        seed_metrics[key] = values
    reg_mean = {branch: mean_metric([seed_metrics[str(seed)][branch] for seed in SEEDS]) for branch in BRANCHES}
    need(set(evaluation['mean_metrics']) == set(summary['mean_metrics']) == set(BRANCHES), 'mean inventory')
    for branch in BRANCHES:
        equal_numbers(reg_mean[branch], evaluation['mean_metrics'][branch], 'seed mean ' + branch)
        equal_numbers(reg_mean[branch], summary['mean_metrics'][branch], 'summary seed mean ' + branch)
        for name, ref in (('mean_delta_pp_vs_source', 'source'), ('mean_delta_pp_vs_raw', 'original_linear')):
            expected_delta = metric_delta(reg_mean[branch], reg_mean[ref])
            equal_numbers(expected_delta, evaluation[name][branch], name)
            equal_numbers(expected_delta, summary[name][branch], 'summary ' + name)
    need(audit_path.is_file() and not audit_path.is_symlink(), 'historical saved audit missing')
    audit_sha = sha(audit_path); audit = read(audit_path)
    history_check(audit, regis, seal, expected)
    bind(audit_path, audit_sha)
    for name in ('evaluation.json', 'results_summary.json'):
        bind(directory / name, files[name])
    bind(seal_path, expected)
    return dict(regis=regis, selected_branch=selected, selection=selection['winner'],
                by_seed=seed_metrics, mean_metrics=reg_mean), dict(
        regis=regis, evaluation_seal_sha256=expected, evaluation_seal_path=str(seal_path),
        evaluation_json_sha256=files['evaluation.json'], results_summary_sha256=files['results_summary.json'],
        rehashed_evaluation_members=['evaluation.json', 'results_summary.json'],
        indexed_only_members={k: files[k] for k in sorted(EVAL_FILES - {'evaluation.json', 'results_summary.json'})},
        saved_audit_path=str(audit_path), saved_audit_observed_sha256=audit_sha,
        saved_audit_is_external_trust_root=False, historical_sealed_member_count=audit['sealed_member_count'],
        historical_metrics_max_abs_diff=audit['metrics_max_abs_diff'])


def summarize(records):
    need(len(records) == 5 and [x['regis'] for x in records] == [1, 2, 3, 4, 5], 'registration order')
    means = {branch: mean_metric([r['mean_metrics'][branch] for r in records]) for branch in BRANCHES}
    pair = {}
    for branch in BRANCHES:
        pair[branch] = {}
        for name, ref in (('vs_source', 'source'), ('vs_raw', 'original_linear')):
            per_reg = [r['mean_metrics'][branch]['hm'] - r['mean_metrics'][ref]['hm'] for r in records]
            per_seed = [r['by_seed'][str(seed)][branch]['hm'] - r['by_seed'][str(seed)][ref]['hm']
                        for r in records for seed in SEEDS]
            pair[branch][name] = dict(registration_mean=pair_counts(per_reg), inference_pairs=pair_counts(per_seed))
    return dict(schema_version=1, registration_order=[1, 2, 3, 4, 5], inference_rng_seeds=list(SEEDS),
                average_order='within_registration_equal_rng_then_equal_registration', registrations=records,
                five_registration_mean=means, pair_hm_counts=pair,
                selection_policy='support_selected_per_registration_without_query_reselection',
                historical_validation_exposure=True, blind_test=False,
                training_model_count=5, inference_rng_per_model=2, independent_training_count=5,
                full_probability_independently_rechecked=False)


def report(data):
    means = data['five_registration_mean']
    labels = ((0, 'source'), (1, 'zero_update'), (2, 'raw'), (3, 'l2'), (4, 'cl2'), (5, 'selected'))
    def row(prefix, name, x, source, raw):
        return '| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} | {:+.6f} |'.format(
            prefix, name, x['base_iou'], x['novel_iou'], x['hm'], x['accuracy'], x['hm']-source['hm'], x['hm']-raw['hm'])
    lines = ['# 五注册固定特征预处理汇总', '',
             '五注册各先对两个推理 RNG 的累计混淆矩阵指标等权平均，再对五注册等权平均；单位为百分点。',
             '| 注册/RNG | 分支 | Base | Novel | HM | Acc | ΔHM 对源 | ΔHM 对 raw |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for record in data['registrations']:
        for seed in SEEDS:
            values = record['by_seed'][str(seed)]
            for i, label in labels:
                lines.append(row('R{} / {}'.format(record['regis'], seed), label, values[BRANCHES[i]], values['source'], values['original_linear']))
        values = record['mean_metrics']
        for i, label in labels:
            lines.append(row('R{} / 均值'.format(record['regis']), label, values[BRANCHES[i]], values['source'], values['original_linear']))
    for i, label in labels:
        lines.append(row('五注册均值', label, means[BRANCHES[i]], means['source'], means['original_linear']))
    lines += ['', '## 完整指标增量', '按 ΔBase / ΔNovel / ΔHM / ΔAcc 的顺序，单位为百分点。',
              '| 注册/RNG | 分支 | 对 source | 对 raw |', '|---|---|---|---|']
    def fmt(a, b):
        return ' / '.join('{:+.6f}'.format(a[k]-b[k]) for k in DISPLAY)
    for record in data['registrations']:
        for key in (str(SEEDS[0]), str(SEEDS[1]), 'mean'):
            values = record['mean_metrics'] if key == 'mean' else record['by_seed'][key]
            for i, label in labels:
                x = values[BRANCHES[i]]
                lines.append('| R{} / {} | {} | {} | {} |'.format(record['regis'], key, label,
                    fmt(x, values['source']), fmt(x, values['original_linear'])))
    for i, label in labels:
        x = means[BRANCHES[i]]
        lines.append('| 五注册均值 | {} | {} | {} |'.format(label, fmt(x, means['source']), fmt(x, means['original_linear'])))
    lines += ['', '## 固定选择与配对方向', '| 注册 | 支持集赢家分支 | λ_rel | 温度 | α |', '|---:|---|---:|---:|---:|']
    for r in data['registrations']:
        w = r['selection']
        lines.append('| {} | {} | {} | {} | {} |'.format(r['regis'], r['selected_branch'], w['lambda_rel'], w['temperature'], w['alpha']))
    lines += ['', '| 分支 | 对照 | 五注册均值正/负/零 | 十个推理配对正/负/零 |', '|---|---|---|---|']
    for _, label in labels:
        branch = {'raw':'original_linear', 'l2':'l2_linear', 'cl2':'cl2_linear', 'selected':'support_selected'}.get(label, label)
        for name in ('vs_source', 'vs_raw'):
            c = data['pair_hm_counts'][branch][name]
            a, b = c['registration_mean'], c['inference_pairs']
            lines.append('| {} | {} | {}/{}/{} | {}/{}/{} |'.format(label, name, a['positive'], a['negative'], a['zero'], b['positive'], b['negative'], b['zero']))
    for ref in ('source', 'original_linear'):
        change = means['support_selected']['hm'] - means[ref]['hm']
        direction = '提高' if change > 0 else '下降' if change < 0 else '持平'
        lines.append('五注册 selected 相对 {} 的平均 HM {}，差值 {:+.6f} 百分点。'.format(ref, direction, change))
    lines += ['', '## 证据与边界',
              '每注册 source/zero/raw/l2/cl2 是固定分支，selected 使用该注册的支持集选择；未按查询表现挑最大值，也未混入旧随机分支。',
              '五个评价 seal 以外部 SHA 核验，各只复核 evaluation.json 和 results_summary.json；其余三个评价成员仅索引，不重新哈希。此前 1889/1895 成员复算及其 saved_audit.json 为历史佐证，后者未单独封存，并非独立信任根。',
              '五注册对应五个训练模型，每个模型的两个 RNG 是推理重复，不是十次独立训练；验证集已有开发曝光，不是盲测。',
              '不读取查询 GT、不加载模型、不前向或拟合；不重新检查预测、混淆矩阵或全量概率。GPU7 旧独立费用八点失配仍为失败，两次诊断未复现不证明历史根因，也不补齐费用。']
    return ('\n'.join(lines) + '\n').encode('utf-8')


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-root', type=Path, required=True)
    parser.add_argument('--registered-root', type=Path, required=True)
    parser.add_argument('--seals-json', type=Path, required=True,
                        help='JSON object with reg1, reg2, reg3, reg4, reg5 external evaluation seal SHA-256 values')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    first, registered, seals_path, out = (p.resolve() for p in
        (args.first_root, args.registered_root, args.seals_json, args.out_dir))
    need(not out.exists() and not overlaps(out, seals_path), 'fresh output path')
    targets = [(1, first / 'evaluate_attempt1_fetch1' / 'artifacts', first / 'saved_audit_attempt1' / 'saved_audit.json')]
    targets.extend((r, registered / ('regis{}_evaluate_attempt1_fetch1'.format(r)) / 'artifacts',
                    registered / ('regis{}_saved_audit_attempt1'.format(r)) / 'saved_audit.json') for r in (2, 3, 4, 5))
    for _, directory, audit in targets:
        need(not overlaps(out, directory.parent) and not overlaps(out, audit.parent), 'output overlaps input archive')
    seals = read(seals_path)
    need(isinstance(seals, dict) and set(seals) == {'reg1','reg2','reg3','reg4','reg5'}
         and all(isinstance(value, str) and HEX.fullmatch(value) for value in seals.values()), 'five external evaluation seal SHAs required')
    loaded = [load_evaluation(r, directory, audit, seals['reg' + str(r)]) for r, directory, audit in targets]
    data = summarize([item[0] for item in loaded])
    sources = dict(schema_version=1, evaluations=[item[1] for item in loaded],
                   external_seal_sha256=seals, evaluation_seals_and_two_json_members_verified=True,
                   other_evaluation_members_rehashed=False, historical_saved_audits_are_unsealed=True,
                   query_gt_read=False, model_loaded=False, forward_executed=False, refit_performed=False)
    text = report(data)
    need(text.startswith(b'# ') and text.endswith(b'\n') and len(text) < 240000, 'report size')
    for item in sources['evaluations']:
        directory = Path(item['evaluation_seal_path']).parent
        bind(directory / 'evaluation_seal.json', item['evaluation_seal_sha256'])
        bind(directory / 'evaluation.json', item['evaluation_json_sha256'])
        bind(directory / 'results_summary.json', item['results_summary_sha256'])
        bind(Path(item['saved_audit_path']), item['saved_audit_observed_sha256'])
    out.mkdir(parents=True, exist_ok=False)
    for name, obj in (('summary.json', data), ('source_index.json', sources)):
        with (out / name).open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
    with (out / 'report.md').open('xb') as stream:
        stream.write(text)
    print(json.dumps(dict(report=str(out / 'report.md'), summary=str(out / 'summary.json'),
                          source_index=str(out / 'source_index.json'), report_bytes=len(text)), ensure_ascii=False))


if __name__ == '__main__':
    main()
