#!/usr/bin/env python3
"""Audit the new support selection once and cite an identical sealed old control."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT_SHA = '2dfa19aa30e3097c87392c613c1ac6ab6c62b2c2c424241f127130c49d35ccee'
NEW_SELECT = '88b2d146b1fbf822f54d1722d4c0a3bd70d216d7c05b66c343e62f17964e0e60'
OLD_SELECT = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
EVALUATIONS = {
    'dev12': ('3b0b3c3c674103d3dfb3999401329b7d3f793bac1b956b915281045aac27f78c',
              'b3ac293c7f748b186a2efd319357d770f2af41eaa971124c87e316f2e13e9900',
              '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'),
    'dev24': ('878a2611e2eb87a26e4df1f8e2cb6c05fb0bc611a6712110bc73bb5708e754f5',
              '239a021ac4a41375ba559cb633e6a39bdd3eca38b2e0c7757506ab82749141cc',
              'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683')}


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bound_json(path, expected):
    need(path.is_file() and not path.is_symlink() and sha(path) == expected, 'external SHA mismatch: '+str(path))
    value = read(path)
    need(sha(path) == expected, 'file changed while reading')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--old-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root, old, out = args.root.resolve(), args.old_root.resolve(), args.out_dir.resolve()
    need(not out.exists() and out.parent == root, 'fresh direct-child report directory required')
    script = HERE/'make_report.py'
    need(sha(script) == REPORT_SHA, 'reviewed selection auditor changed')
    spec = importlib.util.spec_from_file_location('_support_hm_saved_report', str(script))
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    need(sha(script) == REPORT_SHA, 'selection auditor changed while loading')
    directory, new_seal = report.audit_seal(root, 'select', NEW_SELECT)
    selected, cost = report.audit_selection(directory, new_seal)
    winner = report.tuple_of(selected['winner'])
    need(winner == dict(variant='l2',lambda_rel=.01,temperature=.06341495690692206,alpha=.4), 'unexpected fixed HM winner')
    old_dir = old/'select_attempt1_fetch1/artifacts'
    old_seal = bound_json(old_dir/'selection_seal.json', OLD_SELECT)
    need(old_seal['files'] == new_seal['inputs']['old_selection_files']
         and old_seal['inputs'] == new_seal['inputs']['old_selection_inputs'], 'old producer linkage')
    old_selected = bound_json(old_dir/'selection.json',old_seal['files']['selection.json'])
    need(report.tuple_of(old_selected['variants']['l2'],'l2') == winner
         and old_selected['variants'] == selected['variants'], 'old local L2 deployment differs')
    old_models_path, new_models_path = old_dir/'models.npz', directory/'models.npz'
    need(sha(old_models_path) == old_seal['files']['models.npz'], 'old model member changed')
    copied = []
    with np.load(old_models_path,allow_pickle=False) as left, np.load(new_models_path,allow_pickle=False) as right:
        need(set(right.files) == set(left.files) | {'hm_'+key for key in ('B','mean','fitted','lambda_abs','residual')}, 'model inventory differs')
        for key in left.files:
            a,b=left[key],right[key]
            need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(), 'copied model differs: '+key)
            copied.append(key)
        for key in ('B','mean','fitted','lambda_abs','residual'):
            a,b=left['l2_'+key],right['hm_'+key]
            need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(), 'HM model differs from old L2: '+key)
    need(sha(old_models_path)==old_seal['files']['models.npz'] and sha(new_models_path)==new_seal['files']['models.npz'], 'models changed')
    results={}
    old_member_reads={}
    metric_keys=('base_iou','novel_iou','hm','accuracy')
    for stage,(expected,prediction,cache) in EVALUATIONS.items():
        base=old/('evaluate'+stage[3:]+'_attempt1_fetch1')/'artifacts'
        seal=bound_json(base/'evaluation_seal.json',expected)
        need(seal['stage']=='feature_preprocess_'+stage and seal['selection_seal_sha256']==OLD_SELECT
             and seal['prediction_seal_sha256']==prediction, 'old evaluation linkage')
        evaluation=bound_json(base/'evaluation.json',seal['files']['evaluation.json'])
        identity=bound_json(base/'input_identity.json',seal['files']['input_identity.json'])
        need(identity['selection_seal_sha256']==OLD_SELECT and identity['prediction_seal_sha256']==prediction
             and identity['cache_seal_sha256']==cache and identity['prediction_inputs']['selection_seal']==OLD_SELECT
             and identity['prediction_inputs']['cache_seal']==cache
             and all(identity['prediction_inputs'][k]==v for k,v in old_seal['inputs'].items())
             and evaluation['selection']==old_selected, 'old evaluation source or tuple identity')
        aggregate=evaluation['aggregate']
        rows={name:{key:aggregate[branch]['metrics'][key] for key in metric_keys}
              for name,branch in (('source','source'),('raw','original_linear'),('nll_selected','support_selected'),('hm_selected','l2_linear'))}
        deltas={reference:{key:rows['hm_selected'][key]-rows[reference][key] for key in metric_keys}
                for reference in ('source','raw','nll_selected')}
        results[stage]=dict(metrics=rows,delta_pp=deltas,evaluation_seal_sha256=expected,
                            prediction_seal_sha256=prediction,cache_seal_sha256=cache)
        old_member_reads[stage]=dict(evaluation_json_sha256=seal['files']['evaluation.json'],
                                    input_identity_sha256=seal['files']['input_identity.json'],
                                    historical_audit_not_repeated=True)
    gate=all(results[stage]['delta_pp']['raw']['hm']>0 for stage in results) and max(results[stage]['delta_pp']['raw']['hm'] for stage in results)>=.1
    audit=dict(schema_version=1,new_selection_seal_sha256=NEW_SELECT,new_sealed_member_count=6,new_member_sha256_passed=True,
               new_support_candidate_recomputation_passed=True,old_selection_seal_sha256=OLD_SELECT,
               reused_old_branch='l2_linear',winner=winner,copied_model_keys=copied,
               model_array_bytes_equal=True,old_evaluation_member_reads=old_member_reads,results=results,
               extension_gate_passed=gate,new_query_predictions_executed=False,new_query_gt_read=False,
               new_model_fit_count=selected['fit_count'],new_temperature_fit_count=0,new_oof_fit_count=0,
               full_probability_independently_rechecked=False)
    lines=['# 支持IoU-HM选择消融：既有控制复用核验','',
           '真实支持选择已完成；37候选支持CM/HM与NLL已保存复算。赢家与既有L2控制的完整部署元组相同，全部旧模型数组及新HM模型与旧L2逐字节一致。',
           '本轮没有重新执行查询预测或读取查询GT，以下直接引用外部seal绑定的旧独立评价；旧136成员保存审计未重复。','',
           '|范围|源HM|raw HM|原NLL选择HM|HM选择=L2 HM|对raw额外HM|',
           '|---|---:|---:|---:|---:|---:|']
    for stage,item in results.items():
        values=item['metrics']
        lines.append('|{}|{:.6f}|{:.6f}|{:.6f}|{:.6f}|{:+.6f}|'.format(stage,values['source']['hm'],values['raw']['hm'],values['nll_selected']['hm'],values['hm_selected']['hm'],item['delta_pp']['raw']['hm']))
    lines+=['','HM支持赢家：L2，lambda_rel0.01、T0.06341495690692206、alpha0.4；支持HM从{:.6f}到{:.6f}，提高{:.6f}个百分点，不能代替完整场景收益。'.format(selected['source_metrics']['hm'],selected['selected_metrics']['hm'],selected['improvement_hm']),
            '新选择worker{:.6f}秒，新增OOF/温度/最终拟合均0，复用旧L2模型；历史提取与原拟合成本非零。'.format(read(directory/'summary.json')['elapsed_seconds']),
            '两开发范围未同时胜raw，且最大额外增量不足0.1pp，固定选择规则消融停止扩大，不启动完整验证、不改平手或指标权重救门。' if not gate else '达到事前开发门，后续完整验证须另立固定协议。',
            '验证范围已有历史曝光；源编码器已见支持，同OOF标签拟合温度再选HM仍有选择偏差，稀疏支持HM不代表完整房间分布。',
            'duplicate_of字段仅比较source/raw/原NLL三个输出控制，因此为null；本核验另确认它与旧L2单独控制重复。不得将“不是三个输出控制之一”误写成此前从未评价。','']
    raw=('\n'.join(lines)).encode('utf-8')
    need(len(raw)<240000,'report exceeds preview bound')
    out.mkdir(exist_ok=False)
    with (out/'report.md').open('xb') as stream: stream.write(raw)
    with (out/'reuse_audit.json').open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(audit,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(report=str(out/'report.md'),new_sealed_member_count=6,extension_gate_passed=gate,
                          delta_hm_pp_vs_raw={stage:item['delta_pp']['raw']['hm'] for stage,item in results.items()},
                          new_query_predictions_executed=False),ensure_ascii=False))


if __name__=='__main__':
    main()
