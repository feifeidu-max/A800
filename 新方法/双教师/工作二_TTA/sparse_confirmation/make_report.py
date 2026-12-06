#!/usr/bin/env python3
"""Write a descriptive confirmation report after independent evaluation."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    evaluation = read(root / 'evaluate_attempt1/evaluation.json')
    cache = read(root / 'cache_attempt1/run.json')
    prediction = read(root / 'scene_attempt1/summary.json')
    cost = read(root / 'scene_attempt1/cost.json')
    branches = evaluation['branches']
    candidate = 'source__l2_t10'
    rooms = evaluation['per_scene']
    positive = sum(row['branches'][candidate]['comparisons']['versus_source']['delta_pp']['hm'] > 0
                   for row in rooms.values())
    delta = evaluation['aggregate'][candidate]['comparisons']['versus_source']['delta_pp']
    transition = evaluation['aggregate'][candidate]['comparisons']['versus_source']['transition']
    lines = [
        '# 固定邻域校正：额外二十四房间确认执行报告', '',
        '2026-11-07。候选由前12个开发房间的有限比较确定，本组24个不同物理房间未参与本轮参数选择。官方验证集有历史暴露，本报告不称盲测或正式双源结果。', '',
        f"固定十步校正相对原模型：HM {delta['hm']:+.6f}pp、Base {delta['base_iou']:+.6f}pp、Novel {delta['novel_iou']:+.6f}pp。全三支结果如下。", '',
        '| 方案 | Base IoU | Novel IoU | HM | 相对源ΔHM |',
        '|---|---:|---:|---:|---:|',
    ]
    names = {'source': '原模型', 'source__l2_t1': '强度2、一跳校正', 'source__l2_t10': '强度2、十步校正'}
    for branch in branches:
        row = evaluation['aggregate'][branch]
        metrics = row['metrics']
        lines.append(f"| {names[branch]} | {metrics['base_iou']:.6f} | {metrics['novel_iou']:.6f} | {metrics['hm']:.6f} | {row['comparisons']['versus_source']['delta_pp']['hm']:+.6f} |")
    incremental = evaluation['aggregate'][candidate]['comparisons']['versus_one_hop_same_lambda']['delta_pp']['hm']
    lines += [
        '', f'十步相对同图同强度一跳的HM增量为{incremental:+.6f}pp。所有分支和24个场景完整报告，没有按效果删支、换参数或筛选房间。', '',
        '## 数据与方法', '',
        '按官方场景名排序取前24个不同物理房间，排除191个支持房间、7个锁定房间和原12个选择房间；不使用标签或预测选房。固定源推理种子20261106，模型及推理配方保持原样；原输出与图分支共享同一前向缓存。无图argmax逐点核对原概率。', '',
        '图为0.05m体素、全房间0.3m内最近6邻居、特征RBF和行归一，固定强度2、1/10次锚定概率更新。不拟合支持模块，不读查询真值或真实类比例建图；最终消息回投原点，保留原点概率差异。全部24场景预测封存后再独立读取57类目标评价，先累计混淆矩阵再算Base/Novel/HM，无union类按0计入。', '',
        '## 房间与纠损诊断', '',
        f'十步校正逐房间HM有{positive}/24上涨。以下单房间增量只用于稳定性诊断，不以房间指标均值替换累计混淆矩阵的主指标。', '',
        '| 场景 | ΔBase | ΔNovel | ΔHM | 净正确点 |',
        '|---|---:|---:|---:|---:|',
    ]
    for scene, record in rooms.items():
        row = record['branches'][candidate]['comparisons']['versus_source']
        d = row['delta_pp']
        lines.append(f"| {scene} | {d['base_iou']:+.6f} | {d['novel_iou']:+.6f} | {d['hm']:+.6f} | {row['transition']['net_corrected']:+d} |")
    lines += [
        '', f"有效目标点改变{transition['changed']}，纠正{transition['corrected']}、改错{transition['damaged']}、净正确点{transition['net_corrected']:+d}；点准确率变化{delta['accuracy']:+.6f}pp。", '',
        '## 实测成本', '',
        f"源缓存24场景提取{cache['elapsed_seconds']:.6f}秒，4376611原点，5567073000字节留服务器。三支图预测{prediction['elapsed_seconds']:.6f}秒，独立评价{evaluation['elapsed_seconds']:.6f}秒，新增拟合次数0。源缓存用GPU7，图和评价用CPU4。", '',
    ]
    totals = {}
    for key in ('query_read_and_initial_sha_seconds', 'geometry_pool_seconds', 'graph_build_seconds',
                'node_probability_pool_seconds', 'prediction_save_seconds'):
        totals[key] = sum(row[key] for row in cost['scenes'])
    totals.update({key: sum(row[candidate][key] for row in cost['scenes'])
                   for key in ('propagate_seconds', 'lift_seconds')})
    labels = {'query_read_and_initial_sha_seconds': '读取缓存及读前指纹', 'geometry_pool_seconds': '几何/特征体素池化',
              'graph_build_seconds': '空间稀疏建图', 'node_probability_pool_seconds': '节点概率池化',
              'prediction_save_seconds': '三支预测保存', 'propagate_seconds': '十步传播', 'lift_seconds': '十步原点回投'}
    lines += ['| 分项 | 24场景秒数 |', '|---|---:|']
    lines += [f'| {labels[key]} | {value:.6f} |' for key, value in totals.items()]
    lines += [
        '', '图只保存指纹、规模检查及固定前16点的原概率/消息/输出样本，没有保存完整图或节点特征；源query保留服务器。分项与多分支验证成本不能充当单管线冷启动端到端benchmark，正式完整费用仍待测。', '',
        '## 后续决定边界', '',
        '此结果须与前12场景选择结果分开看。正式目标保持每个正式源推理种子HM≥+0.5pp、Base≥−0.3pp及合法同资源对照要求。即使本组小幅上涨，也不能据单源、少量场景或工程完成宣布目标达成。主控结合真实结果决定是否进入完整基准，或根据具体失败条件开展新的有限成熟模块实验。', '',
        '协议：../../固定邻域候选_额外二十四房间确认协议_20261107.md。详细评价与混淆矩阵见evaluate_attempt1；预测、成本与检查见scene_attempt1；源缓存回执见cache_attempt1。', '',
    ]
    path = root / '二十四房间确认执行报告.md'
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(report=str(path), delta_pp=delta, rooms_improved=positive), ensure_ascii=False))


if __name__ == '__main__':
    main()
