#!/usr/bin/env python3
"""Report the fixed RGB gate on the exposed 24-room development expansion."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    evaluation = read(root / 'evaluate_expand_attempt1/evaluation.json')
    prediction = read(root / 'expand_attempt1/summary.json')
    cost = read(root / 'expand_attempt1/cost.json')
    labels = dict(source='原模型', ungated_l2_t10='原空间特征图', rgb_gate_l2_t10='固定RGB门控图')
    candidate = evaluation['aggregate']['rgb_gate_l2_t10']
    delta = candidate['comparisons']['vs_source']['delta_pp']
    incremental = candidate['comparisons']['vs_ungated']['delta_pp']
    lines = ['# 固定RGB双边门：二十四房间开发扩展报告', '',
             '2026-11-07。σRGB=0.1、强度2、10次更新与先前12场景一致，没有在本组调参。本24房间已有原图实验结果暴露，明确是固定参数开发扩展，不称新盲测、完整312场景或正式双源验证。', '',
             '| 方案 | Base IoU | Novel IoU | HM | 相对源ΔHM |',
             '|---|---:|---:|---:|---:|']
    for branch, record in evaluation['aggregate'].items():
        metrics = record['metrics']
        lines.append(f"| {labels[branch]} | {metrics['base_iou']:.6f} | {metrics['novel_iou']:.6f} | {metrics['hm']:.6f} | {record['comparisons']['vs_source']['delta_pp']['hm']:+.6f} |")
    lines += ['', f"RGB门相对源：Base{delta['base_iou']:+.6f}pp、Novel{delta['novel_iou']:+.6f}pp、HM{delta['hm']:+.6f}pp；相对原图HM{incremental['hm']:+.6f}pp、Base{incremental['base_iou']:+.6f}pp。", '',
              '## 固定数据与方法', '',
              '源推理种子20261106，复用原24场景同pass原点坐标/特征/概率缓存。此前没有保存完整空间图，按原冻结算子重建0.05m体素/radius0.3/k6/特征RBF行归一图，再计算未门控对照。source和未门控argmax必须逐点等于旧24场景封存三支中的0/2号。所有原点完整保留。', '',
              'RGB原值按计划SHA读入，0..255除255后按原体素等权均值，旧W乘exp(−颜色差平方/(2×0.1²))且不再行归一，减少成对消息强度。qnode与原点锚定、λ2/T10不变；不新增训练、源前向、测试增强或法向门，不按查询标签改参数。完整24×3预测封存后独立GT评价，沿57类/12base、累计混淆矩阵与union0记0的指标口径。', '',
              '## 房间与纠损', '',
              '| 场景 | RGB门相对源ΔHM | 相对原图ΔHM | 净正确点 |',
              '|---|---:|---:|---:|']
    positive = 0
    for scene, record in evaluation['per_scene'].items():
        comparisons = record['branches']['rgb_gate_l2_t10']['comparisons']
        d = comparisons['vs_source']['delta_pp']['hm']
        positive += d > 0
        lines.append(f"| {scene} | {d:+.6f} | {comparisons['vs_ungated']['delta_pp']['hm']:+.6f} | {comparisons['vs_source']['transition']['net_corrected']:+d} |")
    t = candidate['comparisons']['vs_source']['transition']
    lines += ['', f"逐房间{positive}/24个HM上升；有效点纠正{t['corrected']}、改错{t['damaged']}、净正确点{t['net_corrected']:+d}，准确率变化{delta['accuracy']:+.6f}pp。主指标仍是累计混淆矩阵口径，不用房间平均代替。", '',
              '## 真实费用与边界', '',
              f"本组三支预测{prediction['elapsed_seconds']:.6f}秒、独立评价{evaluation['elapsed_seconds']:.6f}秒，CPU4，无GPU/源模型前向或新增拟合。原24源缓存提取329.798586秒、5567073000字节另计。图本次重新构建，费用不能计为读取缓存图。", '',
              '| 分项 | 24场景秒数 |', '|---|---:|---:|']
    labels_cost = dict(read_seconds='读取源缓存和旧预测', color_read_seconds='读取原色',
                       geometry_pool_seconds='几何/特征体素池化', graph_build_seconds='空间图重建',
                       gating_seconds='RGB池化与边权门控', pool_seconds='节点概率池化',
                       gated_propagate_seconds='门控图十步传播', gated_lift_seconds='门控原点回投', save_seconds='保存预测与证据')
    for key, label in labels_cost.items():
        lines.append(f"| {label} | {sum(row[key] for row in cost['scenes']):.6f} |")
    lines += ['', '图只保存指纹、行质量统计和前16原点的概率/消息/孤立标志；源大query仍留远端。上述多分支费用与已有源提取不能替代单管线冷启动端到端实测。', '',
              '研究决定由本组真实Base/Novel/HM、相对未门控增量与损伤决定。即使损伤减少，也不能据运行完成或微小开发涨点宣布正式成功；最终仍需固定有效管线后的双源种子、完整场景、公平同资源对照和端到端费用。', '',
              '协议：../../RGB双边门_固定参数二十四房间扩展协议_20261107.md；详见expand_attempt1和evaluate_expand_attempt1的封存结果。', '']
    target = root / '二十四房间RGB门控扩展报告.md'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(report=str(target), versus_source=delta, versus_ungated=incremental), ensure_ascii=False))


if __name__ == '__main__':
    main()
