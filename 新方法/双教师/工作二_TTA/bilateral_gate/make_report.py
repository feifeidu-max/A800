#!/usr/bin/env python3
"""Write a descriptive RGB-gate report from sealed predictions and evaluation."""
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
    evaluation = read(root / 'evaluate_attempt1/evaluation.json')
    prediction = read(root / 'scene_attempt1/summary.json')
    cost = read(root / 'scene_attempt1/cost.json')
    labels = dict(source='原模型', ungated_l2_t10='原空间特征图', rgb_gate_l2_t10='固定RGB门控图')
    lines = ['# RGB双边门：十二开发场景单候选执行报告', '',
             '2026-11-07。固定σRGB=0.1、强度2、10次更新，在原有封存空间图上乘颜色相似门且不再行归一。全部预测封存后独立读取目标标签，三个分支完整报告。', '',
             '| 方案 | Base IoU | Novel IoU | HM | 相对源ΔHM |',
             '|---|---:|---:|---:|---:|']
    for branch, record in evaluation['aggregate'].items():
        metrics = record['metrics']
        lines.append(f"| {labels[branch]} | {metrics['base_iou']:.6f} | {metrics['novel_iou']:.6f} | {metrics['hm']:.6f} | {record['comparisons']['vs_source']['delta_pp']['hm']:+.6f} |")
    candidate = evaluation['aggregate']['rgb_gate_l2_t10']
    delta = candidate['comparisons']['vs_source']['delta_pp']
    incremental = candidate['comparisons']['vs_ungated']['delta_pp']
    lines += ['', f"门控相对原模型HM{delta['hm']:+.6f}pp、Base{delta['base_iou']:+.6f}pp、Novel{delta['novel_iou']:+.6f}pp；相对未门控图HM{incremental['hm']:+.6f}pp、Base{incremental['base_iou']:+.6f}pp。", '',
              '## 固定方法与数据边界', '',
              '复用source_seed20261106的原12场景源概率与0.05m体素/radius0.3/k6空间特征图。原点RGB已预检为uint8 0..255，除255后按旧体素等权均值计算颜色；边权为旧W乘exp(−RGB差平方/(2×0.1²))，不再归一，减少的质量仅削弱成对消息。节点unary/原点概率锚定/强度2/10次均与原图一致。不新建空间图、不做源前向或拟合、不叠加CE或多视图投票。', '',
              '原模型和未门控分支重算后须逐点等于旧15支封存预测中的0/4号分支。三个分支同原点轴，57类/12base固定映射，先累计混淆矩阵再计算IoU/HM，无union类按0。颜色门仅是DenseCRF双边核启发的稀疏点云迁移，σ0.1为事先固定假设，非原文默认或完整CRF复现。', '',
              '本组12场景已有多轮开发暴露，不称盲测或正式双源种子结果。query GT仅封存后评价，不进入图、颜色门、权重或任何拟合；未按真值调整σ、角度、强度、步数或逐场景输出。', '',
              '## 逐房间与纠损', '',
              '| 场景 | 门控相对源ΔHM | 相对原图ΔHM | 净正确点 |',
              '|---|---:|---:|---:|']
    positive = 0
    for scene, record in evaluation['per_scene'].items():
        comparisons = record['branches']['rgb_gate_l2_t10']['comparisons']
        d = comparisons['vs_source']['delta_pp']['hm']
        positive += d > 0
        lines.append(f"| {scene} | {d:+.6f} | {comparisons['vs_ungated']['delta_pp']['hm']:+.6f} | {comparisons['vs_source']['transition']['net_corrected']:+d} |")
    t = candidate['comparisons']['vs_source']['transition']
    lines += ['', f"门控在{positive}/12房间HM上升；有效点纠正{t['corrected']}、改错{t['damaged']}、净正确点{t['net_corrected']:+d}，点准确率变化{delta['accuracy']:+.6f}pp。逐房间仅诊断，不以房间指标平均替换累计主指标。", '',
              '## 成本与下一步边界', '',
              f"本轮三支预测{prediction['elapsed_seconds']:.6f}秒，独立评价{evaluation['elapsed_seconds']:.6f}秒，全部使用CPU4，新增源前向与拟合均0。原源缓存提取146.363664秒、原图构造27.517354秒属于既有成本，不能当零部署费用；本轮测的是缓存/图/颜色读取、门控、传播、回投和保存，不是完整冷启动端到端benchmark。", '',
              '原图与query大数组保留远端；新输出保存全部三支argmax、固定前16点原概率/两支消息和回投结果、门控图指纹及行质量统计。完整门控图和真实源前向没有因复用而获得新的验证保证。', '',
              '研究决定以真实Base/Novel/HM、稳定性和费用为依据，不根据完成运行、单测或保存复核宣称成功。若有效，固定管线再在披露历史的扩展房间验证；若无效，保留本次单候选结果及可复用模块，按具体错误选择下一机制，不无目的扫描σ。正式双源种子、完整场景及公平同资源对照仍待完成。', '',
              '协议：../../RGB双边门_固定单候选开发协议_20261107.md。详细评价见evaluate_attempt1，预测/费用/检查见scene_attempt1，原始RGB预检见rgb_inspection.json。', '']
    target = root / '十二开发场景RGB门控执行报告.md'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(report=str(target), versus_source=delta, versus_ungated=incremental), ensure_ascii=False))


if __name__ == '__main__':
    main()
