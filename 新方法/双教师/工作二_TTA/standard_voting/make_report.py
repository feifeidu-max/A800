#!/usr/bin/env python3
"""Summarize fixed voting predictions only after the independent evaluation."""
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
    cache = read(root / 'cache_attempt2/summary.json')
    vote = read(root / 'vote_attempt1/summary.json')
    seal = read(root / 'cache_attempt2/cache_seal.json')
    labels = dict(source='原始0°', repeat0='第二次0°', rotate90='单90°',
                  two0_vote='两次0°等权投票', rotate_vote='0°＋90°等权投票')
    lines = ['# 标准双视图概率投票：十二开发场景执行报告', '',
             '2026-11-07。固定原12个开发房间，无查询标签进入源前向或概率融合；所有五支预测封存后再独立评价。该组已有结果暴露，不称盲测、完整312场景或正式双源种子结果。', '',
             '| 方案 | Base IoU | Novel IoU | HM | 相对原始0° ΔHM |',
             '|---|---:|---:|---:|---:|']
    for branch in evaluation['branches']:
        record = evaluation['aggregate'][branch]
        metrics = record['metrics']
        lines.append(f"| {labels[branch]} | {metrics['base_iou']:.6f} | {metrics['novel_iou']:.6f} | {metrics['hm']:.6f} | {record['comparisons']['vs_source']['delta_pp']['hm']:+.6f} |")
    candidate = evaluation['aggregate']['rotate_vote']
    delta = candidate['comparisons']['vs_source']['delta_pp']
    control = evaluation['aggregate']['two0_vote']['metrics']
    additional = {key: candidate['metrics'][key] - control[key] for key in ('base_iou', 'novel_iou', 'hm')}
    lines += ['', f"0°＋90°投票相对原始0°：Base {delta['base_iou']:+.6f}pp，Novel {delta['novel_iou']:+.6f}pp，HM {delta['hm']:+.6f}pp；相对两次0°投票的HM增量为{additional['hm']:+.6f}pp。", '',
              '## 固定方法与对照', '',
              '第一0°来自已封存source_seed20261106的同pass源概率；新增第二0°和90°均用source_seed20261107，逐场景分别重置并恢复RNG。官方旋转同步变换坐标与法向、颜色不变，原点index/inverse恢复。每view独立完成softmax片段聚合与行归一，再以float64计算0.5*(p0+p_view)，不混feature、不按置信度改权重、不叠图或支持适配。', '',
              '原始0°完整argmax须逐点等旧val源分支。两种投票部署均需两次前向，但旋转后fragment数量/时间不同，不未经计时声称完全同费；本实验消融累计是3份源观测。所有角度、seed、权重和五支在首次新view前向前固定，没有根据查询真值删支或选参。', '',
              '## 房间稳定性与纠损', '',
              '| 场景 | 旋转投票相对源 ΔHM | 相对两次0° ΔHM | 净正确点 |',
              '|---|---:|---:|---:|']
    positive = 0
    for scene, record in evaluation['per_scene'].items():
        value = record['branches']['rotate_vote']
        source_delta = value['comparisons']['vs_source']['delta_pp']['hm']
        local_control = record['branches']['two0_vote']['metrics']['hm']
        control_delta = value['metrics']['hm'] - local_control
        net = value['comparisons']['vs_source']['transition']['net_corrected']
        positive += source_delta > 0
        lines.append(f'| {scene} | {source_delta:+.6f} | {control_delta:+.6f} | {net:+d} |')
    transition = candidate['comparisons']['vs_source']['transition']
    lines += ['', f"旋转投票在{positive}/12个房间HM上涨；有效点纠正{transition['corrected']}、改错{transition['damaged']}、净正确点{transition['net_corrected']:+d}。主指标先累计57×57混淆矩阵后计算，不以单房间均值代替；union0类按固定0计入。", '',
              '## 实测费用与产物', '',
              f"新增两视图源缓存墙钟{cache['elapsed_seconds']:.6f}秒，CPU投票墙钟{vote['elapsed_seconds']:.6f}秒，独立评价{evaluation['elapsed_seconds']:.6f}秒；新增拟合0。原始第一视图此前提取146.363664秒，不能计作零源成本。", '',
              '| 新增view | 提取墙钟合计（秒） | fragment合计 |',
              '|---|---:|---:|']
    total_forward = 0.
    for view in ('repeat0', 'rotate90'):
        records = [read(root / 'cache_attempt2' / row['commit_path'])['views'][view] for row in seal['scene_records']]
        wall = sum(value['wall_seconds'] for value in records)
        fragments = sum(value['extractor_timings']['fragments'] for value in records)
        total_forward += wall
        lines.append(f'| {labels[view]} | {wall:.6f} | {fragments} |')
    lines += ['', '上述费用含不同范围的源提取/保存和验证，不是单条冷启动端到端部署benchmark。两view完整概率保留服务器，投票pred/sample/checks与评价文件已封存；大缓存不为审计全部下载。完整费用需有效管线固定后按同机器/同步/冷启动单管线实测。', '',
              '## 结论边界', '',
              '结合旋转投票相对原模型和同计算两0°控制的增量决定后续；若无稳定收益，保留真实失败并针对具体问题选择成熟边界保持模块。即使开发有收益也不能据此宣布正式成功，正式双源推理seed、完整场景、公平对照和端到端费用仍待验收。', '',
              '协议：../../标准双视图概率投票_固定开发协议_20261107.md。评价详见evaluate_attempt1，投票与成本见vote_attempt1，新源观测身份与分view费用见cache_attempt2。', '']
    target = root / '十二开发场景双视图投票执行报告.md'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(report=str(target), versus_source=delta, versus_two0=additional), ensure_ascii=False))


if __name__ == '__main__':
    main()
