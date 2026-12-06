#!/usr/bin/env python3
"""Generate the research report from existing sealed sparse-graph results."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    evaluation = read(root / "evaluate_attempt1/evaluation.json")
    cost = read(root / "scene_attempt1/cost.json")
    prediction = read(root / "scene_attempt1/summary.json")
    candidate = "source__l2_t10"
    metrics = evaluation["aggregate"][candidate]["metrics"]
    comparison = evaluation["aggregate"][candidate]["comparisons"]
    room_delta = {
        name: record["branches"][candidate]["comparisons"]["versus_source"]["delta_pp"]["hm"]
        for name, record in evaluation["per_scene"].items()
    }
    build = sum(item["graph_build_seconds"] for item in cost["scenes"])
    pool = sum(item["unary_costs"][0]["node_pool_seconds"] for item in cost["scenes"])
    branch_cost = [
        next(branch for branch in item["unary_costs"][0]["branches"] if branch["branch"] == candidate)
        for item in cost["scenes"]
    ]
    propagate = sum(item["propagate_seconds"] for item in branch_cost)
    lift = sum(item["lift_seconds"] for item in branch_cost)
    parts = build + pool + propagate + lift
    lines = [
        "# 十二开发场景：成熟空间稀疏邻域概率校正执行报告",
        "",
        "2026-11-07。结果来自已经完成并封存的12场景、15分支预测和独立57类评价。",
        "",
        "原模型加邻域校正出现小幅开发收益：HM从43.881890提高到44.177816（+0.295926pp），新类IoU提高0.343882pp，基类下降0.114442pp。当前保留原模型直接校正，不叠加已验证有损的CE适配。该结果尚未满足正式双源种子的稳定涨点目标。",
        "",
        "## 实验含义与评价边界",
        "",
        "冻结源点云模型，复用同一次前向的256维特征、57类概率、原始坐标和原点编号。按0.05m体素构图，在全房间0.3m范围取最近6个邻居，按特征相似度赋权；借鉴LAME/LaplacianShot的固定概率锚定更新，最终保留原点概率差异。没有重新训练，没有查询真值参与建图或推理。",
        "",
        "本实验比较原概率、两份已封存半强度CE概率，每组无图及强度1/2、迭代1/10次，共15支。所有参数在首次预测前固定，全部预测封存后独立读取目标标签。三个无图分支须逐点重现上一轮对应预测。",
        "",
        "12个场景为开发子集，有历史验证暴露；不是盲测，也不是完整312场景。共2025352个原点、1735662个有效57类目标，52/57类有目标。先累加57×57混淆矩阵再算指标；无union类按原实现记0，不删缺失类。42/43是CE外挂特征种子，共享源推理种子20261106，不是正式双源种子。",
        "",
        "## 全部十五分支",
        "",
        "数值单位为百分比，增量单位为百分点。基础概率表示不使用图校正的对应unary。",
        "",
        "| 基础概率 | 图强度 | 迭代数 | Base IoU | Novel IoU | HM | 相对原模型ΔHM | 相对本基础概率ΔHM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for branch, record in evaluation["aggregate"].items():
        unary, suffix = branch.split("__")
        title = {"source": "原模型", "CE42_half": "CE半强度42", "CE43_half": "CE半强度43"}[unary]
        strength, steps = ("—", "—") if suffix == "no_graph" else (suffix.split("_")[0][1:], suffix.split("_")[1][1:])
        m = record["metrics"]
        d = record["comparisons"]
        lines.append(
            f"| {title} | {strength} | {steps} | {m['base_iou']:.4f} | {m['novel_iou']:.4f} | {m['hm']:.4f} | "
            f"{d['versus_source']['delta_pp']['hm']:+.4f} | {d['versus_unary_no_graph']['delta_pp']['hm']:+.4f} |"
        )
    transition = comparison["versus_source"]["transition"]
    lines += [
        "",
        "原模型强度2、10次迭代是本有限开发比较的最佳HM候选。它比同强度一跳额外提高0.180983pp，说明本配置多步确有增量；两份CE加同图后的HM为43.907697和43.491778，均低于直接校正原模型的44.177816。不能将图对有损CE的修复当作CE本身有价值。",
        "",
        "## 稳定性与具体代价",
        "",
        f"逐房间HM有{sum(v > 0 for v in room_delta.values())}/12上升，其余下降。此处仅用于诊断，不用逐房间指标平均替换主累计混淆矩阵口径。",
        "",
        "| 场景 | 相对原模型ΔHM |",
        "|---|---:|",
    ]
    lines += [f"| {name} | {value:+.6f} |" for name, value in room_delta.items()]
    lines += [
        "",
        "逐次去掉任一房间后重算累计混淆矩阵，12次HM增量均正，范围+0.053845至+0.419957pp，说明收益不由单个房间完全决定。这是事后稳定性诊断，不是额外独立验证。",
        "",
        f"共改变{transition['changed']}个有效目标点，纠正{transition['corrected']}点，改错{transition['damaged']}点，净正确点{transition['net_corrected']}；点准确率下降0.079624pp。HM上涨与净正确点下降可以同时发生，因为类别平均IoU与点数加权准确率的权重不同。应据此继续核查稀有类收益与边界损伤，不能宣称普遍纠错成功。",
        "",
        "57类中25类IoU上升、22类下降，其余不变。主要上升类包括散热器+8.04、纸巾分配器+4.27、画框/图片+3.01；主要下降类包括枕头−5.26、键盘−2.78、文件柜−2.24。以上是当前开发结果的误差诊断，不据此按类设计依赖真值的输出或挑选验证房间。",
        "",
        "## 真实费用",
        "",
        f"全部15支预测耗时{prediction['elapsed_seconds']:.6f}秒，独立CPU评价{evaluation['elapsed_seconds']:.6f}秒，拟合次数0。CPU4负责图构造/传播，GPU7仅计算已有CE读出。",
        "",
        f"从本轮分项实际计时汇总，保留的原模型强度2/10次管线：12场景建图{build:.6f}秒、节点概率池化{pool:.6f}秒、传播{propagate:.6f}秒、原点回投{lift:.6f}秒，共{parts:.6f}秒，平均{parts / len(room_delta):.6f}秒/场景。",
        "",
        "上述分项未含源模型前向、冷启动、缓存读写、完整部署保存和正式端到端峰值内存，不能作为单管线完整benchmark。已有12场景源特征/概率缓存提取实测146.363664秒、2576259648字节，不能计作零成本。15分支实验总成本也不能充当部署单分支成本。",
        "",
        "## 决定与下一步",
        "",
        "保留原模型＋固定空间稀疏图（强度2、迭代10次）作为实用候选；保留无图与同图一跳作为对照。原CE状态和代码作为资产保存，本阶段不继续叠加。",
        "",
        "下一轮先在未参与本轮选择的更多物理房间，按不使用标签/预测的清单规则验证这条固定管线，不通过效果挑房间，不事后改参数；随后再决定是否进入完整312场景、正式双源推理种子与端到端费用验证。0.30pp开发增量不足以宣布正式研究目标完成。",
        "",
        "## 复现产物",
        "",
        "- 协议：../../成熟邻域校正_固定空间稀疏图实验协议_20261107.md。",
        f"- 预测封存：`{evaluation['prediction_seal_sha256']}`。",
        "- 评价：evaluate_attempt1/evaluation.json、confusion.npz、evaluation_seal.json。",
        "- 费用和图检查：scene_attempt1/cost.json、checks_*.json；大图和源query缓存保留服务器。",
        "- 保存结果的独立复核另记，不将工程核验当作科学成功。",
        "",
    ]
    output = root / "十二开发场景邻域校正执行报告.md"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    print(json.dumps({"report": str(output), "candidate": candidate, "hm": metrics["hm"], "graph_parts_seconds": parts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
