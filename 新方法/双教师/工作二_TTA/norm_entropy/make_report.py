#!/usr/bin/env python3
"""Recompute the frozen development report from local JSON/NPZ artifacts only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "实验记录" / "20261107_norm_entropy"
PRED = RECORD / "full_attempt1"
EVAL = RECORD / "evaluate_attempt1"
JOBS = RECORD / "jobs_full1"
PROTOCOL = ROOT / "单步归一化熵适配_固定工程与开发协议_20261107.md"
MANIFEST = ROOT / "norm_entropy" / "code_manifest.json"
REPORT = RECORD / "十二开发场景归一化适配执行报告.md"
BRANCHES = ["source", "zero_update", "norm_entropy"]
ZH = [
    "冰箱", "书桌", "窗帘", "书架", "床", "桌子", "窗户", "柜子", "门", "椅子", "地板", "墙",
    "垃圾桶", "天花板", "门框", "物体", "架子", "水槽", "画", "背包", "沙发", "箱子", "枕头", "暖气片",
    "镜子", "白板", "灯", "马桶", "书", "显示器", "毛巾", "电视", "衣服", "咖啡桌", "办公椅", "床头柜",
    "包", "抽屉柜", "卫生纸", "回收桶", "厨房橱柜", "浴缸", "电话", "植物", "凳子", "键盘", "鞋", "夹克",
    "浴帘", "扶手椅", "微波炉", "电脑主机", "浴室洗手台柜", "厨房台面", "淋浴墙", "擦手纸分配器", "文件柜",
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, message, tol=1e-9):
    require(abs(float(actual) - float(expected)) <= tol, f"{message}: {actual} != {expected}")


def check_members(directory, seal, expected_count):
    members = seal["files"]
    require(len(members) == expected_count, f"unexpected {directory.name} seal size")
    for name, digest in members.items():
        require(Path(name).name == name, f"invalid member path: {name}")
        require(sha(directory / name) == digest, f"hash mismatch: {directory / name}")


def metrics(cm):
    diagonal = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = target + predicted - diagonal
    iou = np.divide(100 * diagonal, union, out=np.zeros_like(diagonal), where=union != 0)
    base = float(iou[:12].mean())
    novel = float(iou[12:].mean())
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    return {"iou": iou, "target": target, "predicted": predicted, "union": union,
            "intersection": diagonal, "base_iou": base, "novel_iou": novel, "hm": hm,
            "mean_iou": float(iou.mean()),
            "accuracy": 100 * float(diagonal.sum()) / float(cm.sum()) if cm.sum() else 0.0}


def check_metrics(cm, recorded, label):
    actual = metrics(cm)
    for key in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
        check_close(actual[key], recorded[key], label + " " + key)
    for key in ("iou", "target", "union", "intersection"):
        require(np.allclose(actual[key], recorded[key], rtol=0, atol=1e-9), label + " " + key)
    require(int(cm.sum()) == recorded["evaluated_points"], label + " evaluated points")
    require(int(np.trace(cm)) == recorded["correct_points"], label + " correct points")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the authorized report")
    args = parser.parse_args()

    pseal = load(PRED / "prediction_seal.json")
    eseal = load(EVAL / "evaluation_seal.json")
    result = load(EVAL / "evaluation.json")
    pred_summary = load(PRED / "summary.json")
    eval_summary = load(EVAL / "summary.json")
    cost = load(PRED / "cost.json")
    manifest = load(MANIFEST)
    job = load(JOBS / "full_attempt1.json")
    launch = load(JOBS / "full_attempt1.launch.json")
    check_members(PRED, pseal, 51)
    check_members(EVAL, eseal, 2)
    pseal_sha = sha(PRED / "prediction_seal.json")
    eseal_sha = sha(EVAL / "evaluation_seal.json")
    require(pseal_sha == eseal["prediction_seal_sha256"] == pred_summary["prediction_seal_sha256"]
            == eval_summary["prediction_seal_sha256"] == result["prediction_seal_sha256"], "prediction seal linkage")
    require(eseal_sha == eval_summary["evaluation_seal_sha256"], "evaluation seal linkage")
    require(sha(PRED / "summary.json") == eseal["prediction_summary_sha256"]
            == result["prediction_summary_sha256"], "prediction summary linkage")
    require(sha(PROTOCOL) == manifest["protocol_sha256"] == pseal["inputs"]["protocol"], "protocol linkage")
    require(sha(MANIFEST) == launch["manifest_sha256"], "manifest linkage")
    require(pseal["inputs"] == eseal["prediction_inputs"] == result["prediction_inputs"], "input identity")
    require(pseal["inputs"]["worker"] == manifest["worker_sha256"]
            and pseal["inputs"]["operators"] == manifest["operators_sha256"], "manifest input linkage")
    require(pseal["status"] == eseal["status"] == "sealed", "seal status")
    require(pred_summary["completed"] and eval_summary["completed"] and job["returncode"] == 0,
            "completion status")
    require(not pred_summary["query_labels_read"] and not pseal["query_labels_read"]
            and eval_summary["query_labels_read"] and result["labels_used_only_for_evaluation"]
            and result["predictions_fully_sealed_before_target_read"], "evaluation boundary")
    require(not result["formal_eligible"] and result["historical_validation_exposure"], "development scope")
    require(result["branches"] == BRANCHES and pseal["branches"] == BRANCHES, "branch order")
    require(result["zero_union_policy"] == "zero_iou_in_all_class_macro", "zero union policy")
    require(len(result["class_names"]) == len(ZH) == 57, "class count")

    with np.load(EVAL / "confusion.npz", allow_pickle=False) as z:
        scene_cm = z["scene_confusion"]
        total_cm = z["confusion"]
        scenes = z["scenes"].tolist()
        branches = z["branches"].tolist()
    require(scene_cm.shape == (12, 3, 57, 57) and total_cm.shape == (3, 57, 57), "matrix shape")
    require(branches == BRANCHES and scenes == result["scenes"], "matrix branch/scene order")
    require(np.issubdtype(scene_cm.dtype, np.integer) and np.all(scene_cm >= 0), "matrix values")
    require(np.array_equal(scene_cm.sum(axis=0), total_cm), "scene sum vs aggregate matrix")
    require(np.array_equal(total_cm[0], total_cm[1]), "source/zero aggregate matrix")
    require(np.array_equal(scene_cm[:, 0], scene_cm[:, 1]), "source/zero scene matrices")
    require(np.array_equal(scene_cm.sum(axis=3)[:, 0], scene_cm.sum(axis=3)[:, 2]), "target counts across branches")
    overall = [check_metrics(total_cm[i], result["aggregate"][branch]["metrics"], "aggregate " + branch)
               for i, branch in enumerate(BRANCHES)]

    require([row["scene"] for row in pseal["scene_predictions"]] == scenes, "sealed scene order")
    checks = []
    all_changed = 0
    all_points = 0
    for i, entry in enumerate(pseal["scene_predictions"]):
        scene = entry["scene"]
        for kind, name in entry["paths"].items():
            require(pseal["files"][name] == entry["sha256"][kind], scene + " seal member linkage")
        with np.load(PRED / entry["paths"]["prediction"], allow_pickle=False) as z:
            pred = z["pred"]
            ids = z["point_id"]
            require(z["scene"].item() == scene and z["branches"].tolist() == BRANCHES, scene + " prediction identity")
            require(pred.shape == (3, entry["points"]) and ids.shape == (entry["points"],), scene + " shape")
            require(np.array_equal(ids, np.arange(entry["points"])), scene + " point order")
            require(np.all(pred < 57), scene + " prediction range")
            require(np.array_equal(pred[0], pred[1]), scene + " full point source/zero equality")
            changed = int(np.count_nonzero(pred[0] != pred[2]))
            all_changed += changed
            all_points += entry["points"]
            with np.load(PRED / entry["paths"]["sample"], allow_pickle=False) as sample:
                require(sample["scene"].item() == scene and sample["branches"].tolist() == BRANCHES,
                        scene + " sample identity")
                idx = sample["point_id"]
                probability = sample["prob"]
                require(probability.shape == (3, 16, 57), scene + " probability sample shape")
                require(np.array_equal(probability[0], probability[1])
                        and np.array_equal(probability[0], sample["grad_source_prob"]), scene + " sample parity")
                require(np.array_equal(probability.argmax(axis=2), pred[:, idx]), scene + " sample predictions")
        check = load(PRED / entry["paths"]["checks"])
        checks.append(check)
        for key in ("grad_source_vs_reference", "zero_update_vs_reference"):
            require(check[key]["max_abs_diff"] == 0 and check[key]["argmax_different"] == 0, scene + " " + key)
        for key in ("raw_axis_identity", "inverse_none", "constant_ignore_only", "fragment_input_unchanged",
                    "zero_lr_parameters_unchanged", "model_restored", "rng_restored", "backend_unchanged"):
            require(check[key], scene + " " + key)
        require(not check["query_labels_read"] and check["min_visits"] >= 1, scene + " input boundary")
        check_close(check["weight_sum"], 1, scene + " objective weights")
        require(check["norm_module_counts"] == {"BatchNorm1d": 13, "LayerNorm": 66}, scene + " norm counts")
        for branch in ("zero_update", "norm_entropy"):
            require(np.isfinite(check[branch]["grad_norm"]) and check[branch]["grad_norm"] > 0
                    and check[branch]["gradient_tensors"] == 158 and check[branch]["updates"] == 1,
                    scene + " gradient")
        require(check["model_sha256_before"] == check["model_sha256_after"], scene + " model restoration")
        for j, branch in enumerate(BRANCHES):
            check_metrics(scene_cm[i, j], result["per_scene"][scene]["branches"][branch]["metrics"], scene + " " + branch)
        t = result["per_scene"][scene]["branches"]["norm_entropy"]["comparisons"]["vs_source"]["transition"]
        require(changed == t["changed_all_points"], scene + " all-point changes")
        require(t["corrected"] - t["damaged"] == t["net_corrected"]
                == int(np.trace(scene_cm[i, 2]) - np.trace(scene_cm[i, 0])), scene + " net corrections")
        require(t["novel_to_base"] - t["base_to_novel"]
                == int(scene_cm[i, 2, :, :12].sum() - scene_cm[i, 0, :, :12].sum()), scene + " group shift")
    transition = result["aggregate"]["norm_entropy"]["comparisons"]["vs_source"]["transition"]
    for key in transition:
        require(sum(result["per_scene"][s]["branches"]["norm_entropy"]["comparisons"]["vs_source"]
                    ["transition"][key] for s in scenes) == transition[key], "transition scene sum " + key)
    require(all_points == transition["total_points"] and all_changed == transition["changed_all_points"], "prediction totals")
    require(transition["evaluated_points"] == int(total_cm[0].sum())
            and transition["net_corrected"] == int(np.trace(total_cm[2]) - np.trace(total_cm[0])), "valid point totals")
    require(sum(item["reference_forward_fragment_calls"] for item in cost["scenes"]) == 264, "fragment count")
    require(all(item["model_restored"] and item["rng_restored"] and not item["cleanup_errors"]
                for item in cost["scenes"]), "cleanup status")
    require((cost["source_forward_passes_per_scene"], cost["gradient_forward_passes_per_scene"],
             cost["final_eval_forward_passes_per_scene"], cost["backward_passes_per_scene"]) == (1, 2, 2, 2),
            "ablation work count")

    delta = {key: overall[2][key] - overall[0][key] for key in ("base_iou", "novel_iou", "hm")}
    iou_delta = overall[2]["iou"] - overall[0]["iou"]
    room = []
    leave = []
    for i, scene in enumerate(scenes):
        source = metrics(scene_cm[i, 0])
        norm = metrics(scene_cm[i, 2])
        t = result["per_scene"][scene]["branches"]["norm_entropy"]["comparisons"]["vs_source"]["transition"]
        room.append((scene, source, norm, t))
        remaining_source = metrics(total_cm[0] - scene_cm[i, 0])
        remaining_norm = metrics(total_cm[2] - scene_cm[i, 2])
        leave.append((scene, remaining_source, remaining_norm))
    positive_rooms = sum(x[2]["hm"] > x[1]["hm"] for x in room)
    positive_leave = sum(x[2]["hm"] > x[1]["hm"] for x in leave)
    no_target = np.flatnonzero(overall[0]["target"] == 0).tolist()
    positive_classes = int(np.count_nonzero(iou_delta > 1e-12))
    negative_classes = int(np.count_nonzero(iou_delta < -1e-12))
    zero_classes = 57 - positive_classes - negative_classes
    historical_diff = sum(c["historical_cache_vs_reference"]["argmax_different"] for c in checks)
    historical_max = max(c["historical_cache_vs_reference"]["max_abs_diff"] for c in checks)
    grad_min = min(c["norm_entropy"]["grad_norm"] for c in checks)
    grad_max = max(c["norm_entropy"]["grad_norm"] for c in checks)
    largest = lambda values, reverse: sorted(values, key=lambda i: iou_delta[i], reverse=reverse)[:3]
    desc_class = lambda ids: "、".join(f"{ZH[i]}（{result['class_names'][i]}，{iou_delta[i]:+.3f}）" for i in ids)
    best_room = max(room, key=lambda x: x[2]["hm"] - x[1]["hm"])
    worst_room = min(room, key=lambda x: x[2]["hm"] - x[1]["hm"])
    best_leave = max(leave, key=lambda x: x[2]["hm"] - x[1]["hm"])
    worst_leave = min(leave, key=lambda x: x[2]["hm"] - x[1]["hm"])

    lines = []
    def add(text=""):
        lines.append(text)
    add("# 十二开发场景归一化适配执行报告")
    add()
    add("## 一、研究问题与结论")
    add()
    add("研究问题：在适配阶段不使用查询真值、不增加标签拟合的条件下，仅靠每个场景的无标签预测熵更新归一化参数，能否让 57 类广义少样本三维分割同时稳住 Base 与 Novel，并获得足以支撑后续正式验证的实际 HM 增益？")
    add()
    add(f"**结论：实际 HM 有小幅正增益，但没有达到正式目标，也未显示稳定的跨房间普遍收益。** 同运行 source 与 zero 的 Base/Novel/HM 均为 {overall[0]['base_iou']:.6f}/{overall[0]['novel_iou']:.6f}/{overall[0]['hm']:.6f}；单步适配为 {overall[2]['base_iou']:.6f}/{overall[2]['novel_iou']:.6f}/{overall[2]['hm']:.6f}，分别变化 {delta['base_iou']:+.6f}/{delta['novel_iou']:+.6f}/{delta['hm']:+.6f} 个百分点。{positive_rooms}/12 个房间的 HM 增益为正；Novel 均值略降。")
    add()
    add("累计增益对房间组成敏感：分别去掉 scene0025_00 或 scene0050_00 后，剩余 11 个房间的累计 ΔHM 转负；这只是从现有混淆矩阵做的描述性重算，不是重训练或重新选模型。")
    add()
    add("固定正式目标为每个源种子 HM 至少 +0.5 个百分点且 Base 不低于源模型 0.3 个百分点。此处 Base 约束满足，但单种子开发集 HM 仅 +0.128283，未达 +0.5；正式双源种子与完整场景也没有执行，因此不能宣称正式目标达成。该结果只否定本次固定配置已达到目标，不证明所有归一化适配方案无效。")
    add()
    add("## 二、本次做了什么")
    add()
    add("- 原实验在固定 source_seed20261106 的 12 个历史已暴露开发场景上，对每场景运行三支：同运行冻结 source、学习率 0 的 zero_update、学习率 0.001 的 norm_entropy；各场景独立一步 Adam，下一房间前恢复源状态。不是正式双种子实验或盲测。")
    add("- 这是受限 Tent 式迁移而非官方 Tent 完整复现：全模型保持 eval、使用源 BN 统计，只更新 BN1d 和 LN 的 affine 参数。每个 fragment 的熵按原点访问次数加权，全场景累积梯度后更新一次，再进行更新后推理；不是最终聚合概率的熵，也未用真值、伪标签阈值或可靠熵门优化。")
    add("- 已有原运行记录显示 12/12 场景各为 13 个 BN1d、66 个 LN、158 个有梯度的参数张量，主臂梯度有限非零，范围 %.6f～%.6f。每场景权重和约为 1，所有原点至少访问一次；封存检查记录模型与 RNG 最终已恢复。固定 BN 统计和非归一化参数不变是协议要求，不能仅凭最终恢复字段独立证明运行中各个时点均未变化；本次没有重新执行模型验证。" % (grad_min, grad_max))
    add("- 预测阶段记录未读取查询真值，三支预测封存后才进行后置标签评价。原评价的 `query_labels_read=true` 正确反映评价时读过标签，不应误写为整个流程从未读标签；本次报告复算没有读取真实 GT，仅使用本地已封存的预测、混淆矩阵与评价汇总。")
    add()
    add("## 三、累计结果与转移")
    add()
    add("按房间先求和 57×57 混淆矩阵，再算类别 IoU；前 12 类为 Base、后 45 类为 Novel，分别对固定类别宏平均，union=0 按 0 计，HM 为两者调和平均。以下都是百分比，Δ为百分点，先按未四舍五入的值计算再显示，因此可能与表中显示值直接相减相差末位；累计结果不能解释为房间 HM 的平均。")
    add()
    add("| 分支 | Base | Novel | HM | 相对 source ΔBase | ΔNovel | ΔHM |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for j, label in enumerate(("同运行 source", "zero_update", "norm_entropy")):
        m = overall[j]
        add(f"| {label} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['base_iou']-overall[0]['base_iou']:+.6f} | {m['novel_iou']-overall[0]['novel_iou']:+.6f} | {m['hm']-overall[0]['hm']:+.6f} |")
    add()
    add(f"12 场景共 {all_points:,} 原点；评价汇总记载有效点 {transition['evaluated_points']:,}、忽略 {all_points-transition['evaluated_points']:,}。真实目标出现 Base 12/12 类、Novel 40/45 类；未出现目标的 Novel 类为 " + "、".join(f"{ZH[i]}（{result['class_names'][i]}）" for i in no_target) + "。固定 45 类分母保持不变，不用仅出现类别的均值替代主结果。")
    add()
    add(f"预测对比中全部原点改变 {transition['changed_all_points']:,}，其中有效评价点改变 {transition['changed']:,}；后置评价汇总的纠正 {transition['corrected']:,}、损伤 {transition['damaged']:,}、净纠正 {transition['net_corrected']:+,}。混淆矩阵的对角线增量独立复算也为 {transition['net_corrected']:+,}；纠正和损伤各自的逐点标签配对不能单靠两份普通混淆矩阵重建。")
    add()
    add(f"有效点上预测从 Novel→Base 为 {transition['novel_to_base']:,}，Base→Novel 为 {transition['base_to_novel']:,}，预测为 Base 的点净增 {transition['novel_to_base']-transition['base_to_novel']:,}；这一净增与两个混淆矩阵的 Base 预测列和变化相符。Novel→Base 中 {transition['novel_to_correct_base']:,} 个修正为正确 Base、{transition['correct_novel_to_base_damage']:,} 个破坏原本正确的 Novel；Base→Novel 中 {transition['correct_base_to_novel_damage']:,} 个破坏原本正确的 Base、{transition['base_to_correct_novel']:,} 个修正为正确 Novel，剩余为其他转移。")
    add()
    add("**解释边界：**上述统计证明本批预测存在向 Base 的大类偏移；封存评价记录将其中一部分归为纠正与损伤，本次只独立核对其合计约束。大类偏移与 Base 上升、Novel 略降的现象相符，但不能仅凭方向转移断言所有 Base/Novel 的 IoU 变化都由此单独造成。同组内类别间混淆、交并集和房间组成也会影响宏平均；熵优化为什么产生这些变化、能否推广，以及所有损益的因果机制，尚未被这组结果确定。")
    add()
    add("## 四、逐房间表现")
    add()
    add("每行独立按该房间的 57 类固定分母和 union=0 计 0；房间缺失类别多，数值不等于仅对出现类别求均值，也不可将其简单平均作为累计主结果。纠正、损伤与净纠正限有效评价点，来自已封存评价汇总。")
    add()
    add("| 场景 | 有效点 | source B/N/H | norm B/N/H | ΔHM | 纠正 | 损伤 | 净纠正 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for scene, source, norm, t in room:
        add(f"| {scene} | {t['evaluated_points']:,} | {source['base_iou']:.3f}/{source['novel_iou']:.3f}/{source['hm']:.3f} | {norm['base_iou']:.3f}/{norm['novel_iou']:.3f}/{norm['hm']:.3f} | {norm['hm']-source['hm']:+.3f} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} |")
    add()
    add(f"房间 HM 增益最大为 {best_room[0]}（{best_room[2]['hm']-best_room[1]['hm']:+.3f}），最小为 {worst_room[0]}（{worst_room[2]['hm']-worst_room[1]['hm']:+.3f}）；正增益 {positive_rooms}/12。净纠正为正不保证 HM 为正，因为后者是按类计算的非线性指标。")
    add()
    add("## 五、逐类累计 IoU")
    add()
    add(f"全 57 类中 IoU 上升 {positive_classes} 类、下降 {negative_classes} 类、不变 {zero_classes} 类。增幅最大的三类为 {desc_class(largest(range(57), True))}；降幅最大的三类为 {desc_class(largest(range(57), False))}。下面的目标点数与 IoU 均从已封存累计混淆矩阵计算；0 个目标点并不意味着没有误预测。")
    add()
    add("| 索引 | 组别 | 类别（数据集原名） | 目标点数 | source IoU | norm IoU | ΔIoU |")
    add("|---:|---|---|---:|---:|---:|---:|")
    for i, name in enumerate(result["class_names"]):
        add(f"| {i} | {'Base' if i < 12 else 'Novel'} | {ZH[i]}（{name}） | {overall[0]['target'][i]:,} | {overall[0]['iou'][i]:.3f} | {overall[2]['iou'][i]:.3f} | {iou_delta[i]:+.3f} |")
    add()
    add("## 六、每次去掉一个房间的累计 HM 敏感性")
    add()
    add("每行从完整累计混淆矩阵中减去对应房间矩阵，再分别重算剩余 11 房间 source 和 norm 的固定 12/45 类 IoU 与 HM；ΔHM 为剩余 11 房间 norm 减 source，末列再减全 12 房间的 +%.6f。只是在现有预测和已封存评价矩阵上做描述性重算，**不是重训练、重新适配、模型选择、独立验证或置信区间**。" % delta["hm"])
    add()
    add("| 去掉场景 | 剩余 source HM | 剩余 norm HM | 剩余 ΔHM | 相对全量 ΔHM 变化 |")
    add("|---|---:|---:|---:|---:|")
    for scene, source, norm in leave:
        diff = norm["hm"] - source["hm"]
        add(f"| {scene} | {source['hm']:.6f} | {norm['hm']:.6f} | {diff:+.6f} | {diff-delta['hm']:+.6f} |")
    add()
    add("12 次去一房间重算中，剩余累计 ΔHM 为正 %d/12；范围 %+.6f（去掉 %s）至 %+.6f（去掉 %s）。这反映现有房间组成对累计指标的敏感性，不证明被去掉房间的独立因果贡献。" % (positive_leave, worst_leave[2]["hm"]-worst_leave[1]["hm"], worst_leave[0], best_leave[2]["hm"]-best_leave[1]["hm"], best_leave[0]))
    add()
    add("## 七、复现、完整性与本次核验范围")
    add()
    add("- 已逐个计算并核对 prediction seal 中 **51/51** 本地成员和 evaluation seal 中 **2/2** 本地成员的 SHA-256；12 场景内四类文件的引用与封存索引一致。还核对了两个 seal 与 summary 的链接、协议与 code_manifest 的摘要、启动记录引用的 manifest 摘要，以及输入摘要跨记录一致。哈希一致证明与所给本地清单一致，不等于独立认证清单来源、原始数据或整个运行环境。")
    add(f"- prediction seal SHA-256：`{pseal_sha}`；evaluation seal SHA-256：`{eseal_sha}`。协议 SHA-256：`{sha(PROTOCOL)}`；code_manifest SHA-256：`{sha(MANIFEST)}`。")
    add("- 本地完整预测数组逐点比较，12/12 场景 zero/source 预测完全相同；三支的各房间混淆矩阵求和等于累计矩阵，所有逐房间与累计 B/N/H、各类 IoU、交并集和正确点数重算与评价 JSON 一致。封存 checks 还记录同运行完整概率最大差 0、argmax 不同数 0；本地仅存每房间 16 点概率样本，样本亦逐项相同，所以完整概率一致性依赖原运行检查记录，而不是本次重新计算了完整概率。")
    add("- 对历史 source 缓存，full_attempt1 的 checks 记录这 12 场景最大概率差 %.1f、不同 argmax 合计 %d；这是原运行留下的历史缓存比较记录，本次未读取旧缓存重算，也不能据此推断旧前向与本轮在所有条件下全同。此前披露的单场景 smoke 历史缓存比较曾有 7 个 argmax 差异；该信息来自已有交接，本次未读取 smoke 产物核实，与这 12 场景的 full 检查记录不是同一次比较。历史比较均不替代本轮同运行 source/zero 对照。" % (historical_max, historical_diff))
    add("- 本轮 source 的累计指标与旧 source 相同，仅说明所报告的累计数值一致，不能据此推出全概率、逐点输出或 recipe 随机路径逐位一致。既有交接说明原 worker 先在 load_source 阶段预构 dataset，再对每个场景重置随机状态；本次不复审原代码，也不据此认定旧、新运行随机路径完全相同。")
    add("- 后置评价 JSON 中逐场景纠损与大类转移可加总至总体，净纠正和 Base 预测点净变化分别与混淆矩阵独立一致；但本次没有真实 GT 或逐点有效掩码，无法从本地普通混淆矩阵独立重建纠正、损伤及各方向的全部配对计数。本次不是对模型执行、数据授权、源码行为或所有输入资产的独立全套审计。")
    add()
    add("## 八、计算成本与下一步边界")
    add()
    add(f"- 原完整开发实验耗时 {pred_summary['elapsed_seconds']:.3f} 秒、共 264 个原始 fragments，由本轮 12 场景的 reference fragment 调用数相加得到；旧 source/voting 的 272 属于其他运行，不能套用于本轮。峰值 allocated {cost['peak_allocated_bytes']:,} B（{cost['peak_allocated_bytes']/2**30:.2f} GiB），reserved {cost['peak_reserved_bytes']:,} B（{cost['peak_reserved_bytes']/2**30:.2f} GiB）。该整体费用包含三支消融、状态核查/恢复等审计和封存开销，不是单条部署端到端延迟；峰值 allocated 与 reserved 也不是两个可相加的独立显存占用。")
    add("- 实际消融每场景为 source 1 次前向、zero 2 次前向 + 1 次反向、norm 2 次前向 + 1 次反向，合计 5 次前向 + 2 次反向；单条适配部署计算结构为 2 次前向 + 1 次反向。这里的次数是每个 fragment 经历的逻辑遍数，不等于端到端延迟恰好为源模型的 2 倍；并未提供独立单支部署基准，不应以三支总耗时推断部署加速比。")
    add("- 本次完成的是一组固定候选的开发描述及现有矩阵敏感性，不据此选择超参数或挑房间。后续若推进，需先固定改动和数据边界，再通过未暴露场景、正式双源种子、公平同资源对照及实际单支端到端成本验证；不打开锁定扫描、不以查询真值训练或调参。")
    add()
    add("本地复算方式：`python -I norm_entropy/make_report.py --write`。脚本仅读取本实验已取回的 JSON/NPZ、启动记录、code_manifest 与固定协议，不调用模型或读取真实 GT。")
    report = "\n".join(lines) + "\n"
    if args.write:
        REPORT.write_text(report, encoding="utf-8", newline="\n")
        print(f"Verified 51 prediction and 2 evaluation members; wrote {REPORT}")
        print(f"source={overall[0]['base_iou']:.6f}/{overall[0]['novel_iou']:.6f}/{overall[0]['hm']:.6f}")
        print(f"norm={overall[2]['base_iou']:.6f}/{overall[2]['novel_iou']:.6f}/{overall[2]['hm']:.6f}")
        print(f"room HM positive={positive_rooms}/12; leave-one-out positive={positive_leave}/12")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
