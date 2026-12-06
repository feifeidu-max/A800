#!/usr/bin/env python3
"""Recompute the sealed local soft-balance development report without GT or model execution."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "实验记录" / "20261107_soft_balance"
PRED = RECORD / "full_attempt1"
EVAL = RECORD / "evaluate_attempt1"
JOBS = RECORD / "jobs_full1"
PROTOCOL = ROOT / "源场景软占比重权_固定单步开发协议_20261107.md"
MANIFEST = ROOT / "soft_balance" / "code_manifest.json"
REPORT = RECORD / "十二开发场景软重权执行报告.md"
BRANCHES = ["source", "zero_update", "entropy_full", "entropy_half", "soft_balance"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, description, tol=1e-8):
    require(abs(float(a) - float(b)) <= tol, f"{description}: {a} != {b}")


def metrics(cm):
    intersection = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    union = target + cm.sum(axis=0) - intersection
    iou = np.divide(100 * intersection, union, out=np.zeros_like(intersection), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    return {"intersection": intersection, "target": target, "union": union, "iou": iou,
            "base_iou": base, "novel_iou": novel,
            "hm": 2 * base * novel / (base + novel) if base + novel else 0.0,
            "mean_iou": float(iou.mean()),
            "accuracy": 100 * float(intersection.sum()) / int(cm.sum()) if cm.sum() else 0.0}


def verify_metrics(cm, stored, name):
    result = metrics(cm)
    for key in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
        close(result[key], stored[key], name + " " + key)
    for key in ("intersection", "target", "union", "iou"):
        require(np.allclose(result[key], stored[key], rtol=0, atol=1e-8), name + " " + key)
    require(int(cm.sum()) == stored["evaluated_points"], name + " evaluated points")
    require(int(np.trace(cm)) == stored["correct_points"], name + " correct points")
    return result


def main():
    ps = load(PRED / "prediction_seal.json")
    es = load(EVAL / "evaluation_seal.json")
    result = load(EVAL / "evaluation.json")
    pred_summary = load(PRED / "summary.json")
    eval_summary = load(EVAL / "summary.json")
    cost = load(PRED / "cost.json")
    job = load(JOBS / "full_attempt1.json")
    launch = load(JOBS / "full_attempt1.launch.json")
    manifest = load(MANIFEST)
    scenes = result["scenes"]
    require(len(scenes) == len(set(scenes)) == 12, "scene count")
    require(ps["status"] == es["status"] == "sealed", "seal status")
    require(len(ps["files"]) == 75, "prediction seal member count")
    missing = set()
    verified = 0
    for name, expected in ps["files"].items():
        require(Path(name).name == name, "invalid member path")
        path = PRED / name
        if not path.is_file():
            missing.add(name)
        else:
            require(sha256(path) == expected, "prediction member hash " + name)
            verified += 1
    require(verified == 63 and missing == {f"probabilities_{s}.npz" for s in scenes},
            "prediction local/missing members")
    require(len(es["files"]) == 2, "evaluation members")
    for name, expected in es["files"].items():
        require(Path(name).name == name and sha256(EVAL / name) == expected, "evaluation member hash " + name)
    phash = sha256(PRED / "prediction_seal.json")
    ehash = sha256(EVAL / "evaluation_seal.json")
    require(phash == pred_summary["prediction_seal_sha256"] == es["prediction_seal_sha256"]
            == eval_summary["prediction_seal_sha256"] == result["prediction_seal_sha256"], "prediction seal linkage")
    require(ehash == eval_summary["evaluation_seal_sha256"], "evaluation seal linkage")
    require(sha256(PRED / "summary.json") == es["prediction_summary_sha256"]
            == result["prediction_summary_sha256"], "summary linkage")
    require(ps["inputs"] == es["prediction_inputs"] == result["prediction_inputs"], "input linkage")
    require(sha256(PROTOCOL) == manifest["protocol_sha256"] == ps["inputs"]["protocol"], "protocol linkage")
    require(sha256(MANIFEST) == launch["manifest_sha256"], "manifest linkage")
    require(pred_summary["completed"] and eval_summary["completed"] and job["returncode"] == 0, "completion")
    require(not pred_summary["query_labels_read"] and eval_summary["query_labels_read"]
            and result["predictions_fully_sealed_before_target_read"] and result["labels_used_only_for_evaluation"],
            "label boundary")
    require(result["historical_validation_exposure"] and not result["formal_eligible"], "development scope")
    require(result["zero_union_policy"] == "zero_iou_in_all_class_macro", "union policy")
    require(result["branches"] == ps["branches"] == BRANCHES, "branch order")

    with np.load(EVAL / "confusion.npz", allow_pickle=False) as data:
        per = data["scene_confusion"]
        total = data["confusion"]
        require(data["branches"].tolist() == BRANCHES and data["scenes"].tolist() == scenes, "matrix order")
    require(per.shape == (12, 5, 57, 57) and total.shape == (5, 57, 57), "matrix shape")
    require(np.issubdtype(per.dtype, np.integer) and np.all(per >= 0), "matrix data")
    require(np.array_equal(per.sum(axis=0), total), "cumulative confusion")
    require(np.all(per.sum(axis=3) == per.sum(axis=3)[:, :1, :]), "target counts")
    require(np.array_equal(per[:, 0], per[:, 1]), "source/zero confusion")
    aggregate = [verify_metrics(total[i], result["aggregate"][branch]["metrics"], branch)
                 for i, branch in enumerate(BRANCHES)]
    compare_refs = [("vs_source", 0), ("vs_zero_update", 1), ("vs_entropy_full", 2), ("vs_entropy_half", 3)]
    all_changed = {key: 0 for key, _ in compare_refs}
    checks = []
    caps = []
    for i, entry in enumerate(ps["scene_predictions"]):
        scene = entry["scene"]
        require(scene == scenes[i], "scene order")
        for key, name in entry["paths"].items():
            require(ps["files"][name] == entry["sha256"][key], scene + " member linkage")
        with np.load(PRED / entry["paths"]["prediction"], allow_pickle=False) as z:
            pred = z["pred"]
            ids = z["point_id"]
            require(z["scene"].item() == scene and z["branches"].tolist() == BRANCHES, scene + " identity")
            require(pred.shape == (5, entry["points"]) and np.array_equal(ids, np.arange(entry["points"]))
                    and np.all(pred < 57), scene + " prediction shape or point order")
            require(np.array_equal(pred[0], pred[1]), scene + " zero/source labels")
            with np.load(PRED / entry["paths"]["sample"], allow_pickle=False) as sample:
                probability = sample["prob"]
                indexes = sample["point_id"]
                require(sample["scene"].item() == scene and sample["branches"].tolist() == BRANCHES
                        and probability.shape == (5, 16, 57), scene + " sample identity")
                require(np.array_equal(probability.argmax(axis=2), pred[:, indexes])
                        and np.array_equal(probability[0], probability[1]), scene + " sample parity")
            for key, ref in compare_refs:
                t = result["per_scene"][scene]["branches"]["soft_balance"]["comparisons"][key]["transition"]
                changed = int(np.count_nonzero(pred[4] != pred[ref]))
                require(changed == t["changed_all_points"], scene + " all-point change " + key)
                all_changed[key] += changed
                require(t["corrected"] - t["damaged"] == t["net_corrected"]
                        == int(np.trace(per[i, 4]) - np.trace(per[i, ref])), scene + " net correction " + key)
                require(t["novel_to_base"] - t["base_to_novel"]
                        == int(per[i, 4, :, :12].sum() - per[i, ref, :, :12].sum()), scene + " group shift " + key)
        check = load(PRED / entry["paths"]["checks"])
        checks.append(check)
        require(not check["query_labels_read"] and check["model_restored"] and check["rng_restored"], scene + " status")
        for key in ("grad_source_vs_reference", "zero_update_vs_reference"):
            require(check[key]["max_abs_diff"] == 0 and check[key]["argmax_different"] == 0, scene + " " + key)
        for key in ("base_visit_weight_sum", "soft_visit_weight_sum"):
            close(check[key], 1.0, scene + " " + key)
        require(check["min_visits"] >= 1 and check["norm_module_counts"] == {"BatchNorm1d": 13, "LayerNorm": 66},
                scene + " visits/norm")
        w = check["weights"]
        pi = np.asarray(w["pi"], dtype=np.float64)
        cw = np.asarray(w["class_weight"], dtype=np.float64)
        require(pi.shape == cw.shape == (57,) and np.all(pi >= 0) and np.isfinite(pi).all(), scene + " pi")
        close(pi.sum(), 1.0, scene + " pi total", tol=1e-5)
        expected = np.minimum(2.0, np.sqrt((pi.max() + 1e-6) / (pi + 1e-6)))
        require(np.allclose(cw, expected, rtol=0, atol=1e-10) and np.all(cw >= 1) and np.all(cw <= 2),
                scene + " class weights")
        require(0 < w["point_weight_min"] <= w["point_weight_max"], scene + " point weights")
        close(w["point_weight_mean"], 1.0, scene + " point weight mean")
        caps.append(int(np.count_nonzero(cw == 2)))
        for branch in BRANCHES[1:]:
            b = check["branch_checks"][branch]
            require(np.isfinite(b["grad_norm"]) and b["grad_norm"] > 0 and b["gradient_tensors"] == 158
                    and b["optimizer_steps"] == 1, scene + " branch gradient " + branch)
            require(np.isfinite(b["norm_update_l2"]), scene + " update norm " + branch)
        require(check["branch_checks"]["zero_update"]["norm_update_l2"] == 0, scene + " zero update norm")
        for comparison in ("soft_vs_full", "half_vs_full"):
            comp = check["branch_comparisons"][comparison]
            require(all(np.isfinite(v) for v in comp.values()) and -1.000001 <= comp["gradient_cosine"] <= 1.000001
                    and comp["gradient_norm_ratio"] > 0 and comp["update_norm_ratio"] > 0,
                    scene + " gradient comparison " + comparison)
        for j, branch in enumerate(BRANCHES):
            verify_metrics(per[i, j], result["per_scene"][scene]["branches"][branch]["metrics"], scene + " " + branch)
    comparisons = result["aggregate"]["soft_balance"]["comparisons"]
    for key, ref in compare_refs:
        comp = comparisons[key]
        for field in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
            close(aggregate[4][field] - aggregate[ref][field], comp["delta_pp"][field], key + " " + field)
        trans = comp["transition"]
        require(all_changed[key] == trans["changed_all_points"], key + " all-point sum")
        for field in trans:
            require(sum(result["per_scene"][s]["branches"]["soft_balance"]["comparisons"][key]["transition"][field]
                        for s in scenes) == trans[field], key + " transition sum " + field)
        require(trans["net_corrected"] == int(np.trace(total[4]) - np.trace(total[ref])), key + " net")
    require((cost["forward_passes_per_scene"], cost["backward_passes_per_scene"]) == (9, 4), "cost passes")
    require(sum(x["reference_forward_fragment_calls"] for x in cost["scenes"]) == 264, "fragment count")
    require(all(x["model_restored"] and x["rng_restored"] and not x["cleanup_errors"] for x in cost["scenes"]),
            "cleanup")

    room = [[metrics(per[i, j]) for j in range(5)] for i in range(12)]
    leave = [[metrics(total[j] - per[i, j]) for j in range(5)] for i in range(12)]
    pos_room = sum(row[4]["hm"] > row[0]["hm"] for row in room)
    pos_loo = sum(row[4]["hm"] > row[0]["hm"] for row in leave)
    loo_source = [r[4]["hm"] - r[0]["hm"] for r in leave]
    soft_cmp = [c["branch_comparisons"]["soft_vs_full"] for c in checks]
    half_cmp = [c["branch_comparisons"]["half_vs_full"] for c in checks]
    span = lambda values: (min(values), max(values))
    grad_cos = span([c["gradient_cosine"] for c in soft_cmp])
    grad_ratio = span([c["gradient_norm_ratio"] for c in soft_cmp])
    update_ratio = span([c["update_norm_ratio"] for c in soft_cmp])
    update_diff = span([c["update_relative_difference"] for c in soft_cmp])
    half_update = span([c["update_norm_ratio"] for c in half_cmp])
    point_range = (min(c["weights"]["point_weight_min"] for c in checks),
                   max(c["weights"]["point_weight_max"] for c in checks))
    presence = result["target_present"]
    historical_changes = sum(c["historical_cache_vs_reference"]["argmax_different"] for c in checks)
    historical_probability_max = max(c["historical_cache_vs_reference"]["max_abs_diff"] for c in checks)
    rows = []
    def add(text=""):
        rows.append(text)
    add("# 十二开发场景软重权执行报告")
    add()
    add("## 一、研究问题与结论")
    add()
    add("研究问题：在适配阶段不使用查询真值的情况下，按同场景源预测的软类别占比重权点熵，能否改善新类与 HM，且超过只缩小学习率的同资源控制？")
    add()
    add(f"**结论：本固定版软重权有小幅 HM 正增益，但没有超过半学习率控制，也没有达到正式目标。** 相对同运行 source，软重权的 Base/Novel/HM 分别为 {aggregate[4]['base_iou']-aggregate[0]['base_iou']:+.6f}/{aggregate[4]['novel_iou']-aggregate[0]['novel_iou']:+.6f}/{aggregate[4]['hm']-aggregate[0]['hm']:+.6f} 个百分点；相比原熵全步 HM {aggregate[4]['hm']-aggregate[2]['hm']:+.6f}，相比半步 HM {aggregate[4]['hm']-aggregate[3]['hm']:+.6f}。")
    add()
    add(f"相对源模型有 {pos_room}/12 个房间 HM 增益为正；Novel 累计仍下降 {aggregate[4]['novel_iou']-aggregate[0]['novel_iou']:.6f} 个百分点。正式目标要求每个源种子 HM 至少 +0.5 且 Base 不低于源 0.3 个百分点；当前 Base 约束满足，但 HM 不足，且这仅是单源种子、已暴露 12 场景的开发实验。停止本固定版，不将此结论扩大为所有重权方法无效。")
    add()
    add("## 二、实际方案与边界")
    add()
    add("同次运行五支：独立冻结 `source`；学习率为 0 的原熵控制 `zero_update`；原熵一步、学习率 0.001 的 `entropy_full`；只将学习率改为 0.0005 的 `entropy_half`；以及学习率 0.001 的 `soft_balance`。逐场景从源状态开始、累积全部 fragment 梯度后更新一次并重新推理；模型 eval，更新范围为 BN1d/LN 的 affine 参数。")
    add()
    add("软重权先由本场景源概率计算各类软占比 π，再采用 `min(2, sqrt((π_max+10^-6)/(π_c+10^-6)))` 得到类别权重；用源概率加权得到点权，并将点权均值归一为 1。源概率和权重不参与梯度；目标是按原点访问次数和点权加权的 fragment 熵，不是最终聚合概率的熵。此规则借鉴预测频率重权思想，不是官方 DOT 复现，也不保证稀有类被正确识别。")
    add()
    add("原运行记录显示预测阶段未读取真实查询标签，全部预测封存后才由独立 CPU 评价读取 GT；本次复算只读取已取回的封存结果、任务记录和协议，不读取真实 GT、不运行模型或 GPU、不连接服务器。")
    add()
    add("## 三、五支累计指标")
    add()
    add("12 场景 57×57 混淆矩阵先累加再计算类别 IoU；固定前 12 类 Base、后 45 类 Novel，union=0 计 0，各组宏平均后求 HM。百分比及百分点由未四舍五入值计算，显示值相减末位可能不同。")
    add()
    add("| 分支 | Base | Novel | HM | 相对 source ΔBase | ΔNovel | ΔHM |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for i, branch in enumerate(BRANCHES):
        m = aggregate[i]
        add(f"| {branch} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['base_iou']-aggregate[0]['base_iou']:+.6f} | {m['novel_iou']-aggregate[0]['novel_iou']:+.6f} | {m['hm']-aggregate[0]['hm']:+.6f} |")
    add()
    for key, ref in (("vs_entropy_full", 2), ("vs_entropy_half", 3)):
        add(f"软重权相对 {BRANCHES[ref]} 的 ΔBase/ΔNovel/ΔHM 为 {aggregate[4]['base_iou']-aggregate[ref]['base_iou']:+.6f}/{aggregate[4]['novel_iou']-aggregate[ref]['novel_iou']:+.6f}/{aggregate[4]['hm']-aggregate[ref]['hm']:+.6f}。")
    add()
    add(f"同运行 source HM {aggregate[0]['hm']:.6f} 比历史运行 source HM 43.881890 低约 0.003222 个百分点；历史值只是跨运行背景，不能用于本轮增量或推断原因、概率和随机路径逐位一致。本轮 `source/zero_update` 才是控制对照。")
    add()
    add(f"12 场景共有 {presence['total_points']:,} 原点，评价有效点 {presence['evaluated_points']:,}、忽略 {presence['ignored_points']:,}；评价汇总记录 Base 目标覆盖 {presence['base_present_count']}/12、Novel {presence['novel_present_count']}/45 类，主结果仍用固定 12/45 类分母。")
    add()
    add("## 四、逐点纠损")
    add()
    add("以下均为 soft_balance 减同运行对照。有效点评价中的纠正和损伤来自已封存评价汇总，本地按房间加总并以混淆矩阵正确点数差交叉核验净值；普通混淆矩阵不能独立还原每一项逐点配对。")
    add()
    add("| 对照 | 全部原点改变 | 有效点改变 | 纠正 | 损伤 | 净纠正 | Novel→Base | Base→Novel |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, _ in compare_refs:
        t = comparisons[key]["transition"]
        add(f"| {key[3:]} | {t['changed_all_points']:,} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} | {t['novel_to_base']:,} | {t['base_to_novel']:,} |")
    t = comparisons["vs_source"]["transition"]
    add()
    add(f"相对 source，纠正 {t['corrected']:,}、损伤 {t['damaged']:,}、净纠正 {t['net_corrected']:+,}；Novel→Base 比相反方向多 {t['novel_to_base']-t['base_to_novel']:,} 个有效点，与混淆矩阵 Base 预测列净增一致。这显示预测向 Base 的大类偏移，但不单独证明 Novel 宏 IoU 下降的全部原因；逐类交并集、组内混淆和房间组成也影响 HM。")
    add()
    add("## 五、逐房间 HM")
    add()
    add("每房间沿用 57 类固定分母和 union=0 计 0；各房间 HM 不能简单平均替代累计指标。纠损对照均为该房间的 source，后三个 Δ 是软重权减各对照。")
    add()
    add("| 场景 | source | zero | full | half | soft | Δ对 source | Δ对 full | Δ对 half | 纠正/损伤/净纠正 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        r = room[i]
        t = result["per_scene"][scene]["branches"]["soft_balance"]["comparisons"]["vs_source"]["transition"]
        add(f"| {scene} | {r[0]['hm']:.3f} | {r[1]['hm']:.3f} | {r[2]['hm']:.3f} | {r[3]['hm']:.3f} | {r[4]['hm']:.3f} | {r[4]['hm']-r[0]['hm']:+.3f} | {r[4]['hm']-r[2]['hm']:+.3f} | {r[4]['hm']-r[3]['hm']:+.3f} | {t['corrected']:,}/{t['damaged']:,}/{t['net_corrected']:+,} |")
    add()
    add("## 六、逐次去一房间的累计 HM")
    add()
    add("每行从五支累计混淆矩阵中减去一个房间，再对其余 11 房间重新计算固定分母 HM。是现有预测上的描述性敏感性分析，不是重训练、重新适配、选模型或独立验证。")
    add()
    add("| 去掉场景 | source | zero | full | half | soft | Δ对 source | Δ对 full | Δ对 half |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        r = leave[i]
        add(f"| {scene} | {r[0]['hm']:.6f} | {r[1]['hm']:.6f} | {r[2]['hm']:.6f} | {r[3]['hm']:.6f} | {r[4]['hm']:.6f} | {r[4]['hm']-r[0]['hm']:+.6f} | {r[4]['hm']-r[2]['hm']:+.6f} | {r[4]['hm']-r[3]['hm']:+.6f} |")
    lo, hi = int(np.argmin(loo_source)), int(np.argmax(loo_source))
    add()
    add(f"软重权相对 source 的剩余累计 ΔHM 为正 {pos_loo}/12 次，范围 {loo_source[lo]:+.6f}（去掉 {scenes[lo]}）至 {loo_source[hi]:+.6f}（去掉 {scenes[hi]}）；不能解释为所去房间的独立因果贡献。")
    add()
    add("## 七、权重、梯度与更新检查")
    add()
    add(f"以下均来自逐场景封存 checks，非重新运行模型。12×57 个类别权重中 {sum(caps)}/684 达到上限 2（各场景 {min(caps)}～{max(caps)} 个）；归一化点权总体范围 {point_range[0]:.6f}～{point_range[1]:.6f}，每场景平均均为 1、访问权重和均为 1。类别权重触顶不代表对应类别真实存在，也不代表点权被同样截断。")
    add()
    add(f"相对 full，soft 的梯度余弦为 {grad_cos[0]:.6f}～{grad_cos[1]:.6f}，梯度范数比为 {grad_ratio[0]:.6f}～{grad_ratio[1]:.6f}；参数更新范数比为 {update_ratio[0]:.6f}～{update_ratio[1]:.6f}，checks 记录的更新相对差为 {update_diff[0]:.6f}～{update_diff[1]:.6f}。这支持重权改变了梯度及更新，而不是完全没起作用；但更新或梯度差异不等于已证明有效的分割收益。half/full 的更新范数比为 {half_update[0]:.6f}～{half_update[1]:.6f}，它是学习率幅度控制，不应把第一步 Adam 的任意损失缩放等同于半学习率。")
    add()
    add("| 场景 | 点权最小/中位/最大 | 触顶类别数 | soft/full 梯度余弦 | 梯度范数比 | 更新范数比 | 更新相对差 | half/full 更新范数比 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        w = checks[i]["weights"]
        g = soft_cmp[i]
        h = half_cmp[i]
        add(f"| {scene} | {w['point_weight_min']:.4f}/{w['point_weight_quantiles']['0.5']:.4f}/{w['point_weight_max']:.4f} | {caps[i]}/57 | {g['gradient_cosine']:.5f} | {g['gradient_norm_ratio']:.5f} | {g['update_norm_ratio']:.5f} | {g['update_relative_difference']:.5f} | {h['update_norm_ratio']:.5f} |")
    add()
    add("## 八、成本、核验与后续边界")
    add()
    add(f"- 原全消融预测耗时 {pred_summary['elapsed_seconds']:.3f} 秒，264 个原始 fragments；独立评价内部计时 {result['elapsed_seconds']:.3f} 秒，评价 summary 端到端计时 {eval_summary['elapsed_seconds']:.3f} 秒，二者为同一次评价的不同计时范围，不相加。")
    add(f"- 每场景整个五支消融为 9 次前向、4 次反向，包含独立 source、zero/full/half/soft 的对照及状态审计；单条 soft 推理管线需 source 概率统计，再梯度前向/反向及更新后推理，即 3 次前向、1 次反向加 CPU 权重统计。消融总时间不是单条部署延迟。峰值 allocated {cost['peak_allocated_bytes']:,} B（{cost['peak_allocated_bytes']/2**30:.2f} GiB），reserved {cost['peak_reserved_bytes']:,} B（{cost['peak_reserved_bytes']/2**30:.2f} GiB），两者不能相加。")
    add(f"- 预测封存共 75 项，**本地 63/63 项 SHA-256 核同**；另外 12 个完整概率文件未取回，不声称已核验其哈希或内容。评价封存 2/2 项核同，seal、summary、输入、协议及 manifest 链接一致。预测 seal：`{phash}`；评价 seal：`{ehash}`。")
    add("- 本地 source 与 zero 的完整标签数组在 12/12 场景逐点一致，抽样概率也一致；完整概率最大差为 0、argmax 零差来自原运行检查记录，12 个全概率文件未取回，本次未独立重算。12/12 场景记录模型与 RNG 最终恢复，13 个 BN1d、66 个 LN、158 个梯度张量；本次没有重新执行模型或复审运行源码。")
    add(f"- 对历史缓存的比较仅属原运行诊断：checks 记录总计 {historical_changes} 个 argmax 差异、最大概率差 {historical_probability_max:.6f}，不替代同运行 source/zero，也不从差异推断原因。五支逐房间 cm 与累计 cm、各类交并集和 B/N/H 已复算核同；纠损细项及原因仍受限于已封存评价汇总。")
    add("- 本固定版停止，不对所有重权方案下结论；后续新假设应事先固定方案及数据边界，验证未暴露场景、正式双源、最强公平控制与单条端到端成本，而不是根据这组结果反复扫参。")
    add()
    add("本地复算：`python -I soft_balance/make_report.py`。脚本只读取本实验本地 JSON/NPZ、任务记录、协议和清单，不读取真实 GT 或调用模型。")
    REPORT.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"Prediction 63/63 local, 12 probability files unavailable; evaluation 2/2; wrote {REPORT}")
    print("HM: " + ", ".join(f"{b}={aggregate[i]['hm']:.6f}" for i, b in enumerate(BRANCHES)))
    print(f"Room positive={pos_room}/12; leave-one-room positive={pos_loo}/12")


if __name__ == "__main__":
    main()
