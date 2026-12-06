#!/usr/bin/env python3
"""Recompute the sealed local four-branch report without labels or model execution."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "实验记录" / "20261107_norm_graph"
PRED = REC / "full_attempt1"
EVAL = REC / "evaluate_attempt1"
JOBS = REC / "jobs_full1"
PROTOCOL = ROOT / "归一化与空间图组合_固定同次开发协议_20261107.md"
MANIFEST = ROOT / "norm_graph" / "code_manifest.json"
REPORT = REC / "十二开发场景组合执行报告.md"
BRANCHES = ["source", "norm_entropy", "source_graph", "norm_graph"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, description, tolerance=1e-8):
    require(abs(float(a) - float(b)) < tolerance, f"{description}: {a} != {b}")


def statistics(cm):
    tp = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = target + predicted - tp
    iou = np.divide(100 * tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    return {"base_iou": base, "novel_iou": novel,
            "hm": 2 * base * novel / (base + novel) if base + novel else 0.,
            "mean_iou": float(iou.mean()),
            "accuracy": 100 * tp.sum() / cm.sum() if cm.sum() else 0.,
            "intersection": tp, "target": target, "union": union, "iou": iou}


def check_metrics(cm, stored, label):
    out = statistics(cm)
    for key in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
        close(out[key], stored[key], label + " " + key)
    for key in ("intersection", "target", "union", "iou"):
        require(np.allclose(out[key], stored[key], rtol=0, atol=1e-8), label + " " + key)
    require(int(cm.sum()) == stored["evaluated_points"], label + " evaluated points")
    require(int(np.trace(cm)) == stored["correct_points"], label + " correct points")
    return out


def main():
    seal = read(PRED / "prediction_seal.json")
    eval_seal = read(EVAL / "evaluation_seal.json")
    result = read(EVAL / "evaluation.json")
    summary = read(PRED / "summary.json")
    eval_summary = read(EVAL / "summary.json")
    cost = read(PRED / "cost.json")
    norm_cost = read(PRED / "norm_run" / "cost.json")
    manifest = read(MANIFEST)
    job = read(JOBS / "full_attempt1.json")
    launch = read(JOBS / "full_attempt1.launch.json")
    require(seal["status"] == eval_seal["status"] == "sealed", "seal status")
    require(len(seal["files"]) == 114, "prediction member count")
    scenes = result["scenes"]
    require(len(scenes) == 12 and len(set(scenes)) == 12, "scene count")
    expected_missing = {f"sidecar/unary_{s}.npz" for s in scenes}
    missing = set()
    verified = 0
    for name, expected in seal["files"].items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, "invalid member path")
        path = PRED / path
        if not path.is_file():
            missing.add(name)
        else:
            require(digest(path) == expected, "prediction member mismatch: " + name)
            verified += 1
    require(verified == 102 and missing == expected_missing, "local/unavailable member counts")
    require(len(eval_seal["files"]) == 2, "evaluation member count")
    for name, expected in eval_seal["files"].items():
        require(Path(name).name == name and digest(EVAL / name) == expected, "evaluation member " + name)
    prediction_hash = digest(PRED / "prediction_seal.json")
    evaluation_hash = digest(EVAL / "evaluation_seal.json")
    require(prediction_hash == summary["prediction_seal_sha256"] == eval_seal["prediction_seal_sha256"]
            == eval_summary["prediction_seal_sha256"] == result["prediction_seal_sha256"], "prediction seal linkage")
    require(evaluation_hash == eval_summary["evaluation_seal_sha256"], "evaluation seal linkage")
    require(digest(PRED / "summary.json") == eval_seal["prediction_summary_sha256"]
            == result["prediction_summary_sha256"], "summary linkage")
    require(seal["inputs"] == eval_seal["prediction_inputs"] == result["prediction_inputs"], "input linkage")
    require(seal["norm_run"] == eval_seal["norm_run"] == result["norm_run"], "norm run linkage")
    require(digest(PROTOCOL) == manifest["protocol_sha256"] == seal["inputs"]["combination_protocol"], "protocol")
    require(digest(MANIFEST) == launch["manifest_sha256"], "manifest")
    require(summary["completed"] and eval_summary["completed"] and job["returncode"] == 0, "completion")
    require(not summary["query_labels_read"] and eval_summary["query_labels_read"]
            and result["predictions_fully_sealed_before_target_read"] and result["labels_used_only_for_evaluation"],
            "label boundary")
    require(result["historical_validation_exposure"] and not result["formal_eligible"], "development status")
    require(result["zero_union_policy"] == "zero_iou_in_all_class_macro", "IoU policy")
    require(result["branches"] == seal["branches"] == BRANCHES, "branch order")

    with np.load(EVAL / "confusion.npz", allow_pickle=False) as data:
        per_cm = data["scene_confusion"]
        total_cm = data["confusion"]
        require(data["scenes"].tolist() == scenes and data["branches"].tolist() == BRANCHES, "matrix order")
    require(per_cm.shape == (12, 4, 57, 57) and total_cm.shape == (4, 57, 57), "matrix shape")
    require(np.issubdtype(per_cm.dtype, np.integer) and np.all(per_cm >= 0), "matrix validity")
    require(np.array_equal(per_cm.sum(axis=0), total_cm), "cumulative confusion")
    require(np.all(per_cm.sum(axis=3) == per_cm.sum(axis=3)[:, :1, :]), "target counts differ")
    total = [check_metrics(total_cm[i], result["aggregate"][b]["metrics"], b) for i, b in enumerate(BRANCHES)]
    side_cost = []
    checks = []
    changed_all = {key: 0 for key in ("vs_source", "vs_norm_entropy", "vs_source_graph")}
    for i, entry in enumerate(seal["scene_predictions"]):
        scene = entry["scene"]
        require(scene == scenes[i], "scene order")
        for key, name in entry["paths"].items():
            require(seal["files"][name] == entry["sha256"][key], scene + " member linkage")
        with np.load(PRED / entry["paths"]["prediction"], allow_pickle=False) as data:
            pred = data["pred"]
            ids = data["point_id"]
            require(data["scene"].item() == scene and data["branches"].tolist() == BRANCHES, scene + " prediction identity")
            require(pred.shape == (4, entry["points"]) and np.array_equal(ids, np.arange(entry["points"]))
                    and np.all(pred < 57), scene + " prediction data")
            with np.load(PRED / "norm_run" / f"predictions_{scene}.npz", allow_pickle=False) as original:
                orig = original["pred"]
                require(original["scene"].item() == scene and original["branches"].tolist()
                        == ["source", "zero_update", "norm_entropy"], scene + " source/zero order")
                require(np.array_equal(ids, original["point_id"]) and np.array_equal(orig[0], orig[1])
                        and np.array_equal(pred[0], orig[0]) and np.array_equal(pred[1], orig[2]), scene + " source/zero")
            with np.load(PRED / entry["paths"]["sample"], allow_pickle=False) as sample:
                idx = sample["point_id"]
                require(sample["scene"].item() == scene and sample["branches"].tolist() == BRANCHES,
                        scene + " sample identity")
                sample_labels = np.concatenate((sample["unary"].argmax(axis=2),
                                                sample["propagated"].argmax(axis=2)))
                require(np.array_equal(sample_labels, pred[:, idx]), scene + " probability sample")
            for key, ref in (("vs_source", 0), ("vs_norm_entropy", 1), ("vs_source_graph", 2)):
                n = int(np.count_nonzero(pred[3] != pred[ref]))
                t = result["per_scene"][scene]["branches"]["norm_graph"]["comparisons"][key]["transition"]
                require(n == t["changed_all_points"], scene + " " + key + " change count")
                changed_all[key] += n
                require(t["corrected"] - t["damaged"] == t["net_corrected"]
                        == int(np.trace(per_cm[i, 3]) - np.trace(per_cm[i, ref])), scene + " " + key + " correction")
                require(t["novel_to_base"] - t["base_to_novel"]
                        == int(per_cm[i, 3, :, :12].sum() - per_cm[i, ref, :, :12].sum()), scene + " group shift")
        c = read(PRED / "norm_run" / f"checks_{scene}.json")
        checks.append(c)
        require(c["zero_update_vs_reference"] == {"max_abs_diff": 0.0, "argmax_different": 0}
                and c["grad_source_vs_reference"] == {"max_abs_diff": 0.0, "argmax_different": 0}
                and c["model_restored"] and c["rng_restored"], scene + " recorded parity/restoration")
        graph_check = read(PRED / entry["paths"]["checks"])
        require(not graph_check["query_labels_read"] and not graph_check["graph_rebuilt"]
                and graph_check["graph_origin"] == "historical source features"
                and graph_check["graph_sha256"] == entry["graph_sha256"]
                == seal["graph_member_sha256"][scene], scene + " graph record")
        require(graph_check["lambda_value"] == 2.0 and graph_check["steps"] == 10, scene + " graph parameters")
        side_cost.append(read(PRED / entry["paths"]["cost"]))
        for j, branch in enumerate(BRANCHES):
            check_metrics(per_cm[i, j], result["per_scene"][scene]["branches"][branch]["metrics"], scene + " " + branch)
    comparisons = result["aggregate"]["norm_graph"]["comparisons"]
    for key, ref in (("vs_source", 0), ("vs_norm_entropy", 1), ("vs_source_graph", 2)):
        comp = comparisons[key]
        for field in ("base_iou", "novel_iou", "hm"):
            close(total[3][field] - total[ref][field], comp["delta_pp"][field], key + " " + field)
        t = comp["transition"]
        require(changed_all[key] == t["changed_all_points"], key + " all-point change")
        for field in t:
            require(sum(result["per_scene"][s]["branches"]["norm_graph"]["comparisons"][key]["transition"][field]
                        for s in scenes) == t[field], key + " transition sum " + field)
        require(t["net_corrected"] == int(np.trace(total_cm[3]) - np.trace(total_cm[ref])), key + " net")
    require(sum(s["reference_forward_fragment_calls"] for s in norm_cost["scenes"]) == 264, "fragment total")
    close(sum(cost["historical_graph_build_seconds_by_scene"].values()),
          cost["historical_12_scene_graph_build_seconds"], "historical graph cost")
    require(not cost["graph_built_this_run"], "graph construction status")

    room = [[statistics(per_cm[i, j]) for j in range(4)] for i in range(12)]
    leave = [[statistics(total_cm[j] - per_cm[i, j]) for j in range(4)] for i in range(12)]
    room_positive = sum(row[3]["hm"] > row[0]["hm"] for row in room)
    loo_deltas = [row[3]["hm"] - row[0]["hm"] for row in leave]
    loo_positive = sum(x > 0 for x in loo_deltas)
    graph_sum = {branch: {field: sum(x[branch][field] for x in side_cost)
                          for field in ("pool_seconds", "propagate_seconds", "lift_seconds")}
                 for branch in ("source_graph", "norm_graph")}
    graph_load = sum(x["graph_load_seconds"] for x in side_cost)
    side_wall = sum(x["sidecar_wall_seconds"] for x in side_cost)
    unary_save = sum(x["unary_save_seconds"] for x in side_cost)
    transitions = [(key, comparisons[key]["transition"]) for key in
                   ("vs_source", "vs_norm_entropy", "vs_source_graph")]
    lines = []
    def add(text=""):
        lines.append(text)
    add("# 十二开发场景组合执行报告")
    add()
    add("## 一、研究问题与结论")
    add()
    add("研究问题：不使用查询真值进行适配时，逐场景单步归一化熵适配与已有固定空间图是否互补，能否比源模型及各自的单组件取得稳定且足够大的真实分割收益？")
    add()
    add(f"**结论：组合相对同运行源模型 HM {total[3]['hm']-total[0]['hm']:+.6f} 个百分点，但低于同运行的最强单组件 source_graph {total[3]['hm']-total[2]['hm']:+.6f} 个百分点。** 组合相对 norm_entropy 为 {total[3]['hm']-total[1]['hm']:+.6f}；相对 source 的 Base/Novel 分别为 {total[3]['base_iou']-total[0]['base_iou']:+.6f}/{total[3]['novel_iou']-total[0]['novel_iou']:+.6f}。")
    add()
    add(f"组合相对源模型只有 {room_positive}/12 个房间的 HM 增益为正；去一房间后剩余累计 ΔHM 为正 {loo_positive}/12 次，见下表。当前是已暴露的 12 场景单源种子开发结果，不是盲测或正式双种子结果。虽然 Base 未触及允许下降 0.3 个百分点的下限，但 HM 未达正式每源种子至少 +0.5 的目标；组合既未达正式目标，也没有胜过此组最强组件。")
    add()
    add("## 二、执行范围与方法")
    add()
    add("同次运行固定四支：冻结的独立 `source`；每场景一次 Adam 熵更新的 `norm_entropy`；对 source 概率应用旧图的 `source_graph`；对 norm 概率应用同一旧图的 `norm_graph`。零学习率 `zero_update` 是同运行工程控制，不是四支评价中的第五个方法。未扫图传播强度、学习率或候选组合。")
    add()
    add("归一化保持模型 eval、源 BN 统计，仅更新 BN1d/LN affine 参数，按原点访问次数平衡片段熵后逐场景累积、一步更新，再在下一场景前恢复。固定图使用**历史 source 特征**构建，不是适配后特征图；协议固定 0.05 m 体素、0.3 m 半径、k=6、对称行归一，传播强度 2、10 步；两条输入概率用同一张图。")
    add()
    add("封存记录表明预测阶段未读取查询真值，四支预测封存后由独立 CPU 评价读取查询真值；本次写报告只读取已取回结果、协议和任务记录，不读真实 GT、不运行模型或 GPU、不连接服务器。模型恢复、原图来源和完整概率检查是原运行记录，不是本次重新运行的结论。")
    add()
    add("## 三、四支累计结果")
    add()
    add("先累加 12 场景 57×57 混淆矩阵，再计算 12 个 Base 和 45 个 Novel 类的宏平均 IoU；union=0 按 0 计，HM 是两组均值调和平均。数值为百分比，增量为百分点，由未四舍五入值计算，可能与显示值直接相减差末位。")
    add()
    add("| 同运行分支 | Base | Novel | HM | 相对 source ΔBase | ΔNovel | ΔHM |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for i, branch in enumerate(BRANCHES):
        m = total[i]
        add(f"| {branch} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['base_iou']-total[0]['base_iou']:+.6f} | {m['novel_iou']-total[0]['novel_iou']:+.6f} | {m['hm']-total[0]['hm']:+.6f} |")
    add()
    add(f"组合相对 norm_entropy 的 ΔBase/ΔNovel/ΔHM 为 {total[3]['base_iou']-total[1]['base_iou']:+.6f}/{total[3]['novel_iou']-total[1]['novel_iou']:+.6f}/{total[3]['hm']-total[1]['hm']:+.6f}；相对 source_graph 为 {total[3]['base_iou']-total[2]['base_iou']:+.6f}/{total[3]['novel_iou']-total[2]['novel_iou']:+.6f}/{total[3]['hm']-total[2]['hm']:+.6f}。均是组合减去对应同运行分支。")
    add()
    add("历史单独归一化实验 HM 为 44.010173，本次同运行 norm 为 44.000100，二者约差 -0.010073 个百分点；这是不同运行间的历史差异，不用旧值替代本次同运行控制，也不推断原因或逐位概率、随机路径相同。")
    add()
    presence = result["target_present"]
    add(f"本组共 {presence['total_points']:,} 原点，评价有效 {presence['evaluated_points']:,}、忽略 {presence['ignored_points']:,}；有效目标覆盖 Base {presence['base_present_count']}/12、Novel {presence['novel_present_count']}/45 类，但主结果始终按固定 12/45 分母计算。")
    add()
    add("## 四、纠损与预测偏移")
    add()
    add("下表全部为组合相对对应同运行对照；纠正、损伤及类别方向仅计有效点。纠正减损伤等于混淆矩阵正确点数之差；分别的纠正和损伤、转移方向来自封存评价汇总，不能从两份普通混淆矩阵独立重建配对。")
    add()
    add("| 组合对照 | 全部原点改变 | 有效点改变 | 纠正 | 损伤 | 净纠正 | Novel→Base | Base→Novel |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, t in transitions:
        add(f"| {key[3:]} | {t['changed_all_points']:,} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} | {t['novel_to_base']:,} | {t['base_to_novel']:,} |")
    add()
    t = comparisons["vs_source"]["transition"]
    add(f"组合相对 source 的有效点评价为纠正 {t['corrected']:,}、损伤 {t['damaged']:,}、净纠正 {t['net_corrected']:+,}；Novel→Base 比相反方向多 {t['novel_to_base']-t['base_to_novel']:,} 点，与累计矩阵 Base 预测列净增一致。这说明有向 Base 的大类预测偏移，但不能由此认定所有类别 IoU 和 HM 变化的因果机制；正确点总数与类别宏平均 HM 也不必同向。")
    add()
    add("## 五、逐房间结果")
    add()
    add("每个房间独立使用固定 57 类、union=0 计 0。HM 是该房间的描述值；四支 HM 不能简单取房间平均替代累计混淆矩阵结果。后三列均为组合 HM 减对应分支，纠损相对 source。")
    add()
    add("| 场景 | source HM | norm HM | source_graph HM | 组合 HM | Δ对 source | Δ对 norm | Δ对图 | 纠正/损伤/净纠正 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        row = room[i]
        t = result["per_scene"][scene]["branches"]["norm_graph"]["comparisons"]["vs_source"]["transition"]
        add(f"| {scene} | {row[0]['hm']:.3f} | {row[1]['hm']:.3f} | {row[2]['hm']:.3f} | {row[3]['hm']:.3f} | {row[3]['hm']-row[0]['hm']:+.3f} | {row[3]['hm']-row[1]['hm']:+.3f} | {row[3]['hm']-row[2]['hm']:+.3f} | {t['corrected']:,}/{t['damaged']:,}/{t['net_corrected']:+,} |")
    add()
    add("## 六、每次去一房间的累计 HM 敏感性")
    add()
    add("逐行从每支累计混淆矩阵减去对应房间，再用固定类别分母重算其余 11 房间 HM；后三列是组合相对三支对照。这仅是既有预测上的描述性统计，不是重训练、重新适配、选模型或独立验证。")
    add()
    add("| 去掉场景 | source HM | norm HM | source_graph HM | 组合 HM | Δ对 source | Δ对 norm | Δ对图 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        row = leave[i]
        add(f"| {scene} | {row[0]['hm']:.6f} | {row[1]['hm']:.6f} | {row[2]['hm']:.6f} | {row[3]['hm']:.6f} | {row[3]['hm']-row[0]['hm']:+.6f} | {row[3]['hm']-row[1]['hm']:+.6f} | {row[3]['hm']-row[2]['hm']:+.6f} |")
    low, high = int(np.argmin(loo_deltas)), int(np.argmax(loo_deltas))
    add()
    add(f"相对 source 的剩余累计增量范围 {loo_deltas[low]:+.6f}（去掉 {scenes[low]}）至 {loo_deltas[high]:+.6f}（去掉 {scenes[high]}）；结果体现房间组成敏感性，不是这些房间的独立因果贡献。")
    add()
    add("## 七、费用与部署边界")
    add()
    add(f"- 全组合预测实验为 {summary['elapsed_seconds']:.3f} 秒，含源模型、zero、适配与两条图支、模型状态检查/恢复、完整 unary 缓存和封存等开销；12 场景共 264 个原始 fragments。独立评价的 evaluation.json 内部计时 {result['elapsed_seconds']:.3f} 秒；评价 summary 端到端计时 {eval_summary['elapsed_seconds']:.3f} 秒，两者不是两次评价，不应相加。")
    add(f"- 本轮未建图。历史 12 张图的构造成本另列 {cost['historical_12_scene_graph_build_seconds']:.3f} 秒，旧 source 特征缓存的原始提取费用不在当前计时中；历史图不是免费，也不应将这些不同范围的数字机械相加后宣称单次部署实测总耗时。")
    add(f"- 本轮 sidecar 的图加载合计 {graph_load:.3f} 秒；source 图的池化/传播/回投分别 {graph_sum['source_graph']['pool_seconds']:.3f}/{graph_sum['source_graph']['propagate_seconds']:.3f}/{graph_sum['source_graph']['lift_seconds']:.3f} 秒，norm 图分别 {graph_sum['norm_graph']['pool_seconds']:.3f}/{graph_sum['norm_graph']['propagate_seconds']:.3f}/{graph_sum['norm_graph']['lift_seconds']:.3f} 秒；完整 unary 保存 {unary_save:.3f} 秒，sidecar 墙钟时间合计 {side_wall:.3f} 秒。它们是 879.938 秒内已有的子项，不可再次加到总耗时。")
    add(f"- 归一化运行记录峰值 allocated {norm_cost['peak_allocated_bytes']:,} B（{norm_cost['peak_allocated_bytes']/2**30:.2f} GiB），reserved {norm_cost['peak_reserved_bytes']:,} B（{norm_cost['peak_reserved_bytes']/2**30:.2f} GiB），不是两个可相加的独立显存量。单条组合部署需要归一化的 2 次前向、1 次反向，再加固定图加载、池化、传播及回投；必要时还需取得源特征并建图。多支消融总耗时不是单条部署计时，也没有实测可据此给出固定倍数。")
    add()
    add("## 八、封存核验和结论边界")
    add()
    add(f"- prediction seal 共 114 项，**本地 102/102 项 SHA-256 核同**；余下 12 个完整 unary 概率文件未取回本地，未计算哈希、未核验文件内容。evaluation seal 的 2/2 项核同；预测 seal、评价 seal、summary、输入摘要及本地协议/manifest 链接核对一致。prediction seal：`{prediction_hash}`；evaluation seal：`{evaluation_hash}`。")
    add("- 本地 12 个完整 source/zero 预测逐点相同，并与四支预测中的 source 对齐；norm 的完整预测也与对应归一化运行一致。每房间保存的 16 点概率样本与四支标签一致；完整概率未取回，因此全点 source/zero 概率最大差 0 和 argmax 零差是原运行封存 checks 的记录，本次并未独立复算完整概率。")
    add("- 四支逐房间 cm 求和与累计 cm 完全一致，逐房间及累计 B/N/H、IoU、交并集和正确点数均复算核同；纠损及转移汇总可加和，净纠正与大类净偏移分别与 cm 一致，但不能用 cm 独立还原逐点配对。旧图文件和 12 个完整 unary 未在本地核验；seal 中记录的旧图哈希不等于本次重新核对其内容。")
    add("- 固定配置本次不继续扫原图 λ；不把这一次组合未胜出推广为整个归一化或图方法族永久无效。若另有依据提出新方案，应先固定数据与评价边界，再做未暴露场景、正式双源种子、公平资源对照和单条端到端成本验证。旧图额外 24 房间未延续收益的历史结论不因本次开发结果被撤销。")
    add()
    add("本地复算：`python -I norm_graph/make_report.py`。只读取本组合的本地 JSON/NPZ、任务记录、协议和清单，不读取真实 GT 或调用模型。")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified prediction 102/102 local; 12 unary files absent; evaluation 2/2; report: {REPORT}")
    print("HM:", " ".join(f"{b}={total[i]['hm']:.6f}" for i, b in enumerate(BRANCHES)))
    print(f"HM-positive rooms={room_positive}/12; leave-one-room positive={loo_positive}/12")


if __name__ == "__main__":
    main()
