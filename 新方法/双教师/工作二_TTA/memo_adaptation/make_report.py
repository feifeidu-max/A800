#!/usr/bin/env python3
"""Recompute the sealed local MEMO report without GT, model execution, or remote files."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "实验记录" / "20261107_memo_adaptation"
PRED = RECORD / "full_attempt1"
EVAL = RECORD / "evaluate_attempt1"
PROTOCOL = ROOT / "双视图边际熵适配_固定原点重放协议_20261107.md"
MANIFEST = ROOT / "memo_adaptation" / "code_manifest.json"
JOB = RECORD / "jobs_full1"
REPORT = RECORD / "十二开发场景MEMO执行报告.md"
BRANCHES = ["source", "zero_update", "entropy_half", "rotate_vote", "mean_entropy", "marginal_entropy", "repeat_marginal"]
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
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, label):
    require(abs(float(a) - float(b)) <= 1e-8, f"{label}: {a} != {b}")


def metrics(cm):
    tp = np.diag(cm).astype(np.float64)
    target = cm.sum(axis=1)
    union = target + cm.sum(axis=0) - tp
    iou = np.divide(100 * tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    return {"intersection": tp, "target": target, "union": union, "iou": iou,
            "base_iou": base, "novel_iou": novel,
            "hm": 2 * base * novel / (base + novel) if base + novel else 0.0,
            "mean_iou": float(iou.mean()),
            "accuracy": 100 * float(tp.sum()) / int(cm.sum()) if cm.sum() else 0.0}


def verify_metrics(cm, stored, label):
    out = metrics(cm)
    for key in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
        close(out[key], stored[key], label + " " + key)
    for key in ("intersection", "target", "union", "iou"):
        require(np.allclose(out[key], stored[key], rtol=0, atol=1e-8), label + " " + key)
    require(int(cm.sum()) == stored["evaluated_points"] and int(np.trace(cm)) == stored["correct_points"],
            label + " point counts")
    return out


def main():
    ps = load(PRED / "prediction_seal.json")
    es = load(EVAL / "evaluation_seal.json")
    result = load(EVAL / "evaluation.json")
    pred_summary = load(PRED / "summary.json")
    eval_summary = load(EVAL / "summary.json")
    cost = load(PRED / "cost.json")
    manifest = load(MANIFEST)
    job = load(JOB / "full_attempt1.json")
    launch = load(JOB / "full_attempt1.launch.json")
    scenes = result["scenes"]
    require(len(scenes) == len(set(scenes)) == 12, "scene count")
    require(ps["status"] == es["status"] == "sealed" and len(ps["files"]) == 75, "seal status or size")
    expected_missing = {f"{prefix}_{scene}.npz" for prefix in ("probabilities", "view_statistics") for scene in scenes}
    missing = set()
    verified = 0
    for name, digest in ps["files"].items():
        require(Path(name).name == name, "invalid prediction member path")
        path = PRED / name
        if path.is_file():
            require(sha(path) == digest, "prediction hash " + name)
            verified += 1
        else:
            missing.add(name)
    require(verified == 51 and missing == expected_missing, "local/missing prediction members")
    require(len(es["files"]) == 2, "evaluation member count")
    for name, digest in es["files"].items():
        require(Path(name).name == name and sha(EVAL / name) == digest, "evaluation hash " + name)
    phash = sha(PRED / "prediction_seal.json")
    ehash = sha(EVAL / "evaluation_seal.json")
    require(phash == pred_summary["prediction_seal_sha256"] == eval_summary["prediction_seal_sha256"]
            == es["prediction_seal_sha256"] == result["prediction_seal_sha256"], "prediction seal linkage")
    require(ehash == eval_summary["evaluation_seal_sha256"], "evaluation seal linkage")
    require(sha(PRED / "summary.json") == es["prediction_summary_sha256"]
            == result["prediction_summary_sha256"], "prediction summary linkage")
    require(ps["inputs"] == es["prediction_inputs"] == result["prediction_inputs"], "input linkage")
    require(sha(PROTOCOL) == manifest["protocol_sha256"] == ps["inputs"]["protocol"], "protocol linkage")
    require(sha(MANIFEST) == launch["manifest_sha256"], "manifest linkage")
    require(pred_summary["completed"] and eval_summary["completed"] and job["returncode"] == 0, "completion")
    require(not pred_summary["query_labels_read"] and eval_summary["query_labels_read"]
            and result["predictions_fully_sealed_before_target_read"] and result["labels_used_only_for_evaluation"],
            "label boundary")
    require(result["historical_validation_exposure"] and not result["formal_eligible"], "development scope")
    require(ps["branches"] == result["branches"] == BRANCHES, "branch order")
    require(result["zero_union_policy"] == "zero_iou_in_all_class_macro", "zero union policy")
    require(len(result["class_names"]) == len(ZH) == 57, "class names")
    with np.load(EVAL / "confusion.npz", allow_pickle=False) as data:
        per = data["scene_confusion"]
        total = data["confusion"]
        require(data["branches"].tolist() == BRANCHES and data["scenes"].tolist() == scenes, "matrix order")
    require(per.shape == (12, 7, 57, 57) and total.shape == (7, 57, 57), "matrix shape")
    require(np.issubdtype(per.dtype, np.integer) and np.all(per >= 0), "matrix values")
    require(np.array_equal(per.sum(axis=0), total), "cumulative confusion")
    require(np.all(per.sum(axis=3) == per.sum(axis=3)[:, :1, :]), "target counts differ")
    require(np.array_equal(per[:, 0], per[:, 1]), "source/zero confusion")
    aggregate = [verify_metrics(total[i], result["aggregate"][b]["metrics"], b) for i, b in enumerate(BRANCHES)]
    refs = [("vs_source", 0), ("vs_zero_update", 1), ("vs_entropy_half", 2), ("vs_rotate_vote", 3),
            ("vs_mean_entropy", 4), ("vs_repeat_marginal", 6)]
    changes = {key: 0 for key, _ in refs}
    checks = []
    for i, entry in enumerate(ps["scene_predictions"]):
        scene = entry["scene"]
        require(scene == scenes[i], "scene order")
        for key, name in entry["paths"].items():
            require(ps["files"][name] == entry["sha256"][key], scene + " member linkage")
        with np.load(PRED / entry["paths"]["prediction"], allow_pickle=False) as z:
            pred, ids = z["pred"], z["point_id"]
            require(z["scene"].item() == scene and z["branches"].tolist() == BRANCHES, scene + " prediction identity")
            require(pred.shape == (7, entry["points"]) and np.array_equal(ids, np.arange(entry["points"]))
                    and np.all(pred < 57), scene + " prediction data")
            require(np.array_equal(pred[0], pred[1]), scene + " zero/source labels")
            with np.load(PRED / entry["paths"]["sample"], allow_pickle=False) as sample:
                p, index = sample["prob"], sample["point_id"]
                require(sample["scene"].item() == scene and sample["branches"].tolist() == BRANCHES
                        and p.shape == (7, 16, 57), scene + " sample identity")
                require(np.array_equal(p.argmax(axis=2), pred[:, index]) and np.array_equal(p[0], p[1]),
                        scene + " sample parity")
            for key, ref in refs:
                trans = result["per_scene"][scene]["branches"]["marginal_entropy"]["comparisons"][key]["transition"]
                changed = int(np.count_nonzero(pred[5] != pred[ref]))
                require(changed == trans["changed_all_points"], scene + " changed " + key)
                changes[key] += changed
                require(trans["corrected"] - trans["damaged"] == trans["net_corrected"]
                        == int(np.trace(per[i, 5]) - np.trace(per[i, ref])), scene + " net " + key)
                require(trans["novel_to_base"] - trans["base_to_novel"]
                        == int(per[i, 5, :, :12].sum() - per[i, ref, :, :12].sum()), scene + " group shift " + key)
        check = load(PRED / entry["paths"]["checks"])
        checks.append(check)
        require(not check["query_labels_read"] and check["model_restored"] and check["rng_restored"]
                and check["backend_unchanged"] and check["augmentation_restored"], scene + " state flags")
        require(check["raw_axis_identity"] and check["inverse_none"] and check["constant_ignore_only"]
                and check["fragment_input_unchanged"], scene + " input flags")
        for key in ("stat_view0_vs_reference", "grad_source_vs_reference", "zero_update_vs_reference"):
            require(check[key]["max_abs_diff"] == 0 and check[key]["argmax_different"] == 0, scene + " " + key)
        require(check["norm_module_counts"] == {"BatchNorm1d": 13, "LayerNorm": 66}, scene + " norm counts")
        require(check["branch_checks"]["zero_update"]["norm_update_l2"] == 0, scene + " zero update")
        for branch in ("zero_update", "entropy_half", "mean_entropy", "marginal_entropy", "repeat_marginal"):
            b = check["branch_checks"][branch]
            require(np.isfinite(b["grad_norm"]) and b["grad_norm"] > 0 and b["gradient_tensors"] == 158
                    and b["optimizer_steps"] == 1, scene + " gradient " + branch)
        for branch, expected in (("mean_entropy", {"view0", "rotate90"}),
                                 ("marginal_entropy", {"view0", "rotate90"}),
                                 ("repeat_marginal", {"view0", "repeat0"})):
            replay = check["branch_checks"][branch]["replay"]
            require(set(replay) == expected, scene + " replay views")
            for view, value in replay.items():
                require(value["max_abs_diff"] == 0 and value["argmax_different"] == 0, scene + " replay " + view)
        for j, branch in enumerate(BRANCHES):
            verify_metrics(per[i, j], result["per_scene"][scene]["branches"][branch]["metrics"], scene + " " + branch)
    comps = result["aggregate"]["marginal_entropy"]["comparisons"]
    for key, ref in refs:
        comp = comps[key]
        for field in ("base_iou", "novel_iou", "hm", "mean_iou", "accuracy"):
            close(aggregate[5][field] - aggregate[ref][field], comp["delta_pp"][field], key + " " + field)
        t = comp["transition"]
        require(changes[key] == t["changed_all_points"], key + " changed sum")
        for field in t:
            require(sum(result["per_scene"][s]["branches"]["marginal_entropy"]["comparisons"][key]["transition"][field]
                        for s in scenes) == t[field], key + " transition sum " + field)
        require(t["net_corrected"] == int(np.trace(total[5]) - np.trace(total[ref])), key + " net")
    require((cost["theoretical_forward_passes_per_scene"], cost["theoretical_backward_passes_per_scene"]) == (17, 8),
            "cost passes")
    require(all(s["model_restored"] and s["rng_restored"] and not s["cleanup_errors"] for s in cost["scenes"]),
            "cleanup records")
    fragments = {v: sum(s["views"][v]["fragments"] for s in cost["scenes"]) for v in ("view0", "rotate90", "repeat0")}
    require(sum(s["reference_forward_fragment_calls"] for s in cost["scenes"]) == fragments["view0"], "reference fragments")

    room = [[metrics(per[i, j]) for j in range(7)] for i in range(12)]
    leave = [[metrics(total[j] - per[i, j]) for j in range(7)] for i in range(12)]
    pos_room = sum(r[5]["hm"] > r[0]["hm"] for r in room)
    pos_loo = sum(r[5]["hm"] > r[0]["hm"] for r in leave)
    loo_d = [r[5]["hm"] - r[0]["hm"] for r in leave]
    grad_norm = [c["branch_checks"]["marginal_entropy"]["grad_norm"] for c in checks]
    presence = result["target_present"]
    text = []
    def add(value=""):
        text.append(value)
    add("# 十二开发场景 MEMO 执行报告")
    add()
    add("## 一、研究问题与结论")
    add()
    add("研究问题：在不使用查询真值适配的条件下，双视图原点级边际熵能否相对单视图半步熵和单纯旋转投票提供可靠的真实分割收益，同时满足 Base 约束？")
    add()
    add(f"**本次未达到目标。** 双视图边际熵相对同运行 source 的 ΔBase/ΔNovel/ΔHM 分别为 {aggregate[5]['base_iou']-aggregate[0]['base_iou']:+.6f}/{aggregate[5]['novel_iou']-aggregate[0]['novel_iou']:+.6f}/{aggregate[5]['hm']-aggregate[0]['hm']:+.6f} 个百分点；HM 低于半步控制 {aggregate[5]['hm']-aggregate[2]['hm']:+.6f}、低于双视图平均熵 {aggregate[5]['hm']-aggregate[4]['hm']:+.6f}，高于重复视图边际熵 {aggregate[5]['hm']-aggregate[6]['hm']:+.6f}。")
    add()
    add(f"旋转投票的 HM 为 {aggregate[3]['hm']:.6f}，但 Base 相对 source {aggregate[3]['base_iou']-aggregate[0]['base_iou']:+.6f}，超过正式允许的 0.3 个百分点降幅，不能按成功结果表述。边际熵相对 source 只有 {pos_room}/12 个房间 HM 增益为正；本组是单源种子、已暴露开发场景，不是正式双种子或盲测。正式要求每源种子 HM 至少 +0.5 且 Base 不下降超过 0.3，本次主臂 HM 下降，未达目标。")
    add()
    add("## 二、实验方法与口径")
    add()
    add("本轮是受限 MEMO 式迁移而非官方复现：在完整房间的 0° 和 90° 两视图上按原点聚合概率，优化双视图平均概率的边际熵；每场景独立一次 Adam（lr=0.001），全模型 eval，仅更新 BN1d/LN 的 affine 参数，更新后仅用 0° 推理。没有额外支持标签或查询 GT 进入目标。")
    add()
    add("七支依次是独立冻结 source、零学习率 zero、单视图半步 entropy_half、无更新 rotate_vote、双视图平均熵 mean_entropy、双视图边际熵 marginal_entropy、0° 重复视图 repeat_marginal。最后一支是重复视图控制，不应等同于旋转支；视图的分片按原点索引独立聚合。")
    add()
    add("原运行记录显示三视图统计后以保存的随机状态和原分片重放，两个视图梯度累积后才更新；预测阶段未读取真实 query GT，全部预测封存后由独立 CPU 评价读取标签。本次报告只读取本地小型 JSON/NPZ、任务记录及协议，不读取真实 GT、不调用模型或 GPU、不连接服务器。")
    add()
    add("## 三、七支累计指标")
    add()
    add("先将 12 场景 57×57 cm 按分支累加，再计算前 12 个 Base、后 45 个 Novel 的类别 IoU 宏均值，union=0 记 0，HM 为两组均值调和平均。数值为百分比、增量为百分点；先计算未四舍五入的差值，再显示。")
    add()
    add("| 分支 | Base | Novel | HM | 相对 source ΔBase | ΔNovel | ΔHM |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for i, b in enumerate(BRANCHES):
        m = aggregate[i]
        add(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | {m['base_iou']-aggregate[0]['base_iou']:+.6f} | {m['novel_iou']-aggregate[0]['novel_iou']:+.6f} | {m['hm']-aggregate[0]['hm']:+.6f} |")
    add()
    add("本轮 source 的累计指标与历史 source 相同，只说明这些累计指标一致，并不保证旧、新运行的全概率或随机路径逐位相同。所有增量均以本轮同运行分支计算。")
    add(f"本组 {presence['total_points']:,} 个原点中，评价有效 {presence['evaluated_points']:,}、忽略 {presence['ignored_points']:,}；真实目标覆盖 Base {presence['base_present_count']}/12、Novel {presence['novel_present_count']}/45 类，主指标仍按固定分母计算。")
    add()
    add("## 四、逐点纠损与方向")
    add()
    add("主臂 marginal_entropy 相对同运行各对照的纠正、损伤及方向由封存评价汇总给出，仅针对有效评价点；全部原点改变包含忽略点。净纠正可由 cm 对角线差交叉核验，但两份普通 cm 不能单独重建纠正/损伤各自的逐点配对。")
    add()
    add("| 对照 | 全部原点改变 | 有效点改变 | 纠正 | 损伤 | 净纠正 | Novel→Base | Base→Novel |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, _ in refs:
        t = comps[key]["transition"]
        add(f"| {key[3:]} | {t['changed_all_points']:,} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | {t['net_corrected']:+,} | {t['novel_to_base']:,} | {t['base_to_novel']:,} |")
    add()
    t = comps["vs_source"]["transition"]
    add(f"对 source：纠正 {t['corrected']:,}、损伤 {t['damaged']:,}、净纠正 {t['net_corrected']:+,}；Novel→Base 较相反方向多 {t['novel_to_base']-t['base_to_novel']:,} 个有效点，与 cm 的 Base 预测列净增一致。净正确数为正而 HM 为负并不矛盾：HM 基于类别宏平均及交并集，不由正确点总数直接决定。方向偏移不能独立证明类别损益的全部原因。")
    add()
    add("## 五、逐房间 HM")
    add()
    add("每个房间依旧用固定 57 类、union=0 计 0；房间 HM 不能简单平均代替累计 cm 的 HM。Δ为主臂减 source，纠损来自同运行评价汇总。")
    add()
    add("| 场景 | source | zero | half | vote | mean | marginal | repeat | Δ对 source | 纠正/损伤/净纠正 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        r = room[i]
        t = result["per_scene"][scene]["branches"]["marginal_entropy"]["comparisons"]["vs_source"]["transition"]
        add(f"| {scene} | " + " | ".join(f"{x['hm']:.3f}" for x in r)
            + f" | {r[5]['hm']-r[0]['hm']:+.3f} | {t['corrected']:,}/{t['damaged']:,}/{t['net_corrected']:+,} |")
    add()
    add("## 六、逐类累计 IoU")
    add()
    add("各列由各分支的累计 cm 重新计算；`目标点`来自同一评价口径，0 个目标点仍可能有误预测。类别原名括号保留为数据集标识，Δ为 marginal 相对 source 的百分点。")
    add()
    add("| 类别索引 | 组 | 类别 | 目标点 | source | zero | half | vote | mean | marginal | repeat | Δ主臂 |")
    add("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, name in enumerate(result["class_names"]):
        add(f"| {i} | {'Base' if i < 12 else 'Novel'} | {ZH[i]}（{name}） | {aggregate[0]['target'][i]:,} | "
            + " | ".join(f"{m['iou'][i]:.3f}" for m in aggregate)
            + f" | {aggregate[5]['iou'][i]-aggregate[0]['iou'][i]:+.3f} |")
    add()
    add("## 七、逐次去一房间的累计 HM")
    add()
    add("逐行从七支累计 cm 各减去对应房间，再对其余 11 房间重算固定类别分母 HM；末列是主臂减 source。此为既有预测的描述性敏感性分析，不是重训练、重新适配、选模型或独立验证。")
    add()
    add("| 去掉场景 | source | zero | half | vote | mean | marginal | repeat | Δ对 source |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, scene in enumerate(scenes):
        r = leave[i]
        add(f"| {scene} | " + " | ".join(f"{x['hm']:.6f}" for x in r) + f" | {r[5]['hm']-r[0]['hm']:+.6f} |")
    lo, hi = int(np.argmin(loo_d)), int(np.argmax(loo_d))
    add()
    add(f"主臂相对 source 的剩余累计 ΔHM 为正 {pos_loo}/12 次；范围 {loo_d[lo]:+.6f}（去掉 {scenes[lo]}）至 {loo_d[hi]:+.6f}（去掉 {scenes[hi]}），不是所去房间的独立因果贡献。")
    add()
    add("## 八、重放、成本与核验范围")
    add()
    add(f"- 原运行封存 checks 对 12/12 场景记录 stat view0/source、可微 source/source、zero/source 的最大概率差均为 0 且 argmax 差均为 0；三个目标臂各两视图的重放也均为最大差 0、argmax 差 0。主臂梯度范数范围 {min(grad_norm):.6f}～{max(grad_norm):.6f}；各场景记录模型/RNG/增强状态恢复，13 个 BN1d、66 个 LN、158 个梯度张量。这些是原运行的记录，不是本次重新执行模型。")
    add(f"- 本地完整 source/zero 标签 12/12 逐点一致、每房间 16 点概率样本一致。完整概率及视图统计未取回，故不能在本地独立重算全概率一致性或重放；12 个概率和 12 个视图统计大文件均未核哈希。prediction seal 总 75 项，本地 **51/51** 项核同；evaluation seal **2/2** 项核同，相关 summary、输入、协议和 manifest 链接一致。预测 seal：`{phash}`；评价 seal：`{ehash}`。")
    add(f"- 全七支开发实验耗时 {pred_summary['elapsed_seconds']:.3f} 秒；评价内部 {result['elapsed_seconds']:.3f} 秒，评价 summary 端到端 {eval_summary['elapsed_seconds']:.3f} 秒，是一次评价的两个计时范围，不能相加。视图统计分片数：view0 {fragments['view0']}、rotate90 {fragments['rotate90']}、repeat0 {fragments['repeat0']}；不同视图分片数不同。")
    add(f"- 全消融理论计算结构为 17 次整场景前向、8 次反向，包含独立 source、三视图统计、zero/half 和三个目标臂，另有状态审计与保存。单条 marginal 部署不另跑独立源参考时是两次统计前向 + 两次梯度重放前向/反向 + 一次最终前向，即 5F2B；若保留独立工程参考则为 6F2B。不能据遍数或整轮消融耗时直接宣称部署延迟倍数。")
    add(f"- 峰值 allocated {cost['peak_allocated_bytes']:,} B（{cost['peak_allocated_bytes']/2**30:.2f} GiB）、reserved {cost['peak_reserved_bytes']:,} B（{cost['peak_reserved_bytes']/2**30:.2f} GiB），二者不能相加。七支逐房间 cm 求和等于累计 cm，各类 IoU 和 B/N/H 均与封存评价核同；纠损方向只按评价配对记录表述，不对原源码或远端大文件做扩展审计。")
    add()
    add("本地复算：`python -I memo_adaptation/make_report.py`。")
    REPORT.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print(f"Prediction 51/51 local; 24 large files absent; evaluation 2/2; wrote {REPORT}")
    print("HM: " + ", ".join(f"{b}={aggregate[i]['hm']:.6f}" for i, b in enumerate(BRANCHES)))
    print(f"Room positive={pos_room}/12; leave-one-room positive={pos_loo}/12")


if __name__ == "__main__":
    main()
