"""仅从已下载、已审计的训练产物生成章节成本表；标准库、无SSH/CUDA/训练。

默认输出 thesis/training_costs_v1/。先完成所有核验，再独占创建输出目录。
不反序列化 checkpoint；实际文件字节哈希必须与完整张量审计和registry一致。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics

ROOT = Path(__file__).resolve().parents[1]
MAIN_CANDIDATES = ("B2_ORTH", "LF0", "LF01")
ABLATION_CANDIDATES = ("B2_ORTH", "LF0", "LF01", "B1", "A1", "LR0", "LF1")
SEEDS = (20261106, 20261107)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def without(value, key):
    return {k: v for k, v in value.items() if k != key}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def self_hash(value, field):
    require(value.get(field) == digest(without(value, field)), "canonical自哈希不符: " + field)


class Inputs:
    def __init__(self):
        self.ledger = {}

    def track(self, path):
        path = Path(path).resolve()
        require(path.is_file(), "缺少本地产物: " + str(path))
        record = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)
        old = self.ledger.setdefault(str(path), record)
        require(old == record, "输入在汇总期间变化: " + str(path))
        return record

    def read(self, path):
        self.track(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))


def by_id(rows, field="id"):
    result = {r[field]: r for r in rows}
    require(len(result) == len(rows), "重复条目: " + field)
    return result


def stats(values):
    values = list(values)
    require(values and all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in values), "无效成本值")
    return dict(n=len(values), mean=statistics.mean(values), min=min(values), max=max(values), sum=sum(values))


def status_time(inputs, path):
    value = inputs.read(path)
    require(value["status"] == "completed" and value["returncode"] == 0, "阶段未成功完成")
    seconds = value["elapsed_seconds"]
    require(seconds > 0 and math.isclose(seconds, value["finished_unix"] - value["started_unix"], abs_tol=1e-6), "阶段时间不一致")
    return seconds


def stage_costs(inputs, directory, label, audit):
    audited = audit["bundles"][label]
    for filename, expected in audited["artifact_file_sha256"].items():
        require(Path(filename).name == filename, "非法审计文件名")
        require(inputs.track(directory / filename)["sha256"] == expected, "summary/registry/progress字节哈希不符: " + label + "/" + filename)
    summary, registry = inputs.read(directory / "training_summary.json"), inputs.read(directory / "models.json")
    self_hash(summary, "summary_sha256")
    self_hash(registry, "manifest_sha256")
    require(summary["status"] == registry["status"] == "complete", "训练阶段未完成")
    require(summary["summary_sha256"] == audited["summary_sha256"] and registry["manifest_sha256"] == audited["models_manifest_sha256"], "汇总与交付审计不一致")
    require(summary["models_file_sha256"] == sha(directory / "models.json") and summary["models_manifest_sha256"] == registry["manifest_sha256"], "汇总注册表绑定不符")
    download = inputs.read(directory.parent / "audits" / ("main_download_v1.json" if label == "main" else "ablation_download_v1.json"))
    self_hash(download, "report_sha256")
    require(download["passed"] is True and download["summary_file_sha256"] == sha(directory / "training_summary.json")
            and download["registry_file_sha256"] == sha(directory / "models.json"), "下载验证与本地文件不符")
    wall = status_time(inputs, directory / "status.json")
    require(wall == download["stage_wall_seconds"], "下载记录阶段耗时不符")
    models, proofs, listed = by_id(registry["models"]), by_id(audited["models"]), by_id(summary["runs"])
    candidates = MAIN_CANDIDATES if label == "main" else ABLATION_CANDIDATES
    expected = {"%s_k%d_trial%d_seed%d" % (c, k, t, s) for c in candidates
                for k in ((1, 5) if label == "main" else (5,))
                for t in (range(1, 6) if label == "main" else (1,)) for s in SEEDS}
    require(set(models) == set(proofs) == set(listed) == expected, "候选/shot/trial/seed覆盖不精确")
    require(summary["completed"] == summary["total"] == len(expected), "完成数不符")
    require({p.name for p in directory.glob("head_*.pth")} == {"head_" + mid + ".pth" for mid in expected}, "checkpoint集合不符")
    require({p.name for p in directory.glob("result_*.json")} == {"result_" + mid + ".json" for mid in expected}, "result集合不符")
    rows = []
    for mid in sorted(models):
        model, proof, declared = models[mid], proofs[mid], listed[mid]
        result_path, checkpoint_path = directory / ("result_" + mid + ".json"), directory / ("head_" + mid + ".pth")
        r = inputs.read(result_path)
        self_hash(r, "result_sha256")
        cp = inputs.track(checkpoint_path)
        require(inputs.ledger[str(result_path.resolve())]["sha256"] == proof["result_file_sha256"], "实际result字节不符: " + mid)
        require(r["result_sha256"] == proof["result_sha256"] == model["result_sha256"] == declared["result_sha256"], "result哈希链不符")
        require(cp["sha256"] == proof["checkpoint_sha256"] == model["checkpoint_sha256"] == r["checkpoint_sha256"] == declared["checkpoint_sha256"], "实际checkpoint字节不符: " + mid)
        require(r["checkpoint"] == checkpoint_path.name == PurePosixPath(model["checkpoint"]).name, "checkpoint映射不符")
        require(r["status"] == "complete" and r["model_id"] == mid and r["run_identity_sha256"] == digest(r["run_identity"]), "run身份错误")
        for key in ("candidate", "role", "shot", "trial", "seed", "head_type"):
            require(r[key] == model[key], "模型身份不符: " + key)
        for key in ("head_sha256", "frozen_base_sha256", "initial_head_sha256"):
            require(r[key] == model[key] == proof[key], "张量审计绑定不符: " + key)
        require(proof["actual_tensor_hashes_verified"] is True and proof["replayed_sampling_verified"] is True, "缺少完整张量/采样审计")
        identity, train = r["run_identity"], r["training"]
        require(identity["binding"] == summary["binding"] and identity["candidate"] == proof["candidate_config"], "spec/代码绑定不符")
        require(train["steps"] == model["steps"] == proof["steps"] == declared["steps"] == 18 * model["shot"] * 10, "优化步数不符")
        require(train["exposure"] == proof["exposure"] and set(train["exposure"].values()) == {10}
                and len(train["exposure"]) == train["entry_count"] == model["shot"] * 18, "支持曝光不符")
        require(train["sampling_fingerprint"] == proof["sampling_fingerprint"] and train["cache_sha256"] == proof["cache_sha256"], "采样/缓存审计不符")
        require(train["checks"] == declared["checks"] and all(v is True for v in train["checks"].values()), "训练检查不通过")
        counts = train["parameter_counts"]
        require(counts["backbone_loaded"] is False and set(counts["by_parameter"]) == set(proof["tensor_sha256"]), "参数清单与实际张量审计不符")
        total = sum(p["numel"] for p in counts["by_parameter"].values())
        learned = sum(p["numel"] for p in counts["by_parameter"].values() if p["requires_grad"])
        require(total == counts["total"] and learned == counts["trainable"] and total - learned == counts["frozen_source_head"], "参数数量算术不符")
        require(counts["frozen_source_head"] == 134400 and learned == (4626 if model["head_type"] == "linear" else 135936), "参数规模与既定头类型不符")
        opt, whole = train["elapsed_seconds"], r["elapsed_seconds"]
        require(math.isfinite(opt) and math.isfinite(whole) and 0 < opt <= whole, "run耗时不符")
        peak = r["peak_memory"]
        require(set(peak) == {"cuda_allocated_bytes", "cuda_reserved_bytes"}
                and all(type(x) is int and x >= 0 for x in peak.values()), "缺少训练峰值")
        rows.append(dict(stage=label, id=mid, candidate=model["candidate"], role=model["role"], shot=model["shot"],
            trial=model["trial"], seed=model["seed"], head_type=model["head_type"], steps=train["steps"],
            optimization_seconds=opt, whole_run_seconds=whole,
            peak_allocated_bytes=peak["cuda_allocated_bytes"], peak_reserved_bytes=peak["cuda_reserved_bytes"],
            trainable_new_head_parameters=learned, all_head_parameters=total, frozen_source_head_parameters=total - learned,
            checkpoint_bytes=cp["bytes"], checkpoint_sha256=cp["sha256"], head_sha256=model["head_sha256"],
            source_tensor_sha256=model["frozen_base_sha256"], result_sha256=r["result_sha256"],
            result_file_sha256=inputs.ledger[str(result_path.resolve())]["sha256"],
            result_path=str(result_path.resolve()), checkpoint_path=str(checkpoint_path.resolve())))
    steps = sum(r["steps"] for r in rows)
    require(steps == audited["expected_optimizer_steps"] == download["optimizer_steps"], "阶段累计步数不符")
    info = dict(stage=label, runs=len(rows), optimizer_steps=steps, stage_wall_seconds=wall,
        runner_elapsed_seconds=summary["elapsed_seconds"], optimization_seconds_sum=sum(r["optimization_seconds"] for r in rows),
        whole_run_seconds_sum=sum(r["whole_run_seconds"] for r in rows), checkpoint_bytes_sum=sum(r["checkpoint_bytes"] for r in rows),
        stage_status_path=str((directory / "status.json").resolve()), summary_path=str((directory / "training_summary.json").resolve()))
    require(info["whole_run_seconds_sum"] <= info["runner_elapsed_seconds"] <= wall, "阶段/run计时关系异常")
    return rows, info, models


def group_costs(rows, candidates, shots, trials):
    output = []
    keys = ("optimization_seconds", "whole_run_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "checkpoint_bytes")
    for c in candidates:
        for k in shots:
            group = [r for r in rows if r["candidate"] == c and r["shot"] == k]
            require(len(group) == len(trials) * len(SEEDS) and {(r["trial"], r["seed"]) for r in group}
                    == {(t, s) for t in trials for s in SEEDS}, "分组样本覆盖不符")
            entry = dict(candidate=c, shot=k, runs=len(group), trials=list(trials), seeds=list(SEEDS),
                steps_per_run=18 * k * 10, statistics={key: stats(r[key] for r in group) for key in keys},
                model_ids=[r["id"] for r in group])
            for key in ("trainable_new_head_parameters", "all_head_parameters", "frozen_source_head_parameters", "head_type"):
                values = {r[key] for r in group}
                require(len(values) == 1, "同候选参数量/结构不一致")
                entry[key] = values.pop()
            output.append(entry)
    return output


def supporting_costs(inputs, evidence, local):
    cache_status = local / "cache/status.json"
    extension = status_time(inputs, cache_status)
    cache_audit_path = local / "audits/trial_cache_delivery_v1.json"
    cache_audit = inputs.read(cache_audit_path)
    require(cache_audit["status"] == "passed" and cache_audit["statistics"]["registered_entries"] == 540, "缓存扩展未通过审计")
    old_status = evidence / "remote_cache04_completed/stage_status.json"
    old_time = status_time(inputs, old_status)
    old_manifest_path = evidence / "remote_cache04_completed/cache_manifest.json"
    old_manifest = inputs.read(old_manifest_path)
    require(old_manifest["status"] == "complete" and len(old_manifest["entries"]) == 90
            and old_manifest["cache_identity_sha256"] == digest(old_manifest["identity"]), "首轮缓存身份错误")
    old_session = sum(s["elapsed_seconds"] for s in old_manifest["sessions"])
    dev_path = evidence / "remote_development01/development_summary.json"
    dev = inputs.read(dev_path)
    self_hash(dev, "summary_sha256")
    require(dev["status"] == "complete" and dev["completed"] == dev["total"] == 48 and len(dev["runs"]) == 48, "48run开发未完成")
    dev_status = evidence / "remote_development01/stage_status.json"
    dev_wall = status_time(inputs, dev_status)
    linear_path = evidence / "remote_linear_development01/summary.json"
    linear = inputs.read(linear_path)
    self_hash(linear, "summary_sha256")
    require(linear["status"] == "complete" and linear["completed"] == linear["total"] == 36
            and len(linear["runs"]) == 36 and linear["binding"]["reference_summary_sha256"] == dev["summary_sha256"], "36run开发证据不符")
    rows = [dict(id="initial_support_cache", label="首轮90条支持缓存", stage_wall_seconds=old_time,
                 runner_elapsed_seconds=old_session, runs=None, scope="包含冻结骨干前向；后续扩展复用这90对，不重新当作406新增对",
                 sources=[str(old_status.resolve()), str(old_manifest_path.resolve())]),
            dict(id="support_cache_extension", label="十组支持缓存扩展", stage_wall_seconds=extension,
                 runner_elapsed_seconds=None, runs=None, statistics=cache_audit["statistics"],
                 scope="540条注册支持、496唯一tuple；90旧tuple复用、406新增抽取；阶段包含骨干前向、复用、写入与验证",
                 sources=[str(cache_status.resolve()), str(cache_audit_path.resolve())]),
            dict(id="prototype_development", label="原型开发48run", stage_wall_seconds=dev_wall,
                 runner_elapsed_seconds=dev["elapsed_seconds"], runs=48, scope="支持内部训练及留出评分，不是正式全支持训练",
                 sources=[str(dev_status.resolve()), str(dev_path.resolve())]),
            dict(id="linear_development", label="线性开发36run", stage_wall_seconds=None,
                 runner_elapsed_seconds=linear["elapsed_seconds"], runs=36,
                 scope="仅有本地summary执行器计时；无独立阶段status，不冒称进程阶段墙钟；含支持留出评分",
                 sources=[str(linear_path.resolve())])]
    return rows, linear["summary_sha256"]


def fmt_range(value, divisor=1., digits=4):
    return ("{:.%df} [{:.%df}, {:.%df}]" % (digits, digits, digits)).format(value["mean"] / divisor,
                                                                       value["min"] / divisor, value["max"] / divisor)


def link(path, label):
    return "[%s](%s)" % (label, Path(path).as_posix())


def markdown(report, json_path):
    lines = ["# 已完成训练的章节成本表", "", "本表来自本地已下载的真实训练产物。先验证完整训练交付审计的PASS与自哈希，"
        "再验证两阶段summary/registry/progress字节哈希和全部74份result/checkpoint实际文件哈希。未重新训练、未访问SSH/GPU，未读取query GT。", "",
        "主表每个候选×shot为五个支持trial×两个seed，共10run；消融仅5-shot/trial1×两个seed，共2run。范围是观测最小值–最大值，"
        "不是置信区间，也不表示不同trial拥有独立query集。", "", "## 计时与显存口径", "",
        "- 优化段取 `training.elapsed_seconds`：优化循环及训练末端冻结/缓存核验的墙钟，不是纯GPU kernel时间。",
        "- 整个run取 `result.elapsed_seconds`：包含新头初始化、训练、最终checkpoint写入与字节核验；不包含共享缓存加载/身份预检，也不包含最后result JSON提交。",
        "- 阶段墙钟取 `status.elapsed_seconds`；另列summary执行器计时。单run合计与整个进程墙钟不相同，不能相加重复计费。",
        "- allocated/reserved是每次已缓存特征头训练的进程PyTorch CUDA峰值；MiB=2^20字节。reserved受分配器保留内存影响。"
        "训练中未加载或前向源骨干，因此这些数不是包含骨干的端到端显存峰值，也不是整卡占用。",
        "- 冻结源头仍用于源12类logits计算；所有head参数只含该源头及新增头，不含骨干。", ""]
    def add_tables(title, groups, description):
        lines.extend(["## " + title, "", description, "", "时间单位为秒，展示均值 [最小值, 最大值]。", "",
            "| 候选 | shot | run数 | 每run步数 | 优化段耗时 | 整个run耗时 |",
            "|---|---:|---:|---:|---:|---:|"])
        for g in groups:
            s = g["statistics"]
            lines.append("| %s | %d | %d | %d | %s | %s |" % (g["candidate"], g["shot"], g["runs"], g["steps_per_run"],
                fmt_range(s["optimization_seconds"]), fmt_range(s["whole_run_seconds"])))
        lines.extend(["", "显存展示每run峰值的均值 [最小值, 最大值]；checkpoint为实际文件字节数，未按张量数量估算。", "",
            "| 候选 | shot | allocated峰值 MiB | reserved峰值 MiB | 新头可训练参数 | 全部head参数 | checkpoint字节均值 [最小,最大] |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for g in groups:
            s = g["statistics"]
            lines.append("| %s | %d | %s | %s | %s | %s | %s |" % (g["candidate"], g["shot"],
                fmt_range(s["peak_allocated_bytes"], 1048576., 2), fmt_range(s["peak_reserved_bytes"], 1048576., 2),
                format(g["trainable_new_head_parameters"], ","), format(g["all_head_parameters"], ","), fmt_range(s["checkpoint_bytes"], digits=1)))
        lines.append("")
    add_tables("主比较：三候选×两种shot", report["main_groups"], "每行覆盖trial1–5及seed20261106/20261107，共10run；不选择最快trial/seed。")
    add_tables("消融：七候选、仅5-shot/trial1", report["ablation_groups"], "每行只覆盖同一个trial的两个seed；这不是五trial统计，不可作为跨支持抽样稳定性范围。")
    lines.extend(["## 已经消耗的正式训练计算", "", "| 阶段 | 实际run | optimizer步数 | 进程阶段墙钟/s | summary执行器/s | 优化段合计/s | 整个run合计/s |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for s in report["stages"]:
        lines.append("| %s | %d | %d | %.4f | %.4f | %.4f | %.4f |" % ("主比较" if s["stage"] == "main" else "消融",
            s["runs"], s["optimizer_steps"], s["stage_wall_seconds"], s["runner_elapsed_seconds"], s["optimization_seconds_sum"], s["whole_run_seconds_sum"]))
    totals = report["totals"]
    lines.extend(["", "两阶段实际执行 **74run、45,000 optimizer steps**，阶段墙钟合计 **%.4f秒**。" % totals["actual_stage_wall_seconds"], "",
        "其中6个5-shot/trial1模型在两阶段各训练一次，额外重复执行共5,400步；它们最终张量一致，但真实计算已经发生。"
        "**68 unique仅是去重后的模型资产数**，不能删除重复run后把39,600步宣称为本次实际训练消耗。",
        "", "74份checkpoint实际总字节为 **%s**。相同冻结源头的134,400个参数被随各模型重复序列化，"
        "这属于磁盘保存重复，不会增加任何单个模型的可训练参数。原型新头135,936个可训练参数、全部head270,336个；"
        "线性新头4,626个可训练参数、全部head139,026个。" % format(totals["actual_checkpoint_bytes"], ","), "",
        "## 单列的缓存和开发成本", "", "这些成本被排除在上面的正式cached-head训练时间之外，但研究总成本不能忽略它们。", "",
        "| 阶段 | 进程阶段墙钟/s | 执行器/会话计时/s | 计时范围与来源 |", "|---|---:|---:|---|"])
    for item in report["supporting_costs"]:
        stage = "未取得独立stage记录" if item["stage_wall_seconds"] is None else "%.4f" % item["stage_wall_seconds"]
        runner = "—" if item["runner_elapsed_seconds"] is None else "%.4f" % item["runner_elapsed_seconds"]
        sources = "；".join(link(p, Path(p).parent.name + "/" + Path(p).name) for p in item["sources"])
        lines.append("| %s | %s | %s | %s；%s |" % (item["label"], stage, runner, item["scope"], sources))
    lines.extend(["", "两次缓存阶段墙钟合计 %.4f秒（约%.2f分钟），只表示记录到的阶段耗时，不换算为GPU利用率或GPU计算小时。"
        "首轮90条旧缓存与本轮406条新增抽取分别记账；复用不意味着此前抽取免费。"
        % (totals["support_cache_stage_seconds"], totals["support_cache_stage_seconds"] / 60), "",
        "## 尚未纳入的结果", "", "| 项目 | 状态 |", "|---|---|",
        "| 三个真实单模型、固定三场景的推理时间/吞吐 | 待测 |",
        "| 包含源骨干的单模型端到端推理显存峰值 | 待测，不能使用上表head训练峰值替代 |",
        "| 正式68模型的最终完整query评分 | 待测；本成本表没有精度/HM结论 |", "",
        "## 核验与可复现入口", "", link(report["evidence"]["training_audit"], "完整训练交付审计") +
        " 的自哈希为 `" + report["evidence"]["audit_sha256"] + "`，本地核对了60+14份实际checkpoint和result。",
        "", "checkpoint仅作字节读取和哈希，本脚本不执行pickle、不导入训练/下载目录代码；完整张量、采样重放与冻结源核验"
        "由已验证PASS且字节绑定的训练交付审计提供。参数数目直接取真实result，并核对逐参数求和与审计张量名称。",
        "", "JSON保留全部74run的原始成本、精确数值、分组样本、每个输入文件哈希以及6个重复模型。",
        "", link(json_path, "机器可读成本与证据JSON"), "", "本表生成脚本SHA256：`" + report["generator_sha256"] + "`。", ""])
    return "\n".join(lines)


def build(input_root, evidence_root):
    inputs = Inputs()
    audit_path = input_root / "audits/training_delivery_audit_v1.json"
    audit = inputs.read(audit_path)
    self_hash(audit, "audit_sha256")
    require(audit["schema"] == "cross_domain_training_delivery_audit_v1" and audit["passed"] is True
            and audit["status"] == "complete" and audit["audited_models"] == 74
            and all(v is True for v in audit["checks"].values()), "完整训练审计未PASS")
    rows, stages, registries = [], [], {}
    for label, folder in (("main", "train_main"), ("ablation", "train_ablation")):
        rr, info, registry = stage_costs(inputs, input_root / folder, label, audit)
        rows.extend(rr)
        stages.append(info)
        registries[label] = registry
    main, ablation = registries["main"], registries["ablation"]
    repeated = sorted(set(main) & set(ablation))
    require((len(main), len(ablation), len(repeated), len(set(main) | set(ablation))) == (60, 14, 6, 68), "去重覆盖不符")
    require({x["id"] for x in audit["coverage"]["repeated_models"]} == set(repeated), "重复模型审计不符")
    for mid in repeated:
        require(main[mid]["head_sha256"] == ablation[mid]["head_sha256"], "两阶段重复模型张量不同")
    merged_path = input_root / "registry/models.json"
    merged = inputs.read(merged_path)
    self_hash(merged, "manifest_sha256")
    require(merged["status"] == "complete" and merged["schema"] == "cross_domain_frozen_heads_v1", "合并注册表未完成")
    unique = by_id(merged["models"])
    require(set(unique) == set(main) | set(ablation), "合并注册表不是68unique")
    for mid, row in unique.items():
        require(row == (main[mid] if mid in main else ablation[mid]), "合并注册表行不对应实际产物")
    require({x["file_sha256"] for x in merged["source_registries"]} == {
        sha(input_root / "train_main/models.json"), sha(input_root / "train_ablation/models.json")}, "合并注册表来源字节不符")
    supporting, selected_hash = supporting_costs(inputs, evidence_root, input_root)
    require(selected_hash == audit["inputs"]["selected_from_development"], "开发选择summary不是实际绑定来源")
    require(sum(r["steps"] for r in rows) == 45000, "实际总步数不是45000")
    total_cache = sum(s["stage_wall_seconds"] for s in supporting if s["id"] in ("initial_support_cache", "support_cache_extension"))
    report = dict(schema="thesis_training_costs_v1", status="complete", generator_sha256=sha(__file__),
        evidence=dict(training_audit=str(audit_path.resolve()), audit_sha256=audit["audit_sha256"],
            merged_registry=str(merged_path.resolve()), merged_registry_sha256=merged["manifest_sha256"]),
        checks=dict(training_audit_pass_and_selfhash=True, all_summary_registry_bytes_verified=True,
            all_74_checkpoint_and_result_bytes_verified=True, all_result_selfhashes_verified=True,
            exact_main_and_ablation_coverage=True, parameter_counts_checked=True, duplicate_models_retained_in_actual_cost=True,
            no_gpu_no_ssh_no_training=True, no_checkpoint_deserialization=True),
        units=dict(time="seconds", memory="bytes (Markdown MiB=2^20 bytes)", checkpoint="actual file bytes", parameters="scalar parameter count"),
        stages=stages, main_groups=group_costs([r for r in rows if r["stage"] == "main"], MAIN_CANDIDATES, (1, 5), range(1, 6)),
        ablation_groups=group_costs([r for r in rows if r["stage"] == "ablation"], ABLATION_CANDIDATES, (5,), (1,)),
        totals=dict(actual_runs=74, unique_model_assets=68, repeated_runs=6, repeated_model_ids=repeated,
            actual_optimizer_steps=45000, repeated_optimizer_steps=5400, unique_asset_optimizer_steps_not_actual_cost=39600,
            actual_stage_wall_seconds=sum(s["stage_wall_seconds"] for s in stages),
            actual_optimization_seconds=sum(r["optimization_seconds"] for r in rows),
            actual_whole_run_seconds=sum(r["whole_run_seconds"] for r in rows),
            actual_checkpoint_bytes=sum(r["checkpoint_bytes"] for r in rows), support_cache_stage_seconds=total_cache),
        supporting_costs=supporting, pending=dict(single_model_inference="待测", end_to_end_backbone_peak_memory="待测", final_query_scores="待测"),
        scope=dict(backbone_forward_in_head_training=False, head_peak_is_end_to_end=False,
            optimizer_timer_is_pure_kernel=False, whole_run_timer_is_stage_wall=False,
            shared_source_serialization_adds_trainable_parameters=False, ablation_has_five_trials=False,
            cross_trial_supports_are_independent_query_sets=False), runs=rows,
        input_files=sorted(inputs.ledger.values(), key=lambda r: r["path"]))
    report["report_sha256"] = digest(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "evidence/round2_confirmation_v1")
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "evidence")
    parser.add_argument("--out", type=Path, default=ROOT / "thesis/training_costs_v1")
    args = parser.parse_args()
    require(not args.out.exists(), "拒绝覆盖成本目录，请使用新的输出目录")
    report = build(args.input.resolve(), args.evidence_root.resolve())
    json_path = args.out.resolve() / "training_costs.json"
    md = markdown(report, json_path)
    args.out.mkdir(parents=True, exist_ok=False)
    with json_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with (args.out / "训练成本表.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(md)
    print(json.dumps(dict(status=report["status"], out=str(args.out.resolve()), report_sha256=report["report_sha256"],
        verified_input_files=len(report["input_files"]), main_groups=len(report["main_groups"]),
        ablation_groups=len(report["ablation_groups"]), totals=report["totals"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
