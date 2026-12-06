"""已完成68模型共享预测的只读metadata成本汇总；仅标准库，无GT/NPZ/SSH/GPU。

先完整核验metadata链，再独占创建thesis/prediction_costs_v1/两个输出。
场景顺序与本地官方val split核对；计时口径源码只作字节哈希，不导入执行。
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
MAIN_CANDIDATES = ("B2_ORTH", "LF0", "LF01")
EXTRA_CANDIDATES = ("B1", "A1", "LR0", "LF1")
SEEDS = (20261106, 20261107)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def self_hash(value, field):
    require(value.get(field) == digest({k: v for k, v in value.items() if k != field}), "自哈希错误: " + field)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_string(value, name):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "非法SHA256: " + name)


def positive_int(value, name):
    require(type(value) is int and value > 0, "非法正整数: " + name)


def nonnegative(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "非法计时/峰值: " + name)


class Inputs:
    def __init__(self):
        self.files = {}

    def track(self, path):
        path = Path(path).resolve()
        require(path.is_file(), "缺少输入: " + str(path))
        record = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))
        require(self.files.setdefault(str(path), record) == record, "输入在读取期间改变")
        return record

    def read(self, path):
        self.track(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))


def expected_models():
    result = {}
    for c in MAIN_CANDIDATES:
        for k in (1, 5):
            for t in range(1, 6):
                for s in SEEDS:
                    result["%s_k%d_trial%d_seed%d" % (c, k, t, s)] = (c, k, t, s)
    for c in EXTRA_CANDIDATES:
        for s in SEEDS:
            result["%s_k5_trial1_seed%d" % (c, s)] = (c, 5, 1, s)
    return result


def distribution(values):
    values = list(values)
    return dict(n=len(values), sum=sum(values), mean=statistics.mean(values), min=min(values), max=max(values))


def build(root, input_dir):
    inputs = Inputs()
    manifest_path, status_path = input_dir / "manifest.json", input_dir / "status.json"
    manifest, status = inputs.read(manifest_path), inputs.read(status_path)
    self_hash(manifest, "manifest_sha256")
    require(manifest["schema"] == "cross_domain_frozen_predictions_v1" and manifest["status"] == "complete"
        and manifest["query_gt_loaded"] is False and manifest["frozen_verified"] is True, "预测完成/冻结/GT声明不成立")
    identity = manifest["identity"]
    require(manifest["identity_sha256"] == digest(identity), "prediction identity不符")
    registry = identity["registry"]
    self_hash(registry, "manifest_sha256")
    require(registry["schema"] == "cross_domain_frozen_heads_v1" and registry["status"] == "complete"
        and digest(registry) == identity["registry_sha256"], "注册表身份不符")
    local_registry_path = input_dir.parent / "registry/models.json"
    require(inputs.read(local_registry_path) == registry and sha(local_registry_path) == identity["registry_file_sha256"], "本地68模型注册表与正式预测不同")
    expected = expected_models()
    models = registry["models"]
    model_ids = [row["id"] for row in models]
    require(len(model_ids) == len(set(model_ids)) == 68 and set(model_ids) == set(expected), "不是固定68模型集合")
    lookup = {r["id"]: r for r in models}
    for r in models:
        require((r["candidate"], r["shot"], r["trial"], r["seed"]) == expected[r["id"]], "模型身份字段不符")
        require(r["frozen_base_sha256"] == registry["frozen_base_sha256"] and r["steps"] == r["shot"] * 18 * 10, "模型冻结源/训练预算不符")
        for key in ("head_sha256", "checkpoint_sha256", "cache_identity_sha256"):
            hash_string(r[key], key)
        if r["role"] != "baseline":
            base = lookup.get(r["baseline_id"], {})
            require(base.get("role") == "baseline" and all(base.get(k) == r[k] for k in ("shot", "trial", "seed", "cache_identity_sha256")), "baseline配对不符")
    require(identity["execution_variant"] == "shared_source_v1", "本表只适用于已登记共享前向")
    require(identity["head_binding"]["frozen_base_sha256"] == registry["frozen_base_sha256"]
        and set(identity["head_binding"]["checkpoints"]) == set(model_ids), "head binding覆盖不符")
    for key in ("source_state_sha256", "source_backbone_sha256", "recipe_sha256"):
        hash_string(identity[key], key)
    require(identity["gate"]["source_geometry_verified"] is True
        and identity["gate"]["new_methods_verified_by_old_gate"] is False, "几何gate声明不符")
    registration = identity["registration"]
    self_hash(registration, "manifest_sha256")
    require(registration["val_split_sha256"] == identity["val_split_sha256"], "val split绑定不符")
    old_root = root / "run_snapshots/verify04"
    val_path = old_root / "evidence/remote_registration_20261106/nvs_sem_val.txt"
    require(inputs.track(val_path)["sha256"] == identity["val_split_sha256"], "官方val列表字节不符")
    scenes = val_path.read_text(encoding="utf-8").splitlines()
    require(scenes == identity["scenes"] and len(scenes) == len(set(scenes)) == 50
        and all(re.fullmatch(r"[0-9a-f]{10}", s) for s in scenes), "50原始场景顺序不符")
    records = manifest["scenes"]
    require([r["scene"] for r in records] == scenes and [r["scene_index"] for r in records] == list(range(50)), "场景commit顺序不符")
    require({p.name for p in (input_dir / "scenes").glob("*.complete.json")} == {s + ".complete.json" for s in scenes}, "缺少/多余场景marker")
    protocol_path = old_root / "evidence/protocol_7plus18_candidate.json"
    protocol = inputs.read(protocol_path)
    self_hash(protocol, "protocol_sha256")
    require(sha(protocol_path) == identity["protocol_file_sha256"] and protocol["protocol_sha256"] == registry["protocol_sha256"], "protocol绑定错误")
    # Read only source bytes, never import prediction/Pointcept code.
    timing_sources = {
        "round2/run_frozen_head_predictions.py": root / "round2/run_frozen_head_predictions.py",
        "old/run_query_predictions.py": old_root / "run_query_predictions.py",
        "old/live_model.py": old_root / "live_model.py"}
    for key, path in timing_sources.items():
        require(inputs.track(path)["sha256"] == identity["code_sha256"][key], "计时口径源码与正式预测不同: " + key)
    shared_path = root / "round2/shared_head_forward.py"
    require(inputs.track(shared_path)["sha256"] == identity["sharedforward"]["files"]["shared_head_forward.py"]["sha256"], "共享head源码哈希不符")
    require(identity["numerics"]["head_chunk_points"] == 4096 and identity["numerics"]["columns"] == 30
        and identity["numerics"]["softmax"] == "torch.float32 CPU per4096 chunk", "数值口径不符")
    require(status["status"] == "completed" and status["returncode"] == 0
        and status["elapsed_seconds"] > 0 and math.isclose(status["elapsed_seconds"],
        status["finished_unix"] - status["started_unix"], abs_tol=1e-6), "stage未成功完成或墙钟错误")
    sessions = manifest["sessions"]
    require(len(sessions) == 1 and sessions[0]["reused_scenes"] == 0 and sessions[0]["predicted_scenes"] == 50, "会话有复用，不能直接当50场景新计算成本")
    for s in sessions:
        nonnegative(s["seconds"], "session seconds")
    rows, artifacts, first_checks = [], [], []
    cpu_by_model = {mid: 0. for mid in model_ids}
    for index, record in enumerate(records):
        scene = scenes[index]
        require(record["file"] == "scenes/" + scene + ".complete.json", "非法scene路径")
        path = input_dir / record["file"]
        require(path.resolve().parent == (input_dir / "scenes").resolve(), "scene路径越界")
        marker = inputs.read(path)
        require(sha(path) == record["sha256"], "scene文件SHA不符: " + scene)
        self_hash(marker, "marker_sha256")
        require(marker["schema"] == manifest["schema"] and marker["complete"] is True
            and marker["scene"] == scene and marker["scene_index"] == index
            and marker["identity_sha256"] == manifest["identity_sha256"]
            and marker["coverage_complete"] is True and marker["query_gt_loaded"] is False, "scene完成/身份/GT声明错误")
        require(marker["model_ids"] == model_ids and set(marker["predictions"]) == set(model_ids), "scene不是同序68model覆盖")
        positive_int(marker["num_raw_points"], "num_raw_points")
        require(set(marker["geometry_sha256"]) == {"coord", "color", "normal"}, "geometry hash字段不符")
        for key, value in marker["geometry_sha256"].items():
            hash_string(value, key)
        require(marker["preparation_metadata"]["seed"] == registry["feature_seed"] == 20261106, "场景准备seed变化")
        payload_bytes = 0
        for mid in model_ids:
            prediction = marker["predictions"][mid]
            require(prediction["file"] == "predictions/%s/%s.rawint64.npz" % (scene, mid), "prediction记录路径不符")
            hash_string(prediction["sha256"], "prediction record")
            positive_int(prediction["bytes"], "prediction bytes")
            require(prediction["num_raw_points"] == marker["num_raw_points"] and prediction["point_id_dtype"] == "int64"
                    and prediction["prediction_dtype"] in ("uint8", "int64"), "prediction点数/dtype记录错误")
            payload_bytes += prediction["bytes"]
            artifacts.append(dict(scene=scene, model_id=mid, **prediction))
        stats = marker["statistics"]
        require(set(stats["head_seconds"]) == set(model_ids) and
                stats["head_seconds_scope"] == "per-head CPU validation/softmax/index accumulation only", "CPU累加计时范围不同")
        for key in ("source_seconds", "shared_head_seconds", "shared_equivalence_seconds", "elapsed_seconds", "preparation_seconds", "total_seconds", "base_max_abs_error"):
            nonnegative(stats[key], key)
        positive_int(stats["backbone_forwards"], "backbone_forwards")
        hash_string(stats["shared_inputs_sha256"], "shared inputs")
        for mid, seconds in stats["head_seconds"].items():
            nonnegative(seconds, mid)
            cpu_by_model[mid] += seconds
        first = stats["shared_first_query_check"]
        if first is not None:
            require(first["device"] == "cuda:0" and type(first["points"]) is int and 0 < first["points"] <= 4096
                and first["model_ids"] == model_ids and first["logits_exact"] == {mid: True for mid in model_ids}
                and first["scene"] == scene and first["fragment"] == 1, "首次实际fragment全68logits不完全相同")
            hash_string(first["feature_sha256"], "first feature")
            first_checks.append(dict(scene_index=index, seconds=stats["shared_equivalence_seconds"], **first))
        else:
            require(stats["shared_equivalence_seconds"] == 0., "无等价性检查但存在该项计时")
        cpu = sum(stats["head_seconds"].values())
        infer_other = stats["elapsed_seconds"] - stats["source_seconds"] - stats["shared_head_seconds"] - stats["shared_equivalence_seconds"] - cpu
        scene_other = stats["total_seconds"] - stats["preparation_seconds"] - stats["elapsed_seconds"]
        require(infer_other >= -1e-6 and scene_other >= -1e-6, "嵌套计时算术不符")
        peaks = marker["peak_memory"]
        require(set(peaks) == {"cuda_allocated_bytes", "cuda_reserved_bytes", "process_peak_rss_bytes"}, "内存字段缺失")
        for k, v in peaks.items():
            positive_int(v, k)
        require(peaks["cuda_reserved_bytes"] >= peaks["cuda_allocated_bytes"], "CUDA reserved低于allocated")
        rows.append(dict(scene=scene, scene_index=index, raw_points=marker["num_raw_points"], models=68, artifacts=68,
            recorded_artifact_bytes=payload_bytes, backbone_forwards=stats["backbone_forwards"],
            preparation_seconds=stats["preparation_seconds"], source_seconds=stats["source_seconds"],
            shared_head_seconds=stats["shared_head_seconds"], cpu_accumulation_all_models_seconds=cpu,
            equivalence_seconds=stats["shared_equivalence_seconds"], infer_loop_seconds=stats["elapsed_seconds"],
            infer_loop_other_seconds=infer_other, scene_total_seconds=stats["total_seconds"],
            scene_outside_prepare_and_infer_seconds=scene_other, peak_memory=peaks,
            base_max_abs_error=stats["base_max_abs_error"], head_cpu_seconds=stats["head_seconds"],
            scene_file_sha256=record["sha256"], marker_sha256=marker["marker_sha256"], geometry_sha256=marker["geometry_sha256"],
            shared_inputs_sha256=stats["shared_inputs_sha256"]))
    require(len(first_checks) == 1 and first_checks[0]["scene_index"] == 0, "本次无复用，应仅在首场景首片段检查一次")
    require(len(artifacts) == len({a["file"] for a in artifacts}) == 3400, "3400 artifact记录不完整/重复")
    require(all(a["peak_memory"]["process_peak_rss_bytes"] <= b["peak_memory"]["process_peak_rss_bytes"] for a, b in zip(rows, rows[1:])), "进程累计RSS峰值不应下降")
    timing_names = ("preparation_seconds", "source_seconds", "shared_head_seconds", "cpu_accumulation_all_models_seconds",
        "equivalence_seconds", "infer_loop_seconds", "infer_loop_other_seconds", "scene_total_seconds", "scene_outside_prepare_and_infer_seconds")
    totals = {k: sum(r[k] for r in rows) for k in timing_names}
    session_seconds, wall = sessions[0]["seconds"], status["elapsed_seconds"]
    require(wall >= session_seconds >= totals["scene_total_seconds"], "stage/session/scene计时嵌套错误")
    totals.update(stage_wall_seconds=wall, manifest_session_seconds=session_seconds,
        stage_minus_manifest_session_seconds=wall - session_seconds,
        session_outside_scene_timers_seconds=session_seconds - totals["scene_total_seconds"],
        stage_outside_scene_timers_seconds=wall - totals["scene_total_seconds"])
    raw = sum(r["raw_points"] for r in rows)
    recorded_bytes = sum(a["bytes"] for a in artifacts)
    peaks = {k: max(r["peak_memory"][k] for r in rows) for k in rows[0]["peak_memory"]}
    report = dict(schema="thesis_shared_prediction_costs_v1", status="complete", generator_sha256=sha(__file__),
        checks=dict(manifest_selfhash=True, identity_hash=True, registry_selfhash_and_local_file=True,
            fixed_68_model_coverage=True, official_50_scene_order=True, all_scene_file_and_selfhashes=True,
            exact_3400_artifact_records=True, no_query_gt_declared=True, source_and_heads_frozen_declared=True,
            first_actual_fragment_all68_logits_exact=True, timing_source_bytes_match=True, local_payload_bytes_verified=False),
        evidence=dict(manifest_path=str(manifest_path.resolve()), manifest_file_sha256=sha(manifest_path),
            manifest_sha256=manifest["manifest_sha256"], identity_sha256=manifest["identity_sha256"],
            stage_status_path=str(status_path.resolve()), registry_file_sha256=identity["registry_file_sha256"],
            execution_variant=identity["execution_variant"], source_state_sha256=identity["source_state_sha256"],
            source_backbone_sha256=identity["source_backbone_sha256"], frozen_base_sha256=registry["frozen_base_sha256"],
            shared_forward_evidence_binding=identity["sharedforward"], code_sha256=identity["code_sha256"],
            timing_source_files={k: str(p.resolve()) for k, p in timing_sources.items()},
            shared_forward_source=str(shared_path.resolve()), official_val_split=str(val_path.resolve())),
        counts=dict(scenes=len(rows), models=len(models), raw_points_counted_once=raw, artifact_records=len(artifacts),
            model_point_predictions=sum(a["num_raw_points"] for a in artifacts),
            recorded_artifact_bytes=recorded_bytes, recorded_artifact_GB=recorded_bytes / 1e9,
            recorded_artifact_GiB=recorded_bytes / 1073741824., backbone_forwards=sum(r["backbone_forwards"] for r in rows)),
        timing_totals=totals, scene_distributions={k: distribution(r[k] for r in rows) for k in timing_names},
        peak_memory=peaks, first_equivalence_check=first_checks[0], cpu_seconds_per_model=cpu_by_model,
        model_ids=model_ids, scene_order=scenes, scenes=rows, artifact_records=artifacts,
        limits=dict(metadata_only=True, prediction_npz_downloaded=False, local_npz_deserialized=False,
            gt_read=False, gpu_used=False, server_scoring_status="独立score正在运行，尚未取得其载荷预检/最终评分报告",
            payload_integrity_responsibility="服务器score预检逐份验证实际NPZ字节哈希/大小/数组与点覆盖；本地仅核验metadata链",
            single_model_latency_available=False, end_to_end_single_model_memory_available=False, final_scores_available=False),
        input_files=sorted(inputs.files.values(), key=lambda x: x["path"]))
    report["report_sha256"] = digest(report)
    return report


def link(path, label):
    return "[%s](%s)" % (label, Path(path).as_posix())


def markdown(r, json_path):
    n, t, p = r["counts"], r["timing_totals"], r["peak_memory"]
    lines = ["# 68模型共享预测成本表", "", "本表统计已完成的真实统一预测：50个官方原始场景、68个固定模型。"
        "仅在本地读取已下载的manifest、stage status和50份scene metadata；没有读取预测NPZ、GT或任何评分结果。", "",
        "## 核验后的总量", "", "| 项目 | 实际元数据汇总 |", "|---|---:|",
        "| 原始场景 | %d |" % n["scenes"], "| 固定模型 | %d |" % n["models"],
        "| 原点数量（每场景只计一次） | %s |" % format(n["raw_points_counted_once"], ","),
        "| 模型×原点预测数（不是独立query样本数） | %s |" % format(n["model_point_predictions"], ","),
        "| artifact记录 | %s |" % format(n["artifact_records"], ","),
        "| artifact记录字节总数 | %s bytes；%.4f GB / %.4f GiB |" % (format(n["recorded_artifact_bytes"], ","), n["recorded_artifact_GB"], n["recorded_artifact_GiB"]),
        "| 源模型fragment前向次数 | %s |" % format(n["backbone_forwards"], ","), "",
        "原点总量由50份真实marker逐项求和，没有将75,624,966作为代码中的预设通过值。artifact字节数来自已绑定SHA的记录，"
        "**本地没有NPZ，未独立验证实际载荷大小、哈希或数组内容**。", "",
        "manifest自哈希/identity、registry自哈希与本地文件字节、全部scene文件SHA及自哈希、官方50场景顺序、"
        "每场景同序68模型覆盖、无queryGT及冻结声明均通过核验。服务器独立score负责逐份载荷预检；"
        "当前score仍在运行，不能把本表称为score已PASS或最终评分完成。", "",
        "## 整批共享推理计时", "", "这些时间是**68模型整批共享执行**的观测，不能除以68冒充单模型延时，"
        "也不能与各scene总时间重复相加。", "", "| 层级/分项 | 累计秒 | 口径 |", "|---|---:|---|"]
    timing_rows = [
        ("进程stage墙钟", "stage_wall_seconds", "从worker启动到子进程退出，含初始化、全部预测保存及末端全3400文件校验"),
        ("manifest session", "manifest_session_seconds", "执行器session计时；记录于末端validate_complete之前，不含其全部校验耗时"),
        ("50场景total合计", "scene_total_seconds", "场景准备、accumulator构造、循环、finalize、预测写盘及场景末几何复核；不含随后marker提交"),
        ("场景准备", "preparation_seconds", "geometry加载/预处理/fragment生成及对应验证"),
        ("源路径", "source_seconds", "源骨干+原源分类输出、输入复制/H2D、源输出D2H及验证；不是纯backbone kernel"),
        ("共享68头", "shared_head_seconds", "共享源分解、新头计算、4096分块拼接与各head logits D2H"),
        ("68头CPU累加合计", "cpu_accumulation_all_models_seconds", "逐head源logit一致性验证、CPU float32 softmax、索引累加；不是新头GPU推理时间"),
        ("首次真实fragment等价性检查", "equivalence_seconds", "独立单列的一次全68头logits_exact检查，已经计入循环/场景/session/stage总计"),
        ("infer循环计时合计", "infer_loop_seconds", "包含源/共享头/CPU累加/首次检查及循环辅助开销；计时起点在68组accumulator构造之后"),
        ("infer循环其他开销差额", "infer_loop_other_seconds", "循环计时减上述四子项的算术差，主要含输入校验/哈希、冻结检查与日志等；未单独实测拆分"),
        ("scene减准备与infer差额", "scene_outside_prepare_and_infer_seconds", "包括accumulator构造、finalize/保存和末端几何哈希；算术残差，不是纯写盘时间"),
        ("stage减session差额", "stage_minus_manifest_session_seconds", "包含session计时起点前工作、末端完整校验及退出等；不能全称为末端校验耗时"),
        ("session减scene合计差额", "session_outside_scene_timers_seconds", "场景计时之外的初始化、几何前检、marker/manifest提交及末端冻结核验等")]
    for label, key, scope in timing_rows:
        lines.append("| %s | %.4f | %s |" % (label, t[key], scope))
    first = r["first_equivalence_check"]
    lines.extend(["", "整批stage墙钟为 **%.4f秒（%.2f小时）**。首次等价性检查发生在 `%s` 的第%d个fragment，"
        "比较%d点，68个实际head的 `logits_exact` 全为true，额外检查耗时 **%.6f秒**；"
        "这不是对所有fragment重新逐头比较，也不是一次新的精度评估。" %
        (t["stage_wall_seconds"], t["stage_wall_seconds"] / 3600., first["scene"], first["fragment"], first["points"], first["seconds"]), "",
        "## 显存和进程内存", "", "| 指标 | 实际峰值bytes | GiB | 范围 |", "|---|---:|---:|---|"])
    for key, label, scope in (("cuda_allocated_bytes", "CUDA allocated", "每场景reset后的进程PyTorch分配峰值，再取50场景最大；含源模型和68个head"),
                              ("cuda_reserved_bytes", "CUDA reserved", "进程PyTorch分配器保留内存峰值；包含保留块，非整卡总使用"),
                              ("process_peak_rss_bytes", "进程peak RSS", "ru_maxrss进程累计高水位；不是单场景新增峰值，也不是GPU显存")):
        lines.append("| %s | %s | %.4f | %s |" % (label, format(p[key], ","), p[key] / 1073741824., scope))
    lines.extend(["", "该实现同时持有68组CPU `Float32Accumulator`。每组包含准备点×30列的float32概率累计以及"
        "int64覆盖计数，另有原点映射、几何/fragment和CPU logits等内存，因此RSS受整批68头累加器显著影响。"
        "仅这两种累计数组的理论元素开销为每准备点每模型128 bytes，68模型为8704 bytes；metadata未记录准备点数，"
        "本表不据原点数量反推数组内存、不将RSS除68估算单模型内存。原点还原时的临时数组也在CPU。", "",
        "CUDA峰值对应共享批量推理，不能替代单模型端到端显存；RSS逐场景列保留累计峰值语义，不能跨场景相加。", "",
        "## 按官方顺序逐场景成本", "", "下表时间均为秒；CPU列是该场景全部68头的CPU验证/softmax/索引累加合计。"
        "场景total包含嵌套分项，不再与它们相加。artifact字节为68份记录合计。", "",
        "| 序号 | scene | 原点数 | fragment数 | 准备/s | source/s | shared head/s | CPU累加/s | 首检/s | infer循环/s | scene total/s | 记录bytes |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s in r["scenes"]:
        lines.append("| %d | %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %.4f | %.3f | %.3f | %s |" %
            (s["scene_index"] + 1, s["scene"], format(s["raw_points"], ","), s["backbone_forwards"],
             s["preparation_seconds"], s["source_seconds"], s["shared_head_seconds"], s["cpu_accumulation_all_models_seconds"],
             s["equivalence_seconds"], s["infer_loop_seconds"], s["scene_total_seconds"], format(s["recorded_artifact_bytes"], ",")))
    lines.extend(["", "### 逐场景内存记录", "", "单位GiB；RSS为运行至该场景时的累计进程高水位。", "",
                  "| 序号 | scene | CUDA allocated | CUDA reserved | 累计peak RSS |", "|---:|---|---:|---:|---:|"])
    for s in r["scenes"]:
        q = s["peak_memory"]
        lines.append("| %d | %s | %.4f | %.4f | %.4f |" % (s["scene_index"] + 1, s["scene"],
            q["cuda_allocated_bytes"] / 1073741824., q["cuda_reserved_bytes"] / 1073741824., q["process_peak_rss_bytes"] / 1073741824.))
    lines.extend(["", "## 当前边界", "",
        "- 3400份NPZ未下载。本地证明的是元数据文件链、记录覆盖及声明一致性，不是实际payload逐点核验。服务器score预检及最终结果尚待取得。",
        "- metadata中的geometry哈希未在本地对原始数据重算；无GT/冻结的声明由已完成正式执行写入，本脚本不重新推理验证。",
        "- 真实单模型独立进程延时、吞吐和端到端内存仍待单模型benchmark；本表不提供按模型分摊的伪延时。",
        "- 50个query为已经看过的固定场景；不同support trial以及68个head不会增加独立query场景数。",
        "- 本表不更新此前训练成本表，不报告Base/Novel/All/HM，亦不宣称LF0或LF01的最终分割收益。", "",
        "## 证据与复现", "", link(r["evidence"]["manifest_path"], "正式预测manifest") + "；" +
        link(r["evidence"]["stage_status_path"], "阶段完成status") + "；" + link(json_path, "完整成本及3400条metadata记录JSON"), "",
        "manifest自哈希：`%s`。" % r["evidence"]["manifest_sha256"], "",
        "生成脚本SHA256：`%s`。报告canonical SHA256：`%s`。" % (r["generator_sha256"], r["report_sha256"]), "",
        "JSON保留50场景逐项计时/峰值、每模型CPU累计时间、3400条artifact文件名/记录SHA/字节数及所有读取输入的哈希。"
        "生成器仅使用标准库，在 `python -I -B` 下运行，不导入推理/下载目录代码。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    input_dir = (args.input or root / "evidence/round2_confirmation_v1/predictions_meta").resolve()
    output = (args.out or root / "thesis/prediction_costs_v1").resolve()
    require(not output.exists(), "拒绝覆盖已有预测成本目录")
    report = build(root, input_dir)
    text = markdown(report, output / "prediction_costs.json")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "prediction_costs.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with (output / "共享预测成本表.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    print(json.dumps(dict(status=report["status"], output=str(output), report_sha256=report["report_sha256"],
        verified_local_files=len(report["input_files"]), counts=report["counts"], timing_totals=report["timing_totals"],
        peak_memory=report["peak_memory"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
