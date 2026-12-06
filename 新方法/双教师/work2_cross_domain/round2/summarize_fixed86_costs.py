"""Read-only fixed86 cost summary. Python3.8 standard library; no GT/NPZ/GPU.

Requires all three real fixed single-model reports before publishing. Shared86
wall time is never divided into model latency. Each full4300 preflight is kept
separate. Original74 and supplement36 training runs, including all repeats, are
charged as110 runs/63000 steps. Output directory must be new.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "shared_source_fixed_spconv_v1"
RUNTIME = "spconv_fixed_single_descriptor_v1"
MAIN = ("B2_ORTH", "LF0", "LF01", "LF1")
EXTRA = ("B1", "A1", "LR0")
SEEDS = (20261106, 20261107)
MODEL_IDS = tuple(c + "_k5_trial1_seed20261106" for c in MAIN[:3])
CHECKS = ("two_fresh_processes", "same_source_binding", "same_runtime_identity", "first_three_scenes_complete",
    "all_fragments_covered", "source_features_repeat_exact", "source_features_cross_process_exact", "source_base_logits_exact",
    "same_features_direct_shared_exact", "raw_predictions_within_process_exact", "raw_predictions_cross_process_exact",
    "source_and_heads_frozen", "runtime_clean", "artifact_hashes_verified")
PROTOCOL = "9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0"
SOURCE = "4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d"
# stage_worker captures finished_unix and elapsed_seconds with two time.time()
# calls. Allow at most1ms for this comparison only, not derived cost arithmetic.
STAGE_WALL_ABS_TOL_SECONDS = 1e-3


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def token(value, label="SHA256"):
    need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "非法" + label)
    return value


def sealed(value, field):
    need(token(value.get(field), field) == digest({k: v for k, v in value.items() if k != field}), "自哈希错误: " + field)


def number(value, label, positive=False):
    need(type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0), "非法数值: " + label)
    return value


def integer(value, label, minimum=0):
    need(type(value) is int and minimum <= value <= 2**63-1, "非法整数: " + label)
    return value


def close(a, b, label):
    number(a, label)
    number(b, label)
    need(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-6), "计时/计数算术不符: " + label)


def absolute(path):
    return isinstance(path, str) and (PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute())


class Inputs:
    def __init__(self, mapping=()):
        self.files, self.mapping = {}, []
        for text in mapping:
            remote, separator, local = text.partition("=")
            need(separator and absolute(remote) and absolute(local), "映射须REMOTE=LOCAL绝对路径")
            remote = remote.replace("\\", "/").rstrip("/")
            need(remote not in [r for r, _ in self.mapping], "重复映射")
            self.mapping.append((remote, Path(local).resolve()))
        self.mapping.sort(key=lambda p: len(p[0]), reverse=True)

    def resolve(self, path):
        value = str(path).replace("\\", "/")
        need(".." not in PurePosixPath(value).parts, "路径不得上溯")
        for remote, local in self.mapping:
            if value == remote or value.startswith(remote + "/"):
                return (local / value[len(remote):].lstrip("/")).resolve() if value != remote else local
        return Path(path).resolve()

    def track(self, path, expected=None):
        path = self.resolve(path)
        need(path.is_file(), "缺少真实输入: " + str(path))
        actual = dict(path=str(path), file_sha256=sha(path), bytes=path.stat().st_size)
        need(expected is None or actual["file_sha256"] == token(expected), "输入字节不同: " + str(path))
        previous = self.files.setdefault(str(path), actual)
        need(all(previous[k] == actual[k] for k in actual), "输入在读取期间改变")
        return actual

    def read(self, path, expected=None):
        record = self.track(path, expected)
        def unique(pairs):
            out = {}
            for key, value in pairs:
                need(key not in out, "JSON重复键: " + key)
                out[key] = value
            return out
        def bad(value):
            raise ValueError("JSON非有限常量: " + value)
        data = json.loads(Path(record["path"]).read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=bad)
        need(isinstance(data, dict), "JSON根必须对象")
        self.files[record["path"]]["canonical_full_sha256"] = digest(data)
        return data

    def finish(self):
        for record in self.files.values():
            need(sha(record["path"]) == record["file_sha256"], "汇总期间输入改变: " + record["path"])
        return sorted(self.files.values(), key=lambda r: r["path"])


def index(rows, fields=("id",)):
    out = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        need(key not in out, "重复记录: " + str(key))
        out[key] = row
    return out


def expected_models():
    keys = {(c, k, t, s) for c in MAIN for k in (1, 5) for t in range(1, 6) for s in SEEDS}
    keys |= {(c, 5, 1, s) for c in EXTRA for s in SEEDS}
    return {"%s_k%d_trial%d_seed%d" % k: k for k in keys}


def stage(inputs, path, successful=True):
    s = inputs.read(path)
    need(s["status"] in ("completed", "failed") and type(s["returncode"]) is int, "stage未终态")
    if successful:
        need(s["status"] == "completed" and s["returncode"] == 0, "stage未成功完成")
    elapsed = number(s["elapsed_seconds"], "stage wall", positive=True)
    span = number(s["finished_unix"], "stage finished") - number(s["started_unix"], "stage started")
    number(span, "stage wall span", positive=True)
    need(math.isclose(elapsed, span, rel_tol=0., abs_tol=STAGE_WALL_ABS_TOL_SECONDS),
         "stage墙钟不符: %s; elapsed=%r; finished-start=%r; delta=%r; tolerance=%r s" %
         (path, elapsed, span, elapsed-span, STAGE_WALL_ABS_TOL_SECONDS))
    return s


def argv_value(s, flag):
    args = s["argv"]
    need(args.count(flag) == 1 and args.index(flag) + 1 < len(args), "stage参数缺失/重复: " + flag)
    return args[args.index(flag) + 1]


def peaks(value):
    need(set(value) == {"cuda_allocated_bytes", "cuda_reserved_bytes", "process_peak_rss_bytes"}, "内存峰值字段不同")
    for k, v in value.items():
        integer(v, k, 1)
    need(value["cuda_reserved_bytes"] >= value["cuda_allocated_bytes"], "reserved小于allocated")
    return value


def runtime_state(state, binding, installed, calls=True):
    sealed(state, "state_sha256")
    need(state["installed"] is installed and state["poisoned"] is False and state["failures"] == []
        and state["identity"] == binding["runtime_identity"] and state["identity_sha256"] == binding["runtime_identity_sha256"], "runtime状态/身份不符")
    count = integer(state["calls"], "runtime calls", 1 if calls else 0)
    rows = state["per_key"]
    keys = [digest(r["policy_key"]) for r in rows]
    need(len(keys) == len(set(keys)) and set(keys) == {digest(k) for k in binding["runtime_identity"]["policy_keys"]}, "runtime key覆盖不同")
    for r in rows:
        need(type(r["constructor_candidates"]) is int and r["constructor_candidates"] == 1, "运行时不是固定单候选")
        n = integer(r["calls"], "key calls", 1 if calls else 0)
        need(n == integer(r["cache_verified_calls"], "cache calls") + integer(r["center_only_calls"], "center calls"), "key调用不守恒")
    need(sum(r["calls"] for r in rows) == count, "总调用计数不守恒")


def receipt_check(receipt, binding):
    sealed(receipt, "receipt_sha256")
    need(receipt["schema"] == "fixed_spconv_prediction_runtime_receipt_v1" and receipt["numerical_runtime"] == binding
        and receipt["installed_in_this_process"] is True and receipt["execution_error"] is None and receipt["cleanup_error"] is None, "runtime清理失败")
    runtime_state(receipt["before"], binding, True, False)
    runtime_state(receipt["after_forward"], binding, True)
    runtime_state(receipt["after_remove"], binding, False)
    need(receipt["before"]["calls"] == 0 and receipt["after_forward"]["calls"] == receipt["after_remove"]["calls"]
        and receipt["after_forward"]["per_key"] == receipt["after_remove"]["per_key"], "runtime清理计数变化")


def numerical_gate(identity, inputs, args):
    binding = identity["numerical_runtime"]
    need(binding["schema"] == "fixed_spconv_prediction_binding_v1" and binding["execution_variant"] == RUNTIME
        and identity["registry"]["fixed86"]["numerical_runtime"] == binding, "固定数值版本登记不同")
    runtime = binding["runtime_identity"]
    need(digest(runtime) == binding["runtime_identity_sha256"] and runtime["synthetic_cpu_backend"] is False
        and runtime["policy_sha256"] == binding["policy"]["canonical_sha256"]
        and runtime["runtime_source_sha256"] == binding["runtime_module"]["sha256"]
        and runtime["execution_variant"] == RUNTIME and digest(runtime["installed_library"]) == binding["static_library_sha256"], "runtime静态身份不符")
    inputs.track(args.runtime_source, binding["runtime_module"]["sha256"])
    policy = inputs.read(args.policy, binding["policy"]["file_sha256"])
    sealed(policy, "policy_sha256")
    need(policy["schema"] == "spconv_fixed_algorithm_policy_v1" and policy["policy_sha256"] == binding["policy"]["canonical_sha256"], "policy不同")
    validation = inputs.read(args.numerical_validation, binding["validation"]["file_sha256"])
    sealed(validation, "report_sha256")
    need(validation["schema"] == "fixed_spconv_numerical_validation_v1" and validation["passed"] is True
        and validation["status"] == "passed" and validation["report_sha256"] == binding["validation"]["report_sha256"]
        and validation["runtime_identity"] == runtime and validation["runtime_identity_sha256"] == binding["runtime_identity_sha256"]
        and validation["static_library_sha256"] == binding["static_library_sha256"]
        and validation["policy_sha256"] == policy["policy_sha256"] and validation["runtime_source_sha256"] == binding["runtime_module"]["sha256"], "缺真实PASS数值验收")
    need(set(validation["checks"]) == set(CHECKS) and all(v is True for v in validation["checks"].values()), "数值验收14checks未通过")
    inputs.track(args.validation_source, validation["validator_source_sha256"])
    source = validation["source_binding"]
    need(source == identity["registry"]["fixed86"]["source_binding"], "验收source与registry不同")
    reg = identity["registration"]
    sealed(reg, "manifest_sha256")
    expected = dict(source_checkpoint_sha256=SOURCE, protocol_sha256=PROTOCOL,
        source_state_sha256=identity["source_state_sha256"], source_backbone_sha256=identity["source_backbone_sha256"],
        source_head_file_sha256=identity["head_binding"]["source_head_sha256"], frozen_base_sha256=identity["registry"]["frozen_base_sha256"],
        protocol_file_sha256=identity["protocol_file_sha256"], registration_sha256=digest(reg),
        train_split_sha256=reg["train_split_sha256"], val_split_sha256=reg["val_split_sha256"],
        recipe_sha256=identity["recipe_sha256"], feature_seed=20261106, live_gate_report_sha256=identity["gate"]["report_sha256"], scenes=identity["scenes"][:3])
    need(all(source[k] == v for k, v in expected.items()), "源/recipe/scene绑定不同")
    gate = identity["gate"]
    need(gate["source_geometry_verified"] is True and gate["new_methods_verified_by_old_gate"] is False
        and gate["fixed_numerical_runtime_verified_by_old_gate"] is False, "旧gate被误用为runtime验证")
    for label, h in identity["code_sha256"].items():
        prefix, name = label.split("/", 1)
        need(Path(name).name == name and prefix in ("old", "round2"), "未知代码绑定")
        inputs.track(Path(args.old_code_root if prefix == "old" else args.prediction_code_root) / name, h)
    for name, item in identity["sharedforward"]["files"].items():
        inputs.track(Path(args.shared_code_root) / name, item["sha256"])
    return validation


def prediction_costs(args, inputs):
    root = Path(args.predictions_meta).resolve()
    m = inputs.read(root / "manifest.json")
    sealed(m, "manifest_sha256")
    need(m["schema"] == "cross_domain_frozen_predictions_v1" and m["status"] == "complete"
        and m["query_gt_loaded"] is False and m["frozen_verified"] is True, "共享预测未完成/冻结")
    identity = m["identity"]
    need(digest(identity) == m["identity_sha256"] and identity["execution_variant"] == VARIANT, "预测identity/数值版本不同")
    registry = identity["registry"]
    sealed(registry, "manifest_sha256")
    need(registry["schema"] == "cross_domain_frozen_heads_v1" and registry["status"] == "complete"
        and registry["protocol_sha256"] == PROTOCOL and registry["source_checkpoint_sha256"] == SOURCE
        and digest(registry) == identity["registry_sha256"], "registry身份不同")
    models = {r["id"]: r for r in registry["models"]}
    expected = expected_models()
    need(len(registry["models"]) == len(models) == 86 and set(models) == set(expected), "须完整86模型")
    for mid, r in models.items():
        need(tuple(r[k] for k in ("candidate", "shot", "trial", "seed")) == expected[mid]
            and r["steps"] == 180*r["shot"] and r["frozen_base_sha256"] == registry["frozen_base_sha256"], "模型身份不同")
    validation = numerical_gate(identity, inputs, args)
    official = inputs.track(args.val_split, identity["val_split_sha256"])
    need(Path(official["path"]).read_text(encoding="utf-8").splitlines() == identity["scenes"], "官方50scene顺序不同")
    status = stage(inputs, root / "status.json")
    need(argv_value(status, "--runtime-policy") == identity["numerical_runtime"]["policy"]["path"]
        and argv_value(status, "--numerical-validation") == identity["numerical_runtime"]["validation"]["path"], "stage runtime参数不符")
    need(len(m["sessions"]) == 1 and m["sessions"][0]["reused_scenes"] == 0 and m["sessions"][0]["predicted_scenes"] == 50, "本汇总要求单进程无复用完整50scene")
    scenes, ids = identity["scenes"], list(models)
    need(len(scenes) == len(set(scenes)) == 50 and len(m["scenes"]) == 50
        and {p.name for p in (root/"scenes").glob("*.complete.json")} == {s+".complete.json" for s in scenes}, "scene覆盖缺失/额外")
    markers, rows, first = [], [], []
    for i, record in enumerate(m["scenes"]):
        scene = scenes[i]
        need(record["scene"] == scene and type(record["scene_index"]) is int and record["scene_index"] == i
            and record["file"] == "scenes/"+scene+".complete.json", "scene顺序/路径不同")
        marker = inputs.read(root/record["file"], record["sha256"])
        sealed(marker, "marker_sha256")
        need(marker["complete"] is True and marker["coverage_complete"] is True and marker["query_gt_loaded"] is False
            and marker["identity_sha256"] == m["identity_sha256"] and marker["model_ids"] == ids
            and set(marker["predictions"]) == set(ids) and marker["scene"] == scene and marker["scene_index"] == i, "marker身份/覆盖不同")
        n = integer(marker["num_raw_points"], "raw points", 1)
        payload = 0
        for mid, p in marker["predictions"].items():
            need(p["file"] == "predictions/%s/%s.rawint64.npz" % (scene, mid) and p["num_raw_points"] == n
                and p["point_id_dtype"] == "int64" and p["prediction_dtype"] in ("uint8", "int64"), "prediction元数据不符")
            token(p["sha256"])
            payload += integer(p["bytes"], "prediction bytes", 1)
        runtime_state(marker["numerical_runtime_state"], identity["numerical_runtime"], True)
        if i < 3:
            need(marker["geometry_sha256"] == validation["source_binding"]["geometry_sha256"][scene], "验收geometry不同")
        s = marker["statistics"]
        need(set(s["head_seconds"]) == set(ids) and s["head_seconds_scope"] == "per-head CPU validation/softmax/index accumulation only", "共享head计时口径不同")
        for name in ("source_seconds", "shared_head_seconds", "shared_equivalence_seconds", "elapsed_seconds", "preparation_seconds", "total_seconds"):
            number(s[name], name)
        for v in s["head_seconds"].values():
            number(v, "CPU accumulation")
        cpu = math.fsum(s["head_seconds"].values())
        residual = s["elapsed_seconds"] - s["source_seconds"] - s["shared_head_seconds"] - s["shared_equivalence_seconds"] - cpu
        outside = s["total_seconds"] - s["elapsed_seconds"] - s["preparation_seconds"]
        need(residual >= -1e-6 and outside >= -1e-6, "共享计时嵌套不守恒")
        if s["shared_first_query_check"] is not None:
            check = s["shared_first_query_check"]
            need(check["model_ids"] == ids and check["logits_exact"] == {mid: True for mid in ids}, "首片全86未exact")
            first.append(i)
        else:
            need(s["shared_equivalence_seconds"] == 0., "无检查却有检查时间")
        rows.append(dict(scene=scene, scene_index=i, raw_points=n, artifacts=86, recorded_artifact_bytes=payload,
            backbone_forwards=integer(s["backbone_forwards"], "backbone forwards", 1), preparation_seconds=s["preparation_seconds"],
            source_seconds=s["source_seconds"], shared_head_seconds=s["shared_head_seconds"], cpu_all_heads_seconds=cpu,
            equivalence_seconds=s["shared_equivalence_seconds"], infer_loop_seconds=s["elapsed_seconds"], infer_other_seconds=residual,
            scene_total_seconds=s["total_seconds"], scene_outside_prepare_infer_seconds=outside, peak_memory=peaks(marker["peak_memory"])))
        markers.append(marker)
    need(first == [0], "无复用完整预测应仅首scene检查共享等价")
    receipt_check(m["numerical_runtime_final"], identity["numerical_runtime"])
    need(inputs.read(root/"numerical_runtime_cleanup.json") == m["numerical_runtime_final"], "共享runtime回执实件不同")
    totals = {name: math.fsum(r[name] for r in rows) for name in rows[0] if name.endswith("seconds")}
    session = number(m["sessions"][0]["seconds"], "session", True)
    need(status["elapsed_seconds"] >= session >= totals["scene_total_seconds"], "stage/session/scene嵌套错误")
    totals.update(stage_wall_seconds=status["elapsed_seconds"], manifest_session_seconds=session,
        session_outside_scene_seconds=session-totals["scene_total_seconds"], stage_outside_session_seconds=status["elapsed_seconds"]-session)
    result = dict(models=86, original_scenes=50, prediction_artifacts=4300, raw_points_counted_once=sum(r["raw_points"] for r in rows),
        backbone_forwards=sum(r["backbone_forwards"] for r in rows), recorded_artifact_bytes=sum(r["recorded_artifact_bytes"] for r in rows),
        timing_totals=totals, peak_memory={k:max(r["peak_memory"][k] for r in rows) for k in rows[0]["peak_memory"]}, scenes=rows,
        is_single_model_deployment_latency=False, division_by_86_performed=False,
        memory_scope="86头及全部累加器共同评估的峰值；非单模型峰值")
    return result, m, markers


def original_training(inputs, path, identity, args):
    report = inputs.read(path)
    sealed(report, "report_sha256")
    need(report["schema"] == "thesis_training_costs_v1" and report["status"] == "complete"
        and report["checks"] and all(v is True for v in report["checks"].values()), "旧训练成本未核验")
    inputs.track(args.training_cost_source, report["generator_sha256"])
    ledger = {str(inputs.resolve(r["path"])): r["sha256"] for r in report["input_files"]}
    def read_prior(p):
        resolved = str(inputs.resolve(p))
        need(resolved in ledger, "旧成本来源缺hash: " + resolved)
        return inputs.read(p, ledger[resolved])
    audit = read_prior(report["evidence"]["training_audit"])
    sealed(audit, "audit_sha256")
    need(audit["passed"] is True and audit["audit_sha256"] == report["evidence"]["audit_sha256"]
        and audit["inputs"]["source_checkpoint_sha256"] == SOURCE
        and audit["frozen_base_sha256"] == identity["registry"]["frozen_base_sha256"], "原训练审计源不同")
    merged = read_prior(report["evidence"]["merged_registry"])
    sealed(merged, "manifest_sha256")
    need(merged["models"] == identity["registry"]["models"][:68], "原68训练权重未保留")
    rows = report["runs"]
    index(rows, ("stage", "id"))
    need(len(rows) == 74 and Counter(r["stage"] for r in rows) == {"main":60,"ablation":14}, "原74run范围不同")
    for r in rows:
        actual = read_prior(r["result_path"])
        sealed(actual, "result_sha256")
        need(actual["result_sha256"] == r["result_sha256"] and actual["checkpoint_sha256"] == r["checkpoint_sha256"]
            and actual["head_sha256"] == r["head_sha256"] and actual["frozen_base_sha256"] == identity["registry"]["frozen_base_sha256"]
            and actual["training"]["steps"] == r["steps"] == r["shot"]*180, "原run身份不同")
        close(actual["training"]["elapsed_seconds"], r["optimization_seconds"], "原优化段")
        close(actual["elapsed_seconds"], r["whole_run_seconds"], "原run耗时")
    stages = report["stages"]
    need(len(stages) == 2 and {s["stage"] for s in stages} == {"main", "ablation"}, "原stage范围不同")
    for s in stages:
        read_prior(s["stage_status_path"])
        actual = stage(inputs, s["stage_status_path"])
        close(s["stage_wall_seconds"], actual["elapsed_seconds"], "原阶段墙钟")
    t = report["totals"]
    need(t["actual_runs"] == 74 and t["actual_optimizer_steps"] == sum(r["steps"] for r in rows) == 45000
        and t["repeated_runs"] == 6 and t["repeated_optimizer_steps"] == 5400, "原实际预算不同")
    close(t["actual_stage_wall_seconds"], sum(s["stage_wall_seconds"] for s in stages), "原阶段合计")
    for key, field in (("actual_optimization_seconds","optimization_seconds"),("actual_whole_run_seconds","whole_run_seconds")):
        close(t[key], math.fsum(r[field] for r in rows), "原run合计")
    for supporting in report["supporting_costs"]:
        for p in supporting["sources"]:
            read_prior(p)
    return report


def training_costs(args, inputs, identity):
    original = original_training(inputs, args.training_costs, identity, args)
    summary = inputs.read(args.supplement_summary)
    sealed(summary, "summary_sha256")
    need(summary["schema"] == "cross_domain_confirmation_summary_v1" and summary["status"] == "complete"
        and summary["completed"] == summary["total"] == 36 and summary["query_gt_used"] is False
        and summary["support_scoring_used"] is False and all(v is True for v in summary["checks"].values()), "补训36未完成")
    root = inputs.resolve(args.supplement_summary).parent
    registry = inputs.read(root/"models.json", summary["models_file_sha256"])
    sealed(registry, "manifest_sha256")
    need(registry["manifest_sha256"] == summary["models_manifest_sha256"], "补训registry不同")
    declared = identity["registry"]["fixed86"]["inputs"]["supplement_registry"]
    inputs.track(root/"models.json", declared["file_sha256"])
    need(digest(registry) == declared["canonical_full_sha256"], "补训源registry不是86引用版本")
    wanted = {"%s_k%d_trial%d_seed%d" % (c,k,t,s) for c in ("B2_ORTH","LF1") for k in (1,5)
        for t in range(1,6) if (k,t)!=(5,1) for s in SEEDS}
    listed, models = index(summary["runs"]), index(registry["models"])
    need(set(listed) == set(models) == {(mid,) for mid in wanted}, "补训36组合不同")
    proofs = {r["id"]:r for r in identity["registry"]["fixed86"]["weight_verification"]["model_proofs"] if r["origin"]=="supplement36"}
    need(set(proofs) == wanted, "补训权重证明不完整")
    rows = []
    for mid in sorted(wanted):
        row, p = models[(mid,)], proofs[mid]
        result = inputs.read(root/("result_"+mid+".json"), p["result_file_sha256"])
        sealed(result, "result_sha256")
        need(result["status"] == "complete" and result["result_sha256"] == row["result_sha256"] == p["result_sha256"] == listed[(mid,)]["result_sha256"]
            and result["checkpoint_sha256"] == row["checkpoint_sha256"] == p["checkpoint_sha256"]
            and result["head_sha256"] == row["head_sha256"] == p["head_sha256"]
            and result["run_identity"]["binding"] == summary["binding"] and digest(result["run_identity"]) == result["run_identity_sha256"], "补训result/hash绑定不同")
        tr = result["training"]
        need(tr["steps"] == row["steps"] == row["shot"]*180 and all(v is True for v in tr["checks"].values())
            and result["frozen_base_sha256"] == identity["registry"]["frozen_base_sha256"], "补训steps/source不符")
        opt, whole = number(tr["elapsed_seconds"], "补训优化", True), number(result["elapsed_seconds"], "补训run", True)
        need(opt <= whole, "补训优化时间大于run")
        rows.append(dict(stage="supplement", id=mid, candidate=row["candidate"], shot=row["shot"], trial=row["trial"], seed=row["seed"],
            steps=tr["steps"], optimization_seconds=opt, whole_run_seconds=whole, peak_memory=result["peak_memory"],
            head_sha256=row["head_sha256"], checkpoint_sha256=row["checkpoint_sha256"], result_sha256=result["result_sha256"]))
    status = stage(inputs, args.supplement_stage)
    need(PurePosixPath(argv_value(status,"--out")).name == PurePosixPath(next(iter(models.values()))["checkpoint"]).parent.name, "补训stage不是对应训练目录")
    wall = status["elapsed_seconds"]
    whole = math.fsum(r["whole_run_seconds"] for r in rows)
    need(whole <= summary["elapsed_seconds"] <= wall and sum(r["steps"] for r in rows)==18000, "补训计时/18000步错误")
    extra = dict(actual_runs=36, actual_optimizer_steps=18000, repeated_b2_runs=18, repeated_optimizer_steps=9000,
        stage_wall_seconds=wall, runner_elapsed_seconds=summary["elapsed_seconds"], optimization_seconds=math.fsum(r["optimization_seconds"] for r in rows),
        whole_run_seconds=whole, runs=rows)
    total = dict(actual_runs=110, actual_optimizer_steps=63000, unique_final_heads=86, repeated_runs=24,
        repeated_optimizer_steps=14400, duplicates_deducted=False,
        stage_wall_seconds=original["totals"]["actual_stage_wall_seconds"]+wall,
        optimization_seconds=original["totals"]["actual_optimization_seconds"]+extra["optimization_seconds"],
        whole_run_seconds=original["totals"]["actual_whole_run_seconds"]+whole)
    training = dict(**total, original74=dict(totals=original["totals"], stages=original["stages"], runs=original["runs"]), supplement36=extra,
        scope="cached-head训练，源骨干不加载/前向；原6重复和新18重复均实耗，不从预算中扣除。优化/run/stage嵌套不可相加。")
    cache = [r for r in original["supporting_costs"] if r["id"] in ("initial_support_cache","support_cache_extension")]
    need(len(cache)==2, "离线缓存成本缺失")
    cache_total = math.fsum(r["stage_wall_seconds"] for r in cache)
    close(cache_total, original["totals"]["support_cache_stage_seconds"], "缓存成本")
    return training, dict(stages=cache, stage_wall_seconds=cache_total, charged_to_single_model_deployment=False), original


def validate_preflight(value):
    need(all(type(value.get(k)) is int and value[k] == expected for k, expected in
        (("models",86),("scenes",50),("predictions",4300))), "须先完整4300预检")
    number(value["seconds"], "完整预检秒", True)


def raw_reference_check(row, marker, model_id, scene_index):
    need(row["scene"] == marker["scene"] and type(row["scene_index"]) is int and row["scene_index"] == scene_index
        and row["raw_points"] == marker["num_raw_points"] and row["predictions_exact"] is True
        and row["reference_file_sha256"] == marker["predictions"][model_id]["sha256"], "三scene raw非exact/参考不同")


def fresh_processes(rows):
    need(len(rows)==3 and {r["model_id"] for r in rows}==set(MODEL_IDS),"三个预声明模型必须各一次")
    need(len({r["process"]["pid"] for r in rows})==len({r["process"]["uuid"] for r in rows})==3,"三个成本必须不同fresh pid/uuid")
    need(len({r["process"]["hostname"] for r in rows})==1 and len({digest(r["environment"]) for r in rows})==1,"三个成本环境不同")


def single_cost(report, manifest, markers, inputs, path, benchmark_sha):
    sealed(report, "report_sha256")
    need(report["schema"] == "cross_domain_fixed_single_model_cost_v1" and report["complete"] is True
        and report["query_gt_loaded"] is False, "单模型报告不完整/类型不符")
    ident = manifest["identity"]
    mid = report["model"]["id"]
    need(mid in MODEL_IDS and report["model"] == next(r for r in ident["registry"]["models"] if r["id"]==mid), "非预声明模型/权重不同")
    need(report["formal_prediction_identity_sha256"] == manifest["identity_sha256"]
        and report["numerical_runtime"] == ident["numerical_runtime"] and report["live_gate_report_sha256"] == ident["gate"]["report_sha256"], "单模型源/runtime/manifest绑定不同")
    need(report["code_sha256"] == dict(ident["code_sha256"], fixed_benchmark=benchmark_sha), "单模型执行源码版本不同")
    expected_frozen = dict(source_state_sha256=ident["source_state_sha256"],source_backbone_sha256=ident["source_backbone_sha256"],head_sha256=report["model"]["head_sha256"])
    need(report["frozen_before"] == report["frozen_after"] == expected_frozen, "单模型source/head未冻结")
    process = report["process"]
    integer(process["pid"], "pid", 1)
    need(isinstance(process["uuid"],str) and process["uuid"] and process["single_model"] is True
        and absolute(process["executable"]) and process["hostname"], "缺fresh process身份")
    preflight = report["complete_preflight"]
    validate_preflight(preflight)
    need(report["scene_indices"] == [0,1,2] and report["scenes"] == ident["scenes"][:3] and len(report["records"]) == 3, "须固定前三完整scene")
    binding = ident["numerical_runtime"]
    receipt_check(report["numerical_runtime_final"], binding)
    sidecar = Path(path).with_name(Path(path).name+".runtime")/"numerical_runtime_cleanup.json"
    if not sidecar.is_file():
        sidecar = inputs.resolve(report["runtime_cleanup"]["path"])
    need(inputs.read(sidecar,report["runtime_cleanup"]["sha256"]) == report["numerical_runtime_final"], "单模型清理实件不符")
    scene_rows = []
    previous = None
    for i, r in enumerate(report["records"]):
        marker = markers[i]
        raw_reference_check(r, marker, mid, i)
        s = r["statistics"]
        need(s["shared_inputs_sha256"] == marker["statistics"]["shared_inputs_sha256"]
            and s["first_fragment_features"] == marker["statistics"]["first_fragment_features"]
            and set(s["head_seconds"]) == {mid} and s["shared_head_seconds"] == 0. and s["shared_equivalence_seconds"] == 0.
            and s["shared_first_query_check"] is None and s["backbone_forwards"] == r["fragments"] == marker["statistics"]["backbone_forwards"]
            and s["head_seconds_scope"] == "per-head forward/transfer/CPU accumulation", "单模型计算路径/几何/feature不符")
        number(s["elapsed_seconds"], "single infer loop")
        number(s["source_seconds"], "single source")
        number(s["head_seconds"][mid], "single head")
        need(s["elapsed_seconds"] + 1e-6 >= s["source_seconds"] + s["head_seconds"][mid]
            and r["inference_seconds"] + 1e-6 >= s["elapsed_seconds"], "单模型嵌套推理计时不同")
        for k in ("preparation_seconds","inference_seconds","finalize_seconds","inference_and_finalize_seconds","warm_pipeline_seconds"):
            number(r[k], k)
        close(r["inference_and_finalize_seconds"],r["inference_seconds"]+r["finalize_seconds"],"infer+finalize")
        close(r["warm_pipeline_seconds"],r["preparation_seconds"]+r["inference_seconds"]+r["finalize_seconds"],"warm pipeline")
        close(r["raw_points_per_warm_pipeline_second"],r["raw_points"]/r["warm_pipeline_seconds"],"throughput")
        runtime_state(r["numerical_runtime_state"],binding,True)
        delta = r["numerical_runtime_scene_delta"]
        need(set(delta["per_key_calls"]) == {digest(k) for k in binding["runtime_identity"]["policy_keys"]},"单scene runtime delta缺key")
        need(all(integer(n,"scene key calls",1)>0 for n in delta["per_key_calls"].values()) and sum(delta["per_key_calls"].values()) == delta["calls"], "单scene未全key执行")
        if previous is not None:
            need(r["numerical_runtime_state"]["calls"]-previous["calls"] == delta["calls"], "scene调用差不同")
        previous = r["numerical_runtime_state"]
        peaks(r["peak_memory"])
        scene_rows.append(deepcopy(r))
    aggregate = report["aggregate"]
    elapsed, raw = math.fsum(r["warm_pipeline_seconds"] for r in scene_rows),sum(r["raw_points"] for r in scene_rows)
    need(aggregate["raw_points"]==raw, "单模型raw汇总不同")
    close(aggregate["warm_pipeline_seconds"],elapsed,"warm合计")
    close(aggregate["mean_scene_seconds"],elapsed/3,"scene均值")
    close(aggregate["raw_points_per_second"],raw/elapsed,"总吞吐")
    for key in ("allocated","reserved"):
        need(aggregate["peak_cuda_"+key+"_bytes"]==max(r["peak_memory"]["cuda_"+key+"_bytes"] for r in scene_rows),"单模型峰值汇总不符")
    init = report["initialization"]
    need(init["cpu_registry_heads_loaded"]==86 and init["gpu_heads_measured"]==1,"初始化/单GPU头数量不同")
    init_keys=("head_loading_and_other_head_release_seconds","selected_head_device_transfer_seconds","source_loading_seconds","fixed_runtime_install_seconds","first_fragment_warmup_seconds")
    init_seconds=math.fsum(number(init[k],k) for k in init_keys)
    env=report["environment"]
    need(env["visible_devices"]=="7" and env["cpu_threads"]==4 and env["memory_fraction"]==.35,"单模型资源身份不符")
    return dict(model_id=mid,candidate=report["model"]["candidate"],process=process,environment=env,report_sha256=report["report_sha256"],
        gpu_context=dict(before=report["gpu_before"],after=report["gpu_after"],exclusive_gpu_controlled=False),
        source_and_runtime_verified=True,raw_exact_three_scenes=True,scene_count=3,scene_indices=[0,1,2],scene_rows=scene_rows,
        warm=dict(**aggregate,process_peak_rss_bytes=max(r["peak_memory"]["process_peak_rss_bytes"] for r in scene_rows)),
        startup=dict(components=init,measured_component_seconds_sum=init_seconds,
            measured_startup_plus_first_warm_scene_seconds=init_seconds+scene_rows[0]["warm_pipeline_seconds"],
            full_cold_process_latency_seconds=None,full_cold_process_latency_measured=False,
            scope="初始化含86个CPU头校验/载入及其他头释放；这里只合计已测组成，不是纯单头冷启动或完整进程墙钟。OS文件缓存未控制；预热仅首片段。"),
        preflight=dict(**preflight,excluded_from_warm_latency=True),
        charged_to_single_model_deployment=True,scope=report["scope"])


def single_models(args,inputs,manifest,markers):
    need(len(args.cost_report)==3,"必须提供三个实际成本报告，缺失时不发布")
    benchmark_sha=inputs.track(args.benchmark_source)["file_sha256"]
    expected_manifest=inputs.track(Path(args.predictions_meta)/"manifest.json")["file_sha256"]
    rows=[]
    for path in args.cost_report:
        report=inputs.read(path)
        need(report["formal_prediction_manifest_file_sha256"]==expected_manifest,"单模型绑定了其他manifest文件")
        rows.append(single_cost(report,manifest,markers,inputs,inputs.resolve(path),benchmark_sha))
    fresh_processes(rows)
    rows.sort(key=lambda r:MODEL_IDS.index(r["model_id"]))
    preflight=dict(scope="每个fresh process在载入source前全量4300NPZ预检；是验证开销，不是部署延时。",
        runs=[dict(model_id=r["model_id"],process=r["process"],**r["preflight"]) for r in rows],
        seconds_sum=math.fsum(r["preflight"]["seconds"] for r in rows),per_run_predictions=4300,
        verification_passes=3,charged_to_single_model_warm_latency=False)
    return rows,preflight


def research_costs(args,inputs,shared,original):
    historical=None
    if args.historical_prediction_costs:
        h=inputs.read(args.historical_prediction_costs)
        sealed(h,"report_sha256")
        need(h["schema"]=="thesis_shared_prediction_costs_v1" and h["status"]=="complete"
            and h["counts"]["models"]==68 and h["counts"]["scenes"]==50 and h["counts"]["artifact_records"]==3400
            and h["evidence"]["execution_variant"]=="shared_source_v1", "旧68成本类型不同")
        inputs.track(args.historical_cost_source,h["generator_sha256"])
        known={str(inputs.resolve(r["path"])):r["sha256"] for r in h["input_files"]}
        path=h["evidence"]["stage_status_path"]
        inputs.read(path,known[str(inputs.resolve(path))])
        st=stage(inputs,path)
        close(h["timing_totals"]["stage_wall_seconds"],st["elapsed_seconds"],"历史68墙钟")
        inputs.track(h["evidence"]["manifest_path"],h["evidence"]["manifest_file_sha256"])
        historical=dict(models=68,scenes=50,stage_wall_seconds=st["elapsed_seconds"],report_sha256=h["report_sha256"],
            execution_variant="shared_source_v1",charged_to_single_model_deployment=False)
    stages=[]
    seen=set()
    prohibited={str(inputs.resolve(Path(args.predictions_meta)/"status.json")),str(inputs.resolve(args.supplement_stage))}
    prohibited.update(str(inputs.resolve(s["stage_status_path"])) for s in original["stages"])
    if args.historical_prediction_costs:
        prohibited.add(str(inputs.resolve(h["evidence"]["stage_status_path"])))
    for text in args.research_stage:
        label,separator,path=text.partition("=")
        need(separator and label and absolute(path),"research-stage须LABEL=绝对status路径")
        key=str(inputs.resolve(path))
        need(key not in seen and key not in prohibited and label not in {r["label"] for r in stages},"研究stage重复计费")
        seen.add(key)
        s=stage(inputs,path,successful=False)
        stages.append(dict(label=label,status=s["status"],returncode=s["returncode"],stage_wall_seconds=s["elapsed_seconds"],
            path=key,argv=s["argv"],charged_to_single_model_deployment=False))
    return dict(historical_shared_evaluation=historical,new_shared_evaluation_seconds=shared["timing_totals"]["stage_wall_seconds"],
        known_old_plus_new_shared_evaluation_seconds=None if historical is None else historical["stage_wall_seconds"]+shared["timing_totals"]["stage_wall_seconds"],
        diagnostic_and_numerical_validation_stages=stages,diagnostic_and_validation_known_seconds=math.fsum(r["stage_wall_seconds"] for r in stages),
        development=[r for r in original["supporting_costs"] if r["id"] not in ("initial_support_cache","support_cache_extension")],
        exhaustive_research_total_available=False,charged_to_single_model_deployment=False,
        scope="仅提供记录的已知研究成本；旧/新评估、诊断和数值验证不是方法单次部署。未提供计时不估算；失败阶段真实耗时也保留，已单列的项目不重复相加。")


def build(args):
    inputs=Inputs(args.path_map)
    shared,manifest,markers=prediction_costs(args,inputs)
    training,cache,original=training_costs(args,inputs,manifest["identity"])
    singles,preflight=single_models(args,inputs,manifest,markers)
    overhead=research_costs(args,inputs,shared,original)
    identity=manifest["identity"]
    report=dict(schema="fixed86_cost_summary_v1",status="complete",passed=True,generator_sha256=sha(__file__),
        bindings=dict(manifest_file_sha256=inputs.track(Path(args.predictions_meta)/"manifest.json")["file_sha256"],
            manifest_sha256=manifest["manifest_sha256"],identity_sha256=manifest["identity_sha256"],registry_sha256=identity["registry_sha256"],
            numerical_runtime=identity["numerical_runtime"],source_binding=identity["registry"]["fixed86"]["source_binding"],code_sha256=identity["code_sha256"]),
        checks=dict(complete86_metadata_verified=True,all50_scene_hashes_verified=True,artifact_records4300_verified=True,
            actual_numerical_validation_pass_verified=True,source_runtime_code_manifest_bound=True,
            three_predeclared_models=True,three_fresh_processes=True,raw_exact_all_three_scenes_per_model=True,
            complete4300_preflight_per_process_verified=True,runtime_cleanup_files_verified=True,
            actual110_training_runs63000_steps=True,all24_repeated_training_runs_charged=True,
            timing_arithmetic_verified=True,no_gt_or_prediction_npz_read=True,no_gpu_or_ssh=True),
        costs=dict(offline_cache=cache,head_training=training,shared_evaluation=shared,single_model=singles,
            deployment_preflight=preflight,research_overhead=overhead),
        limitations=["元数据汇总不重新读取4300NPZ或GT；单模型报告的raw exact及全量预检由已绑定基准工具执行。",
            "单模型仅固定前三场景，不能外推完整50场景部署延时；共享86墙钟绝不除以86当作单模型延时。",
            "三基准在fresh process逐一测；shared86显存比例0.85而单模型0.35，峰值按各自实际资源设置披露。",
            "GPU整卡快照可能包含其他进程；本表峰值为当前进程PyTorch allocated/reserved和累计RSS，不是整卡占用。",
            "本次为实际背景GPU负载下的三scene测量；三个fresh process各时刻背景利用率可能变化，不作细小速度差的性能宣称，也不是受控独占GPU吞吐比较。",
            "完整冷进程端到端耗时未测；只列初始化组成、首片预热和暖pipeline。",
            "旧74/补36均为真实已缓存特征头训练；24重复run共14400step已计费，86是最终模型资产数。",
            "研究诊断及数值验证只汇总显式提供的终态stage，缺记录不等于零成本。"],inputs=inputs.finish())
    report["report_sha256"]=digest(report)
    return report


def markdown(report):
    c=report["costs"]
    shared=c["shared_evaluation"]
    lines=["# 固定86模型成本汇总","","本表只汇总真实记录；不读取query GT或预测NPZ。训练、共享研究评估和独立单模型延时分别报告。","",
        "| 项目 | 实际结果 |","|---|---:|",
        "| 离线支持缓存阶段墙钟 | %.4f s |"%c["offline_cache"]["stage_wall_seconds"],
        "| 原头训练 | 74 run / 45000 step |","| LF1补训及重复B2 | 36 run / 18000 step |",
        "| 头训练累计 | 110 run / 63000 step（重复实耗不扣） |",
        "| 头训练阶段墙钟合计 | %.4f s |"%c["head_training"]["stage_wall_seconds"],
        "| 86共享评估 | 50 scene / 4300预测文件 |",
        "| 86共享评估阶段墙钟 | %.4f s |"%shared["timing_totals"]["stage_wall_seconds"],"",
        "## 独立单模型前三场景","","每个模型一个fresh process，只在GPU保留一个头；暖pipeline包含几何准备、推理和finalize。不是共享86耗时的摊分。","",
        "| 模型 | 三scene暖pipeline/s | scene均值/s | 原点/s | allocated峰值/MiB | reserved峰值/MiB |","|---|---:|---:|---:|---:|---:|"]
    for r in c["single_model"]:
        w=r["warm"]
        lines.append("| %s | %.4f | %.4f | %.2f | %.2f | %.2f |"%(r["candidate"],w["warm_pipeline_seconds"],w["mean_scene_seconds"],w["raw_points_per_second"],w["peak_cuda_allocated_bytes"]/1048576,w["peak_cuda_reserved_bytes"]/1048576))
    lines += ["","## 初始化与验证开销","","完整冷进程延时未测。初始化包含86个CPU头的加载/校验和释放；预热只执行首片段，新形状仍可能触发固定单候选profiling。","",
        "| 模型 | 初始化已测组成合计/s | 首片预热/s | 完整4300预检/s（不计暖延时） |","|---|---:|---:|---:|"]
    for r in c["single_model"]:
        lines.append("| %s | %.4f | %.4f | %.4f |"%(r["candidate"],r["startup"]["measured_component_seconds_sum"],r["startup"]["components"]["first_fragment_warmup_seconds"],r["preflight"]["seconds"]))
    overhead=c["research_overhead"]
    lines += ["","## 研究成本边界","","新旧全模型评估、诊断与数值验证未计入方法单次部署。以下是有记录的阶段，不是完整研究总预算。","",
        "| 记录 | 阶段墙钟/s |","|---|---:|", "| 新86共享评估 | %.4f |"%overhead["new_shared_evaluation_seconds"]]
    historical=overhead["historical_shared_evaluation"]
    lines.append("| 旧68共享评估 | %s |"%("未提供" if historical is None else "%.4f"%historical["stage_wall_seconds"]))
    for row in overhead["diagnostic_and_numerical_validation_stages"]:
        lines.append("| %s（%s，rc=%d） | %.4f |"%(row["label"],row["status"],row["returncode"],row["stage_wall_seconds"]))
    if not overhead["diagnostic_and_numerical_validation_stages"]:
        lines.append("| 诊断/数值验证stage计时 | 未提供；不按零计 |")
    lines += ["","## 核验与限制",""]+["- "+s for s in report["limitations"]]
    lines += ["","所有输入文件、精确计时、110条训练记录和9条单模型场景记录见`costs.json`。","", "报告自哈希：`"+report["report_sha256"]+"`。",""]
    return "\n".join(lines)


def publish(args):
    output=Path(args.out).resolve()
    need(not output.exists(),"输出目录必须全新")
    report=build(args)  # Missing/invalid inputs publish nothing, no partial PASS.
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".fixed86-costs-",dir=str(output.parent)))
    try:
        for name,text in (("costs.json",json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"),("固定86成本汇总.md",markdown(report))):
            with (staging/name).open("x",encoding="utf-8",newline="\n") as f:
                f.write(text)
        need(not output.exists(),"输出在汇总期间已存在")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def self_test():
    count=0
    for value in (-1,float("nan"),True):
        try:
            number(value,"bad")
        except ValueError:
            count+=1
        else:
            raise AssertionError("invalid cost accepted")
    need(len(expected_models())==86 and len(MODEL_IDS)==3,"coverage")
    count+=1
    # Timing cannot hide full preflight inside warm inference arithmetic.
    try:
        close(110.,10.,"preflight must remain separate")
    except ValueError:
        count+=1
    else:
        raise AssertionError("mixed preflight accepted")
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        p=root/"stage.json"
        s=dict(status="completed",returncode=0,started_unix=100.,finished_unix=105.,elapsed_seconds=5.,argv=["python","--out","/run"])
        p.write_text(json.dumps(s),encoding="utf-8")
        ledger=Inputs()
        need(stage(ledger,p)["elapsed_seconds"]==5.,"valid stage")
        count+=1
        observed=dict(s,started_unix=1793990324.260352,finished_unix=1793990353.3360214,
            elapsed_seconds=29.07567071914673)
        p.write_text(json.dumps(observed),encoding="utf-8")
        need(stage(Inputs(),p)["elapsed_seconds"]==observed["elapsed_seconds"],"real1.192us two-call gap rejected")
        count+=1
        for drift in (-.002,.002):
            altered=dict(observed,elapsed_seconds=observed["finished_unix"]-observed["started_unix"]+drift)
            p.write_text(json.dumps(altered),encoding="utf-8")
            try:
                stage(Inputs(),p)
            except ValueError:
                count+=1
            else:
                raise AssertionError("stage drift beyond1ms accepted")
        s["elapsed_seconds"]=6.;p.write_text(json.dumps(s),encoding="utf-8")
        try:
            stage(Inputs(),p)
        except ValueError:
            count+=1
        else:
            raise AssertionError("bad stage duration accepted")
        try:
            ledger.finish()
        except ValueError:
            count+=1
        else:
            raise AssertionError("changed input accepted")
        p.write_text('{"a":1,"a":2}',encoding="utf-8")
        try:
            Inputs().read(p)
        except ValueError:
            count+=1
        else:
            raise AssertionError("duplicate JSON accepted")
        try:
            Inputs().read(root/"missing.json")
        except ValueError:
            count+=1
        else:
            raise AssertionError("missing real input accepted")
    candidate_rows=[dict(model_id=mid,process=dict(pid=i+100,uuid="test-process-%d"%i,hostname="synthetic"),
        environment=dict(device="synthetic")) for i,mid in enumerate(MODEL_IDS)]
    fresh_processes(candidate_rows)
    count+=1
    for mutate in (lambda r:r.pop(),lambda r:r[1]["process"].__setitem__("pid",r[0]["process"]["pid"]),
        lambda r:r[1]["process"].__setitem__("uuid",r[0]["process"]["uuid"]),
        lambda r:r[1].__setitem__("model_id",r[0]["model_id"]),lambda r:r[1]["environment"].__setitem__("device","other")):
        changed=deepcopy(candidate_rows);mutate(changed)
        try:
            fresh_processes(changed)
        except ValueError:
            count+=1
        else:
            raise AssertionError("invalid fresh process/model coverage accepted")
    valid=dict(models=86,scenes=50,predictions=4300,seconds=10.)
    validate_preflight(valid);count+=1
    for changed in (dict(valid,predictions=3400),dict(valid,scenes=3),dict(valid,models=True),dict(valid,seconds=-1.)):
        try:
            validate_preflight(changed)
        except ValueError:
            count+=1
        else:
            raise AssertionError("incomplete preflight accepted")
    marker=dict(scene="0000000001",num_raw_points=10,predictions={MODEL_IDS[0]:dict(sha256="a"*64)})
    raw=dict(scene="0000000001",scene_index=0,raw_points=10,predictions_exact=True,reference_file_sha256="a"*64)
    raw_reference_check(raw,marker,MODEL_IDS[0],0);count+=1
    for changed in (dict(raw,predictions_exact=False),dict(raw,reference_file_sha256="b"*64),dict(raw,scene_index=1)):
        try:
            raw_reference_check(changed,marker,MODEL_IDS[0],0)
        except ValueError:
            count+=1
        else:
            raise AssertionError("different raw reference accepted")
    return dict(passed=True,synthetic_only=True,checks=count,real_cost_report_created=False)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions-meta")
    p.add_argument("--cost-report",action="append",default=[])
    p.add_argument("--training-costs",default=str(ROOT/"thesis/training_costs_v1/training_costs.json"))
    p.add_argument("--supplement-summary",default=str(ROOT/"evidence/lf1_supplement_v1/train/training_summary.json"))
    p.add_argument("--supplement-stage",default=str(ROOT/"evidence/lf1_supplement_v1/train/status.json"))
    p.add_argument("--historical-prediction-costs")
    p.add_argument("--research-stage",action="append",default=[])
    p.add_argument("--path-map",action="append",default=[])
    defaults={"prediction-code-root":ROOT/"round2/fixed_prediction","benchmark-source":ROOT/"round2/fixed_benchmark/benchmark_single_model.py",
        "old-code-root":ROOT/"run_snapshots/verify04","shared-code-root":ROOT/"round2", "runtime-source":ROOT/"round2/fixed_spconv_runtime.py",
        "policy":ROOT/"round2/fixedpolicy01/policy.json","numerical-validation":ROOT/"evidence/round2_confirmation_v1/audits/fixed_numerical_validation01.json",
        "validation-source":ROOT/"round2/validate_fixed_spconv_numerics.py","training-cost-source":ROOT/"round2/summarize_training_costs.py",
        "historical-cost-source":ROOT/"round2/summarize_prediction_costs.py",
        "val-split":ROOT/"run_snapshots/verify04/evidence/remote_registration_20261106/nvs_sem_val.txt"}
    for name,value in defaults.items():
        p.add_argument("--"+name,default=str(value))
    p.add_argument("--out")
    p.add_argument("--self-test",action="store_true")
    return p


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args=parser().parse_args()
    try:
        if args.self_test:
            result=self_test()
        else:
            need(args.predictions_meta and args.out and len(args.cost_report)==3,"需predictions-meta、三个cost-report及全新out")
            report=publish(args)
            result=dict(passed=True,schema=report["schema"],out=str(Path(args.out).resolve()),report_sha256=report["report_sha256"],
                actual_runs=110,actual_optimizer_steps=63000,single_models=3,verified_input_files=len(report["inputs"]))
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps(dict(passed=False,error=type(exc).__name__+": "+str(exc)),ensure_ascii=False))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
