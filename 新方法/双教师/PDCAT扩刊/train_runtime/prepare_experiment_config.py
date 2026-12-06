"""Build a paired training configuration from completed, budget-bound inputs."""

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from holdout_split import load_holdout_manifest, resolve_manifest_path

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
REGISTRATION = re.compile(r"(sc200|scpp)_k(1|5)_r([1-5])\Z")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expression(node, names):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return copy.deepcopy(names[node.id])
    if isinstance(node, (ast.List, ast.Tuple)):
        result = [expression(x, names) for x in node.elts]
        return tuple(result) if isinstance(node, ast.Tuple) else result
    if isinstance(node, ast.Dict):
        require(all(k is not None for k in node.keys), "configuration unpacking is unsupported")
        return {expression(k, names): expression(v, names) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = expression(node.operand, names)
        require(isinstance(value, (int, float)) and not isinstance(value, bool), "invalid signed constant")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        require(len(node.args) <= 1 and all(k.arg is not None for k in node.keywords),
                "only a literal mapping and dict keywords are allowed")
        result = expression(node.args[0], names) if node.args else {}
        require(isinstance(result, dict), "dict positional argument must be a resolved mapping")
        result = dict(result)
        result.update({k.arg: expression(k.value, names) for k in node.keywords})
        return result
    raise ValueError("configuration contains executable or unsupported syntax: " + ast.dump(node)[:120])


def load_original(path):
    names = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        require(isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name), "original config must contain only resolved assignments")
        name = node.targets[0].id
        require(not name.startswith("__") and name not in names, "duplicate/hidden configuration field")
        names[name] = expression(node.value, names)
    require("_base_" not in names and all(k in names for k in ("model", "data", "optimizer", "scheduler")),
            "configuration snapshot is not fully resolved")
    return names


def static_class_weights(bank_root, manifest, n_classes, selected_samples=None):
    """Use the same stored-bank formula in all four settings, never old k5 weights."""
    require(isinstance(n_classes, int) and n_classes > 12, "bank must contain novel classes")
    records = manifest["records"]
    if selected_samples is not None:
        require(len(selected_samples) == len(set(selected_samples))
                and all(rel in records for rel in selected_samples),
                "bank does not cover the selected training inventory")
        records = {rel: records[rel] for rel in selected_samples}
    counts = np.zeros(n_classes, dtype=np.int64)
    for row in records.values():
        path = Path(bank_root) / row["path"]
        require(path.resolve().is_relative_to(Path(bank_root).resolve()) if hasattr(Path(), "is_relative_to")
                else Path(bank_root).resolve() in path.resolve().parents, "anchor path escapes bank")
        require(digest(path) == row["sha256"], "bank changed during class-weight construction")
        with np.load(str(path), allow_pickle=False) as data:
            labels = np.asarray(data["segment"])
        require(labels.ndim == 1 and np.issubdtype(labels.dtype, np.signedinteger), "invalid anchor target")
        require(np.all((labels == -1) | ((labels >= 12) & (labels < n_classes))), "invalid anchor class")
        counts += np.bincount(labels[labels >= 0].astype(np.int64), minlength=n_classes)
    raw = 1 / np.sqrt(counts[12:].astype(np.float64) + 5000.0)
    raw /= raw.mean()
    weights = np.ones(n_classes, dtype=np.float64)
    weights[12:] = np.clip(raw, 0.5, 3.0)
    return weights.tolist(), counts.tolist()


def transform_config(original, *, adapter_root, dataset, registration, shot, fold,
                     anchor_bank, instance_dir, n_train, class_names, base_names,
                     class_weights, phase1, vlm, save_path, variant,
                     pilot_epochs=8, reliability_json=None, holdout_manifest=None):
    match = REGISTRATION.fullmatch(registration)
    require(match is not None and match.group(1) == dataset
            and int(match.group(2)) == shot and int(match.group(3)) == fold,
            "registration/data/shot/fold mismatch")
    require(variant in {"C", "A", "B", "AB"}, "unknown global candidate")
    require(isinstance(pilot_epochs, int) and 0 <= pilot_epochs <= 80, "invalid pilot epoch prefix")
    require(n_train // 2 > 0 and (n_train // 2) % 4 == 0, "loader would have a partial accumulation group")
    if holdout_manifest is not None:
        require(n_train % 8 == 0, "holdout training inventory must be divisible by eight")
        require(pilot_epochs in (0, 8), "holdout mode requires an eight-epoch pilot or formal training")
    cfg = copy.deepcopy(original)
    require(cfg["epoch"] == 80 and cfg["eval_epoch"] == 80, "unexpected original epoch schedule")
    require(cfg["model"]["num_base_classes"] == len(base_names)
            and cfg["model"]["num_novel_classes"] == len(class_names) - len(base_names), "student class dimensions changed")
    require(len(base_names) == 12 and len(class_weights) == len(class_names), "incorrect class-weight space")
    cfg.update(weight="", resume=False, evaluate=False, test_only=False,
               save_path=str(save_path), num_worker=2, batch_size=2,
               epoch=80, eval_epoch=80, mix_prob=0,
               backbone_weight=str(phase1), vlm_3d_weight=str(vlm),
               regis_train_list=["regis" + str(fold)], k_shot=shot, nb_mix_blks=3,
               train={"type": "PDCATExtTrainer"}, noise_class_ids=None,
               class_weight=class_weights, anchor_w_alpha=3.0, anchor_w_tau=0.6,
               dual_teacher_accum_steps=4, dual_teacher_expected_micro_batch=2,
               pdcat_enable_a=variant in {"A", "AB"}, pdcat_enable_b=variant in {"B", "AB"},
               pilot_optimizer_steps=pilot_epochs * (n_train // 2 // 4),
               pdcat_max_group_seconds=600, deadline_utc8="2026-11-28T00:00:00+08:00")
    if holdout_manifest is not None:
        cfg["pilot_optimizer_steps"] = 0
        cfg["pdcat_pilot_epochs"] = pilot_epochs
        cfg["pdcat_holdout_every"] = 1
    cfg["custom_imports"] = {"imports": ["pointcept.datasets.strict_datasets", "pdcat_trainer"],
                             "allow_failed_imports": False}
    cfg["hooks"] = [h for h in cfg["hooks"]
                    if "Evaluator" not in str(h.get("type", "")) and "Tester" not in str(h.get("type", ""))
                    and h.get("type") != "CheckpointLoader"]
    train_transform = copy.deepcopy(original["data"]["train"]["transform"])
    for item in train_transform:
        if item.get("type") == "Collect":
            keys = [k for k in item["keys"] if k != "anchor_teacher"]
            if "normal" not in keys:
                keys.append("normal")
            item["keys"] = tuple(keys)
    cfg["data"]["train"] = {
        "type": "PDCATStrictTrainDataset", "adapter_root": str(adapter_root),
        "dataset": dataset, "registration": registration,
        "split": "train" if dataset == "sc200" else "train_grid1mm_chunk6x6_stride3x3",
        "k_shot": shot, "seed": fold * 10, "nb_mix_blks": 3,
        "anchor_bank": str(anchor_bank), "instance_evidence_dir": str(instance_dir),
        "require_bank": True, "support_plan": None, "epoch": None,
        "transform": train_transform, "loop": 1,
    }
    if holdout_manifest is not None:
        holdout_transform = copy.deepcopy(train_transform)
        collect_count = 0
        for item in holdout_transform:
            if item.get("type") == "Collect":
                collect_count += 1
                omit = {"mask", "loss_mask", "anchor_conf", "anchor_teacher", "anchor_mask", "anchor_weight"}
                keys = [key for key in item["keys"] if key not in omit]
                for key in ("coord", "grid_coord", "segment", "color", "normal"):
                    if key not in keys:
                        keys.append(key)
                item["keys"] = tuple(keys)
        require(collect_count == 1, "holdout transform requires exactly one Collect")
        cfg["data"]["train"]["holdout_manifest"] = str(holdout_manifest)
        cfg["data"]["pdcat_holdout"] = {
            "type": "PDCATTrainingHoldoutDataset", "adapter_root": str(adapter_root),
            "dataset": dataset, "registration": registration,
            "split": cfg["data"]["train"]["split"], "k_shot": shot, "seed": fold * 10,
            "holdout_manifest": str(holdout_manifest), "transform": holdout_transform, "loop": 1,
        }
    support_key = "regis" + str(fold)
    support_transform = copy.deepcopy(original["data"][support_key]["transform"])
    cfg["data"][support_key] = {
        "type": "PDCATStrictSupportDataset", "adapter_root": str(adapter_root),
        "dataset": dataset, "registration": registration, "split": "train",
        "transform": support_transform, "loop": 1, "seed": fold * 10, "k_shot": shot,
    }
    for key in list(cfg["data"]):
        if re.fullmatch(r"regis[1-5]", key) and key != support_key:
            del cfg["data"][key]
    cfg["data"]["num_bases"] = len(base_names)
    cfg["data"]["num_base_novels"] = len(class_names)
    cfg["data"]["val"] = None
    if cfg["pdcat_enable_a"]:
        require(reliability_json is not None, "A requires a fitted training-only reliability model")
        cfg["pdcat_reliability_json"] = str(reliability_json)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--variant", choices=("C", "A", "B", "AB"), required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--reliability-json", type=Path)
    parser.add_argument("--pilot-epochs", type=int, default=8)
    parser.add_argument("--run-name")
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = "p1b_holdout_r1" if args.holdout_manifest is not None else "initial"
    require(re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name) is not None, "invalid experiment run name")
    match = REGISTRATION.fullmatch(args.registration)
    require(match is not None, "invalid registration")
    dataset, shot, fold = match.group(1), int(match.group(2)), int(match.group(3))
    adapter_raw = args.adapter.read_bytes()
    adapter = json.loads(adapter_raw.decode("utf-8"))
    require(adapter.get("complete") is True, "budget export incomplete")
    adapter_sha = hashlib.sha256(adapter_raw).hexdigest()
    reg_row = adapter["registrations"][args.registration]
    registry_path = args.adapter.parent / reg_row["path"]
    require(digest(registry_path) == reg_row["sha256"], "registration changed")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    ds = adapter["datasets"][dataset]
    bank_path, instance_path = args.bank / "manifest.json", args.instance_dir / "manifest.json"
    inputs = {"budget": {"path": str(args.adapter), "sha256": adapter_sha},
              "registration": {"path": str(registry_path), "sha256": digest(registry_path)}}
    holdout = None
    if args.holdout_manifest is not None:
        args.holdout_manifest = resolve_manifest_path(args.adapter.parent, args.holdout_manifest)
        holdout = load_holdout_manifest(args.adapter, args.holdout_manifest, dataset, args.registration)
        require(holdout["adapter_sha256"] == adapter_sha, "adapter changed during holdout validation")
        inputs["holdout"] = {"path": str(args.holdout_manifest), "sha256": digest(args.holdout_manifest)}
    manifests = {}
    for kind, path, schema in (("bank", bank_path, "pdcat_budget_anchor_bank_v1"),
                               ("instances", instance_path, "pdcat_instance_evidence_v1")):
        m = json.loads(path.read_text(encoding="utf-8"))
        require(m.get("schema") == schema and m.get("complete") is True
                and m.get("adapter_sha256") == adapter_sha and m.get("dataset") == dataset
                and m.get("registration") == args.registration and m.get("shot") == shot
                and m.get("fold") == fold and m.get("support_sha256") == registry["support_sha256"],
                kind + " identity mismatch or incomplete")
        manifests[kind] = m
        inputs[kind] = {"path": str(path), "sha256": digest(path)}
    require(manifests["instances"]["classes"] == ds["classes"], "instance class order changed")
    require(sum(int(r["valid_count"]) for r in manifests["instances"]["records"].values()) > 0,
            "instance evidence is globally unavailable")
    original_manifest = json.loads((BASE / "p0/original_configs_manifest.json").read_text(encoding="utf-8"))
    original_row = original_manifest["entries"][args.registration]
    require(digest(original_row["path"]) == original_row["sha256"], "original config changed")
    original = load_original(original_row["path"])
    selected_samples = None if holdout is None else holdout["train_samples"]
    weights, counts = static_class_weights(args.bank, manifests["bank"], len(ds["classes"]), selected_samples)
    if args.variant in ("A", "AB"):
        require(args.reliability_json is not None, "missing fitted A model")
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from pdcat_trainer import reliability_from_payload
        payload = json.loads(args.reliability_json.read_text(encoding="utf-8"))
        reliability_from_payload(payload, registry["support_sha256"], ds["classes"])
        inputs["reliability"] = {"path": str(args.reliability_json), "sha256": digest(args.reliability_json)}
    cfg = transform_config(original, adapter_root=args.adapter.parent, dataset=dataset,
                           registration=args.registration, shot=shot, fold=fold,
                           anchor_bank=args.bank, instance_dir=args.instance_dir,
                           n_train=len(manifests["bank"]["records"]) if holdout is None else len(selected_samples),
                           class_names=ds["classes"],
                           base_names=ds["base_names"], class_weights=weights,
                           phase1=BASE / "assets" / ("phase1_" + dataset) / "model_best.pth",
                           vlm=BASE / "repo/pretrain_weights/sparseunet32_636.pth",
                           save_path=BASE / "runs" / ("pilot" if args.pilot_epochs else "formal") / args.run_name / args.registration / args.variant,
                           variant=args.variant, pilot_epochs=args.pilot_epochs,
                           reliability_json=args.reliability_json, holdout_manifest=args.holdout_manifest)
    text = "\n".join(k + " = " + pprint.pformat(v, width=100, sort_dicts=False) for k, v in cfg.items()) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as fp:
        fp.write(text)
    protocol = {"schema": "pdcat_paired_training_protocol_v1", "registration": args.registration,
                "variant": args.variant, "config_sha256": digest(args.output), "inputs": inputs,
                "pilot_epoch_prefix": args.pilot_epochs, "lr_schedule_epochs": 80,
                "pilot_optimizer_steps": cfg["pilot_optimizer_steps"],
                "static_class_weights": weights, "anchor_counts": counts,
                "baseline_changes": ["strict support budget", "corrected point-alignment pipeline",
                                     "current fixed teacher predictions and exact source-geometry projection",
                                     "scene-class cap 4096; no invented per-instance cap without instance IDs",
                                     "all-four-setting static rarity weights recomputed from this bank",
                                     "noise shortlist from full novel GT disabled"],
                "training_started": False}
    if holdout is not None:
        protocol["holdout_split_sha256"] = holdout["split_sha256"]
        protocol["train_sample_count"] = len(holdout["train_samples"])
        protocol["truncated_samples"] = holdout["truncated_samples"]
        protocol["baseline_changes"].append("class weights restricted to retained training samples")
    with args.output.with_suffix(".protocol.json").open("x", encoding="utf-8") as fp:
        json.dump(protocol, fp, indent=2)
        fp.write("\n")
    print(json.dumps({"config": str(args.output), "variant": args.variant,
                      "registration": args.registration, "pilot_updates": cfg["pilot_optimizer_steps"],
                      "training_started": False}))


if __name__ == "__main__":
    main()
