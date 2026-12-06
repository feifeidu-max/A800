"""冻结配置的全注册支持训练：k1=18*10步，k5=90*10步，无任何评分。

只显式加载作者旧代码与已冻结开发代码，复用算法但不修改开发器的60条约束。
缓存目录 k{shot}_trial{trial}/，注册文件 k{shot}_trial{trial}.json。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
CLASSES = tuple(range(12, 30))
SYNTHETIC_CLASSES = tuple(range(12, 16))
FEATURE_SEED = 20261106
TRAINING = dict(passes=10, learning_rate=.001, weight_decay=.01, positive_points=1024,
    unlabelled_points=1024, gradient_clip=5., source_confidence_threshold=.9, optimizer="AdamW",
    validation_chunk_points=2048, checkpoint_selection="fixed last step only")
CANDIDATE_SETTINGS = {
    "B1": ("random", 0., 0., "uniform"), "A1": ("random", 0., .1, "uniform"),
    "B2_ORTH": ("random", 1., 0., "uniform"), "B3_COPY": ("copy", 1., 0., "uniform"),
    "B4_IMPRINT": ("imprint_copy", 1., 0., "uniform"),
    "D1_DISTILL": ("imprint_copy", 1., 1., "uniform"),
    "R1_BALANCED": ("imprint_copy", 1., 1., "class_balanced"),
    "R2_AWARE": ("imprint_copy", 1., 1., "class_balanced_novel_aware")}
LINEAR_SETTINGS = {
    "LF0": ("linear_full", 0., 0., "uniform"), "LF01": ("linear_full", 0., .1, "uniform"),
    "LF1": ("linear_full", 0., 1., "uniform"), "LR0": ("linear_residual", 0., 0., "uniform"),
    "LR01": ("linear_residual", 0., .1, "uniform"), "LR1": ("linear_residual", 0., 1., "uniform")}
LINEAR_TRAINABLE = frozenset(("novel_classifier.weight", "novel_classifier.bias"))
ENTRY_FIELDS = frozenset(("relative_path", "parent_scene", "scene", "chunk", "raw_class_id",
                          "internal_class_id", "shot", "trial"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def omit(value, key):
    return {k: v for k, v in value.items() if k != key}


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def load_modules(code_root, development_code_root):
    path = Path(development_code_root).resolve() / "run_development.py"
    require(path.is_file(), "Missing explicit frozen development module")
    loader = importlib.util.spec_from_file_location("frozen_confirmation_development", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    require(Path(module.__file__).resolve() == path, "Development module origin mismatch")
    return module, module.load_old_code(code_root)


def load_linear_module(linear_code_root):
    require(linear_code_root is not None, "Linear candidates require explicit --linear-code-root")
    path = Path(linear_code_root).resolve() / "linear_head.py"
    require(path.is_file(), "Missing explicit registered linear head module")
    loader = importlib.util.spec_from_file_location("frozen_confirmation_linear_head", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    require(Path(module.__file__).resolve() == path and hasattr(module, "LinearNovelHead"), "Wrong linear module")
    return module


def head_kind(candidate):
    return "linear" if candidate["id"] in LINEAR_SETTINGS else "prototype"


def feature_space(candidate):
    require(head_kind(candidate) == "linear", "Only linear heads have a feature_space")
    return LINEAR_SETTINGS[candidate["id"]][0][len("linear_"):]


def parameter_counts(old, head, candidate):
    if head_kind(candidate) == "prototype":
        return old.runner.parameter_counts(head)
    named = dict(head.named_parameters())
    require(set(named) == set(head.state_dict()) == old.runner.BASE_NAMES | LINEAR_TRAINABLE,
            "Linear head requires exactly four source and two novel tensors")
    require({n for n, p in named.items() if p.requires_grad} == LINEAR_TRAINABLE,
            "Only linear novel weight and bias may train")
    require(tuple(head.novel_classifier.weight.shape) == (18, 256)
            and tuple(head.novel_classifier.bias.shape) == (18,)
            and head.feature_space == feature_space(candidate), "Linear head shape/subspace differs")
    return dict(total=sum(p.numel() for p in named.values()),
        trainable=sum(p.numel() for n, p in named.items() if n in LINEAR_TRAINABLE),
        frozen_source_head=sum(p.numel() for n, p in named.items() if n in old.runner.BASE_NAMES),
        backbone_loaded=False, by_parameter={n: dict(numel=p.numel(), requires_grad=p.requires_grad) for n, p in named.items()})


def prepare_registered_head(dev, old, source_state, candidate, entries, full, seed, *, linear=None):
    if head_kind(candidate) == "prototype":
        return dev.prepare_head(old, source_state, candidate, entries, full, seed)
    require(linear is not None, "Explicit linear module is required")
    dev.whitelist(entries, full["train_entry_ids"], full["train_parents"])
    source = old.head.CrossDomainHead.from_source_state(source_state, old.head.SOURCE_BASE_NAMES, seed=seed)
    head = linear.LinearNovelHead(source, seed, feature_space(candidate))
    parameter_counts(old, head, candidate)
    base_hash = old.train.tensor_state_hash(source, ("base_proto", "classifier"))
    for name in old.runner.BASE_NAMES:
        require(head.state_dict()[name].data_ptr() != source.state_dict()[name].data_ptr()
                and torch.equal(head.state_dict()[name], source.state_dict()[name]), "Linear source copy aliases/changes source")
    old.runner._assert_base(head, base_hash)
    initial_hash = old.train.tensor_state_hash(head)
    return head, dict(init=candidate["init"], feature_space=feature_space(candidate),
        random_initial_head_sha256=initial_hash, initial_head_sha256=initial_hash,
        frozen_base_sha256=base_hash, seed=seed), None


def checkpoint_payload(old, head, candidate, **kwargs):
    payload = old.runner.head_payload(head, **kwargs)
    payload["head_type"] = head_kind(candidate)
    if head_kind(candidate) == "linear":
        payload.update(schema="cross_domain_linear_head_v1", feature_space=feature_space(candidate),
                       state_dict_contract="6 head tensors only; frozen source4 plus novel linear weight/bias; source12 then target18")
    return payload


def validate_spec(spec, source_hash):
    require(spec.get("schema") == "cross_domain_confirmation_training_v1", "Wrong confirmation spec")
    for key in ("protocol_sha256", "source_checkpoint_sha256", "selected_from_development"):
        require(isinstance(spec.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", spec[key]), "Invalid hash: " + key)
    require(spec["source_checkpoint_sha256"] == source_hash, "Wrong source checkpoint")
    require(spec.get("seeds") == [20261106, 20261107], "Changed fixed initialization seeds")
    require(spec.get("training") == TRAINING, "Changed registered training settings/budget")
    require(spec.get("resources") == dict(gpu=7, device="cuda:0", memory_fraction=.85, concurrent_processes=1),
            "Only the fixed GPU7 resource spec is accepted")
    require(spec.get("feature_seed", FEATURE_SEED) == FEATURE_SEED, "Changed feature seed")
    experiments = spec.get("experiments", [])
    seen = set()
    require(bool(experiments), "No registered experiments")
    for e in experiments:
        require(set(e) == {"shot", "trial"} and type(e["shot"]) is int and type(e["trial"]) is int
                and e["shot"] in (1, 5) and e["trial"] in range(1, 6), "Invalid shot/trial")
        pair = (e["shot"], e["trial"])
        require(pair not in seen, "Repeated shot/trial")
        seen.add(pair)
    candidates = spec.get("candidates", [])
    require(bool(candidates) and len({c["id"] for c in candidates}) == len(candidates), "Duplicate/no candidates")
    registered = {**CANDIDATE_SETTINGS, **LINEAR_SETTINGS}
    for c in candidates:
        require(c["id"] in registered and c.get("role") in ("baseline", "method", "ablation"),
                "Candidate/role was not registered")
        require(tuple(c[k] for k in ("init", "orth_weight", "anchor_weight", "anchor")) == registered[c["id"]],
                "Candidate algorithm changed after development")
        require(c.get("novel_similarity_quantile") == (.1 if c["id"] == "R2_AWARE" else None),
                "Changed novel-aware quantile")
        require(c.get("head_type", head_kind(c)) == head_kind(c), "Candidate head_type differs")
        if head_kind(c) == "linear":
            require(c.get("feature_space", feature_space(c)) == feature_space(c), "Changed registered linear feature space")
    baseline = [c["id"] for c in candidates if c["role"] == "baseline"]
    require(len(baseline) == 1, "Exactly one paired baseline is required")
    return baseline[0]


def validate_registration(old, registration, protocol, split_info, experiment):
    require(registration.get("manifest_sha256") == digest(omit(registration, "manifest_sha256")), "Registration self-hash differs")
    shot, trial = experiment["shot"], experiment["trial"]
    require((registration["shot"], registration["trial"], registration["seed"]) == (shot, trial, trial * 10),
            "Registration does not match requested shot/trial")
    require(registration.get("labels_opened") is False and registration.get("gpu_used") is False
            and registration.get("train_val_overlap") == [], "Not an annotation-free isolated registration")
    require(registration["protocol_sha256"] == protocol["protocol_sha256"], "Registration/protocol mismatch")
    for split in ("train", "val"):
        require(registration[split + "_split_sha256"] == split_info[split + "_sha256"], "Official split hash changed")
    require(all(set(e) == ENTRY_FIELDS for e in registration["entries"]), "Unexpected registration fields")
    old.cache.validate_registration(registration, protocol, split_info["train"], split_info["val"], require_all=False)
    counts = Counter(e["internal_class_id"] for e in registration["entries"])
    require(counts == {c: shot for c in CLASSES} and registration["entry_count"] == 18 * shot,
            "Every novel class must have exactly K registered entries")
    require(registration["parent_scene_count"] == len({e["parent_scene"] for e in registration["entries"]}),
            "Parent count differs")


def validate_full_entries(old, entries, registration, *, synthetic=False):
    shot, trial = registration["shot"], registration["trial"]
    require(type(shot) is int and shot in (1, 5) and type(trial) is int and trial in range(1, 6), "Invalid support budget")
    classes = SYNTHETIC_CLASSES if synthetic else CLASSES
    old.train.validate_entries(entries, registration["protocol_sha256"], old.cache.SOURCE_SHA256,
                               registration, require_all_novel=not synthetic)
    lookup = {e["relative_path"]: e for e in registration["entries"]}
    require(len(lookup) == len(entries) == len(classes) * shot and {e["entry_id"] for e in entries} == set(lookup),
            "Training requires the entire registration, never a subset")
    require(Counter(e["authorized_class_id"] for e in entries) == {c: shot for c in classes},
            "Wrong per-class K-shot support count")
    for e in entries:
        r = lookup[e["entry_id"]]
        require((r["shot"], r["trial"]) == (shot, trial) and e["parent_scene"] == r["parent_scene"], "Mixed trial/parent")
    return dict(train_entry_ids=[e["entry_id"] for e in entries],
                train_parents=sorted({e["parent_scene"] for e in entries}))


def validate_cache(old, manifest, registration, spec):
    identity = manifest["identity"]
    require(manifest["status"] == "complete" and manifest["cache_identity_sha256"] == digest(identity), "Incomplete cache")
    require(identity["registration_manifest_sha256"] == digest(registration), "Cache registration differs")
    for key in ("protocol_sha256", "source_checkpoint_sha256"):
        require(identity[key] == spec[key], "Cache identity mismatch: " + key)
    require(identity.get("cache_seed") == FEATURE_SEED, "Feature seed differs")
    for key in ("registration_sha256", "train_split_sha256", "val_split_sha256"):
        require(identity[key] == registration[key], "Cache official provenance differs: " + key)
    if "registration_budget" in identity:
        require(identity["registration_budget"]["entries"] == registration["entry_count"], "Cache budget differs")
    require({e["entry_id"] for e in manifest["entries"]} == {e["relative_path"] for e in registration["entries"]},
            "Cache tuple coverage differs")
    registered = {e["relative_path"]: e for e in registration["entries"]}
    for e in manifest["entries"]:
        r = registered[e["entry_id"]]
        require(e["raw_class_id"] == r["raw_class_id"] and e["authorized_class_id"] == r["internal_class_id"]
                and (e["shot"], e["trial"]) == (r["shot"], r["trial"]), "Cache raw class/shot/trial differs")
    # Multi-trial extraction may use a new cache builder, but the head/data definitions must match.
    for name in ("head_train.py", "novel_head.py", "target_data.py", "target_adapter.py"):
        recorded = identity.get("implementation_sha256", {}).get(name)
        if recorded is not None:
            require(recorded == old.source_hashes[name], "Cached authored implementation changed: " + name)


def train_full_loop(dev, old, head, entries, registration, candidate, hp, *, seed, device="cpu", aware=None,
                    synthetic=False, on_record=None):
    device = torch.device(device)
    require(not synthetic or device.type == "cpu", "Synthetic seam is CPU only")
    validate_full_entries(old, entries, registration, synthetic=synthetic)
    require(type(hp["passes"]) is int and hp["passes"] >= 1, "Invalid passes")
    if not synthetic:
        require(hp == TRAINING, "Production requires 10 full passes and fixed hyperparameters")
    head.to(device).train()
    counts = parameter_counts(old, head, candidate)
    if head_kind(candidate) == "linear":
        require(candidate["orth_weight"] == 0 and aware is None, "Linear heads have no prototype loss or imprint mask")
    base_hash = old.train.tensor_state_hash(head, ("base_proto", "classifier"))
    data_hash = old.train.cache_hash(entries)
    parameters = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if aware is not None:
        aware = {k: v.to(device).detach() if isinstance(v, torch.Tensor) else v for k, v in aware.items()}
    # Same small geometry-independent probe before/after, on the actual training device.
    probe = torch.cat([e["features"][:1] for e in entries[:4]]).to(device)
    with torch.no_grad():
        reference_logits = head.source_logits(probe).detach().clone()
    fingerprint, exposure, records = "0" * 64, {e["entry_id"]: 0 for e in entries}, []
    totals = dict(ce=0., anchor=0., orth=0., loss=0., positive_points=0, unlabelled_points=0, protected_points=0)
    started, step = time.perf_counter(), 0
    for _ in range(hp["passes"]):
        for index in torch.randperm(len(entries), generator=generator).tolist():
            e = entries[index]
            target = e["support_target"]
            pos = old.train._sample(torch.nonzero(target >= 0).flatten(), hp["positive_points"], generator)
            unlabelled = old.train._sample(torch.nonzero(target == -1).flatten(), hp["unlabelled_points"], generator)
            ids = torch.cat((pos, unlabelled))
            features, labels = e["features"][ids].to(device), target[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(features)
            source = logits[:, :12].detach()
            ce = F.cross_entropy(logits[:len(pos)], labels[:len(pos)])
            anchor, mask = dev.protection_loss(logits, source, labels, mode=candidate["anchor"],
                threshold=hp["source_confidence_threshold"], aware=aware,
                residuals=dev.residual(features, head.base_proto) if aware is not None else None)
            orth = dev.orthogonality_loss(head) if head_kind(candidate) == "prototype" else logits.new_zeros(())
            loss = ce + candidate["anchor_weight"] * anchor + candidate["orth_weight"] * orth
            require(bool(torch.isfinite(loss)), "Nonfinite loss")
            loss.backward()
            require(all(p.grad is None for n, p in head.named_parameters() if n in old.runner.BASE_NAMES),
                    "Frozen source received a gradient")
            norm = torch.nn.utils.clip_grad_norm_(parameters, hp["gradient_clip"])
            require(bool(torch.isfinite(norm)), "Nonfinite gradient")
            optimizer.step()
            step += 1
            exposure[e["entry_id"]] += 1
            fingerprint = old.runner._sampling_fingerprint(fingerprint, e["entry_id"], e["point_id"][ids])
            values = dict(ce=float(ce.detach()), anchor=float(anchor.detach()), orth=float(orth.detach()),
                loss=float(loss.detach()), positive_points=len(pos), unlabelled_points=len(unlabelled), protected_points=int(mask.sum()))
            for key, value in values.items():
                totals[key] += value
            if step % 90 == 0 or step == len(entries) * hp["passes"]:
                old.runner._assert_base(head, base_hash)
                record = dict(step=step, total_steps=len(entries) * hp["passes"], gradient_norm=float(norm),
                              sampling_fingerprint=fingerprint, **values)
                records.append(record)
                log("training_record", candidate=candidate["id"], shot=registration["shot"],
                    trial=registration["trial"], seed=seed, **record)
                if on_record:
                    on_record(record)
    old.runner._assert_base(head, base_hash)
    with torch.no_grad():
        after = head.source_logits(probe)
    require(torch.equal(reference_logits, after), "Source logits changed on identical device/probe")
    require(old.train.cache_hash(entries) == data_hash and set(exposure.values()) == {hp["passes"]}, "Cache/exposure changed")
    return dict(steps=step, entry_count=len(entries), exposure=exposure, sampling_fingerprint=fingerprint,
        cache_sha256=data_hash, frozen_base_sha256=base_hash, final_head_sha256=old.train.tensor_state_hash(head),
        parameter_counts=counts, records=records, totals=totals,
        means={k: v / step for k, v in totals.items()}, elapsed_seconds=time.perf_counter() - started,
        checks=dict(frozen_base_unchanged=True, source_gradients_absent=True, source_logits_unchanged=True,
            cache_unchanged=True, exact_complete_registration=True, exact_exposure=True, finite=True,
            no_query_evaluation=True, no_support_evaluation=True))


def model_id(candidate, shot, trial, seed):
    return f"{candidate}_k{shot}_trial{trial}_seed{seed}"


def verify_completed(old, result, payload, identity, source_state, entries, *, linear=None):
    """Reuse is bound to committed identities, not recomputation of random CPU initialization."""
    require(result.get("status") == "complete" and result.get("run_identity") == identity
            and result.get("run_identity_sha256") == digest(identity), "Completed run identity mismatch")
    require(result.get("result_sha256") == digest(omit(result, "result_sha256")), "Result hash differs")
    kind = head_kind(identity["candidate"])
    schema = "cross_domain_linear_head_v1" if kind == "linear" else "cross_domain_head_v1"
    require(payload.get("schema") == schema and payload.get("status") == "complete"
            and payload.get("run_identity_sha256") == digest(identity), "Partial/wrong checkpoint")
    expected = dict(candidate=identity["candidate"]["id"], candidate_config=identity["candidate"],
        shot=identity["shot"], trial=identity["trial"], seed=identity["seed"], step=identity["expected_steps"],
        spec_sha256=identity["binding"]["spec_sha256"], cache_identity_sha256=identity["cache_identity_sha256"],
        cache_sha256=identity["cache_sha256"], config=identity["training"],
        protocol_sha256=identity["binding"]["protocol_sha256"],
        source_checkpoint_sha256=identity["binding"]["source_checkpoint_sha256"],
        source_head_file_sha256=identity["source_head_file_sha256"])
    require(all(payload.get(k) == v for k, v in expected.items()), "Checkpoint metadata differs")
    require(payload.get("head_type", kind) == result.get("head_type", kind) == kind, "Head type differs")
    trainable = LINEAR_TRAINABLE if kind == "linear" else old.runner.TRAINABLE_NAMES
    require(set(payload["state_dict"]) == trainable | old.runner.BASE_NAMES,
            "Checkpoint contains unexpected head tensors")
    if kind == "linear":
        require(payload.get("feature_space") == feature_space(identity["candidate"]), "Linear feature space differs")
    for name in old.runner.BASE_NAMES:
        require(torch.equal(payload["state_dict"][name], source_state[name]), "Checkpoint source weights changed")
    for tensor in payload["state_dict"].values():
        require(tensor.device.type == "cpu" and bool(torch.isfinite(tensor).all()), "Invalid completed tensor")
    # The temporary architecture only checks final tensor shapes/hashes. Its random values are never compared.
    head = old.head.CrossDomainHead.from_source_state(source_state, old.head.SOURCE_BASE_NAMES, seed=identity["seed"])
    if kind == "linear":
        require(linear is not None, "Explicit linear module required for checkpoint verification")
        head = linear.LinearNovelHead(head, identity["seed"], feature_space(identity["candidate"]))
    parameter_counts(old, head, identity["candidate"])
    head.load_state_dict(payload["state_dict"], strict=True)
    require(old.train.tensor_state_hash(head) == payload["head_sha256"] == result["head_sha256"], "Head tensor hash differs")
    require(old.train.tensor_state_hash(head, ("base_proto", "classifier")) == payload["frozen_base_sha256"]
            == result["frozen_base_sha256"] == identity["source_tensor_sha256"], "Frozen base hash differs")
    require(payload["initial_head_sha256"] == result["initial_head_sha256"], "Initialization provenance differs")
    train = result["training"]
    require(train["steps"] == identity["expected_steps"] and train["cache_sha256"] == identity["cache_sha256"]
            and train["final_head_sha256"] == payload["head_sha256"], "Training identity differs")
    require(train["exposure"] == {e["entry_id"]: identity["training"]["passes"] for e in entries}
            and all(train["checks"].values()), "Invalid completed exposure/checks")
    old.runner._assert_base(head, identity["source_tensor_sha256"])


def run_one(dev, old, entries, source_state, manifest, registration, candidate, spec, binding, *, seed,
            device, output, on_record=None, linear=None):
    full = validate_full_entries(old, entries, registration)
    shot, trial = registration["shot"], registration["trial"]
    mid = model_id(candidate["id"], shot, trial, seed)
    source_meta = manifest["source_head"]
    identity = dict(binding=binding, candidate=candidate, shot=shot, trial=trial, seed=seed,
        head_type=head_kind(candidate),
        device=str(device), training=spec["training"], expected_steps=shot * 18 * spec["training"]["passes"],
        registration_sha256=digest(registration), cache_identity_sha256=manifest["cache_identity_sha256"],
        cache_manifest_sha256=digest(manifest), cache_sha256=old.train.cache_hash(entries),
        source_head_file_sha256=source_meta["file_sha256"], source_tensor_sha256=source_meta["tensor_sha256"])
    checkpoint, result_path = output / f"head_{mid}.pth", output / f"result_{mid}.json"
    if result_path.exists():
        result = old.cache.read_json(result_path)
        require(checkpoint.is_file() and old.cache.sha256_file(checkpoint) == result["checkpoint_sha256"],
                "Committed checkpoint missing/changed")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        verify_completed(old, result, payload, identity, source_state, entries, linear=linear)
        log("run_skip_complete", model_id=mid)
        return result
    if checkpoint.exists():
        log("restart_uncommitted_run", model_id=mid)
    started = time.perf_counter()
    head, initialization, aware = prepare_registered_head(dev, old, source_state, candidate, entries, full, seed, linear=linear)
    require(initialization["frozen_base_sha256"] == source_meta["tensor_sha256"], "Wrong initial source head")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trained = train_full_loop(dev, old, head, entries, registration, candidate, spec["training"],
        seed=seed, device=device, aware=aware, on_record=on_record)
    payload = checkpoint_payload(old, head, candidate, arm=candidate["id"], seed=seed, step=trained["steps"],
        initial_hash=initialization["initial_head_sha256"], cache_identity=manifest["cache_identity_sha256"],
        protocol_hash=spec["protocol_sha256"], source_head_file_sha256=source_meta["file_sha256"])
    payload.update(status="complete", candidate=candidate["id"], candidate_config=candidate, shot=shot, trial=trial,
        config=spec["training"], spec_sha256=binding["spec_sha256"], data_sha256=identity["cache_sha256"],
        cache_sha256=identity["cache_sha256"], registration_sha256=identity["registration_sha256"],
        selected_from_development=spec["selected_from_development"], run_identity_sha256=digest(identity))
    old.cache.atomic_torch(checkpoint, payload)
    result = dict(schema="cross_domain_confirmation_run_v1", status="complete", model_id=mid,
        candidate=candidate["id"], role=candidate["role"], head_type=head_kind(candidate), shot=shot, trial=trial, seed=seed,
        run_identity=identity, run_identity_sha256=digest(identity), initialization=initialization,
        initial_head_sha256=initialization["initial_head_sha256"], head_sha256=trained["final_head_sha256"],
        frozen_base_sha256=trained["frozen_base_sha256"], training=trained,
        checkpoint=checkpoint.name, checkpoint_sha256=old.cache.sha256_file(checkpoint),
        elapsed_seconds=time.perf_counter() - started, peak_memory=old.cache.peak_memory(device))
    result["result_sha256"] = digest(result)
    old.cache.atomic_json(result_path, result)
    return result


def model_row(result, output, baseline):
    identity = result["run_identity"]
    row = dict(id=result["model_id"], candidate=result["candidate"], role=result["role"],
        head_type=result.get("head_type", head_kind(identity["candidate"])),
        shot=result["shot"], trial=result["trial"], seed=result["seed"],
        checkpoint=str((Path(output) / result["checkpoint"]).resolve()), checkpoint_sha256=result["checkpoint_sha256"],
        head_sha256=result["head_sha256"], frozen_base_sha256=result["frozen_base_sha256"],
        cache_identity_sha256=identity["cache_identity_sha256"],
        source_head_file_sha256=identity["source_head_file_sha256"],
        initial_head_sha256=result["initial_head_sha256"], steps=result["training"]["steps"],
        result_sha256=result["result_sha256"], registration_sha256=identity["registration_sha256"])
    if row["head_type"] == "linear":
        row["feature_space"] = feature_space(identity["candidate"])
    if result["role"] != "baseline":
        row["baseline_id"] = model_id(baseline, row["shot"], row["trial"], row["seed"])
    return row


def paired_check(result, baseline):
    require((result["shot"], result["trial"], result["seed"]) ==
            (baseline["shot"], baseline["trial"], baseline["seed"]), "Baseline pairing identity differs")
    for key in ("sampling_fingerprint", "exposure", "cache_sha256", "frozen_base_sha256", "steps"):
        require(result["training"][key] == baseline["training"][key], "Candidate pairing differs: " + key)
    for key in ("cache_identity_sha256", "source_head_file_sha256", "registration_sha256"):
        require(result["run_identity"][key] == baseline["run_identity"][key], "Paired data differs: " + key)
    same_family = head_kind(result["run_identity"]["candidate"]) == head_kind(baseline["run_identity"]["candidate"])
    same_initial = result["initialization"]["random_initial_head_sha256"] == baseline["initialization"]["random_initial_head_sha256"]
    if same_family:
        require(same_initial, "Paired same-family random initialization differs")
    return dict(model_id=result["model_id"], baseline_id=baseline["model_id"],
        same_support_sampling_exposure=True, same_cache_source=True, same_seed=True,
        same_head_family=same_family, same_seed_initialization=same_initial if same_family else None,
        initialization_comparison="same-family hash checked" if same_family else "different head structures; identical seed and frozen source required")


def run_registered_trials(*, code_root, development_code_root, cache_root, registrations_dir, spec_path, output,
                          device="cuda:0", linear_code_root=None):
    dev, old = load_modules(code_root, development_code_root)
    spec = old.cache.read_json(spec_path)
    baseline = validate_spec(spec, old.cache.SOURCE_SHA256)
    linear = load_linear_module(linear_code_root) if any(head_kind(c) == "linear" for c in spec["candidates"]) else None
    protocol = old.cache.read_json(old.root / "evidence/protocol_7plus18_candidate.json")
    require(protocol["protocol_sha256"] == digest(omit(protocol, "protocol_sha256")) == spec["protocol_sha256"], "Protocol hash differs")
    split_info = {}
    for split in ("train", "val"):
        path = old.root / f"evidence/remote_registration_20261106/nvs_sem_{split}.txt"
        split_info[split] = path.read_text(encoding="utf-8").splitlines()
        split_info[split + "_sha256"] = old.cache.sha256_file(path)
    require(not set(split_info["train"]) & set(split_info["val"]), "Official split parent overlap")
    registrations = {}
    for e in spec["experiments"]:
        key = f'k{e["shot"]}_trial{e["trial"]}'
        reg = old.cache.read_json(Path(registrations_dir) / (key + ".json"))
        validate_registration(old, reg, protocol, split_info, e)
        registrations[key] = reg
    device = dev.configure_device(device, spec)
    output = Path(output).resolve()
    binding = dict(spec_sha256=digest(spec), protocol_sha256=spec["protocol_sha256"],
        source_checkpoint_sha256=spec["source_checkpoint_sha256"],
        selected_from_development=spec["selected_from_development"], feature_seed=FEATURE_SEED,
        old_code_sha256=old.source_hashes, development_code_sha256=old.cache.sha256_file(dev.__file__),
        linear_code_sha256=old.cache.sha256_file(linear.__file__) if linear is not None else None,
        runner_sha256=old.cache.sha256_file(__file__),
        registrations_sha256={key: digest(reg) for key, reg in registrations.items()})
    candidates = sorted(spec["candidates"], key=lambda c: c["id"] != baseline)  # Baseline first, otherwise registered order.
    total = len(registrations) * len(candidates) * len(spec["seeds"])
    started, completed, baselines = time.perf_counter(), [], {}
    summary_path, models_path, progress_path = output / "training_summary.json", output / "models.json", output / "progress.json"
    with old.cache.directory_lock(output):
        if summary_path.exists():
            require(old.cache.read_json(summary_path)["binding"] == binding, "Output belongs to another frozen specification")
        summary = dict(schema="cross_domain_confirmation_summary_v1", status="running", binding=binding,
            completed=0, total=total, runs=[], paired_checks=[], query_gt_used=False, support_scoring_used=False)
        registry = dict(schema="cross_domain_frozen_heads_v1", status="running", protocol_sha256=spec["protocol_sha256"],
            source_checkpoint_sha256=spec["source_checkpoint_sha256"], feature_seed=FEATURE_SEED,
            selected_from_development=spec["selected_from_development"], spec_sha256=digest(spec), models=[])
        active = None
        steps_done = 0
        expected_total_steps = sum(e["shot"] * 18 * 10 * len(candidates) * 2 for e in spec["experiments"])
        def progress(step=0, status="running"):
            elapsed = time.perf_counter() - started
            seconds = sum(r["elapsed_seconds"] for r in completed)
            done = sum(r["training"]["steps"] for r in completed)
            rate = seconds / done if done else None
            old.cache.atomic_json(progress_path, dict(status=status, completed=len(completed), total=total,
                elapsed_seconds=elapsed, eta_seconds=None if rate is None else rate * max(0, expected_total_steps - done - step),
                completed_steps=done, total_steps=expected_total_steps, active=active, active_step=step,
                binding_sha256=digest(binding)))
        old.cache.atomic_json(summary_path, summary)
        old.cache.atomic_json(models_path, registry)
        progress()
        source_tensor_hash = None
        try:
            for experiment in spec["experiments"]:
                key = f'k{experiment["shot"]}_trial{experiment["trial"]}'
                registration = registrations[key]
                # The authored loader accepts any complete registration; no relabelling or cache rebuilding.
                entries, source_state, manifest = old.cache.load_cache(Path(cache_root) / key, registration, require_all=True)
                validate_full_entries(old, entries, registration)
                validate_cache(old, manifest, registration, spec)
                entries = sorted(entries, key=lambda e: e["entry_id"])
                actual_source = manifest["source_head"]["tensor_sha256"]
                if source_tensor_hash is None:
                    source_tensor_hash = actual_source
                require(source_tensor_hash == actual_source, "Different source tensor state across caches")
                for seed in spec["seeds"]:
                    for candidate in candidates:
                        active = dict(id=model_id(candidate["id"], experiment["shot"], experiment["trial"], seed),
                            candidate=candidate["id"], role=candidate["role"], **experiment, seed=seed,
                            expected_steps=experiment["shot"] * 18 * 10)
                        log("run_start", **active, completed=len(completed), total=total)
                        progress()
                        result = run_one(dev, old, entries, source_state, manifest, registration, candidate, spec,
                            binding, seed=seed, device=device, output=output, linear=linear,
                            on_record=lambda record: progress(record["step"]))
                        pair = (experiment["shot"], experiment["trial"], seed)
                        if candidate["role"] == "baseline":
                            baselines[pair] = result
                        summary["paired_checks"].append(paired_check(result, baselines[pair]))
                        completed.append(result)
                        registry["models"].append(model_row(result, output, baseline))
                        summary["runs"].append(dict(id=result["model_id"], result=f'result_{result["model_id"]}.json',
                            result_sha256=result["result_sha256"], checkpoint_sha256=result["checkpoint_sha256"],
                            steps=result["training"]["steps"], checks=result["training"]["checks"]))
                        summary["completed"] = len(completed)
                        old.cache.atomic_json(models_path, registry)
                        old.cache.atomic_json(summary_path, summary)
                        log("run_complete", id=result["model_id"], completed=len(completed), total=total,
                            steps=result["training"]["steps"], elapsed_seconds=result["elapsed_seconds"])
                        active = None
                        progress()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                del entries, source_state
            require(len(completed) == total and all(all(r["training"]["checks"].values()) for r in completed), "Incomplete confirmation")
            row_ids = {row["id"] for row in registry["models"]}
            require(all(row.get("baseline_id", row["id"]) in row_ids for row in registry["models"]), "Missing baseline model")
            registry.update(status="complete", frozen_base_sha256=source_tensor_hash)
            registry["manifest_sha256"] = digest(registry)
            old.cache.atomic_json(models_path, registry)
            summary.update(status="complete", frozen_base_sha256=source_tensor_hash,
                checks=dict(all_models_complete=True, all_sources_identical=True, all_pairs_verified=True,
                            all_training_checks_pass=True, no_evaluation=True),
                models_manifest_sha256=registry["manifest_sha256"], models_file_sha256=old.cache.sha256_file(models_path),
                elapsed_seconds=time.perf_counter() - started)
            summary["summary_sha256"] = digest(summary)
            old.cache.atomic_json(summary_path, summary)
            progress(status="complete")
            return summary
        except BaseException as exc:
            summary.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
            registry["status"] = "failed"
            old.cache.atomic_json(models_path, registry)
            old.cache.atomic_json(summary_path, summary)
            progress(status="failed")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--development-code-root", required=True)
    parser.add_argument("--linear-code-root", help="Explicit frozen directory containing linear_head.py; required for linear candidates")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--registrations-dir", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    result = run_registered_trials(code_root=args.code_root, development_code_root=args.development_code_root,
        cache_root=args.cache_root, registrations_dir=args.registrations_dir, spec_path=args.spec,
        output=args.out, device=args.device, linear_code_root=args.linear_code_root)
    log("confirmation_training_complete", status=result["status"], completed=result["completed"],
        total=result["total"], summary_sha256=result["summary_sha256"])


if __name__ == "__main__":
    main()
