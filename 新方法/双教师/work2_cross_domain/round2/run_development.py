"""固定八候选的支持内部开发；只加载已提交的 CPU 缓存，不加载数据集。

CLI 的 --code-root 显式指向作者 verify04 代码。真实路径必须完整 18 类/90 条；
四类 synthetic seam 仅供函数级 CPU 测试，CLI 不暴露绕过选项。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
CLASSES = tuple(range(12, 30))
SYNTHETIC_CLASSES = tuple(range(12, 16))
CANDIDATES = ("B1", "A1", "B2_ORTH", "B3_COPY", "B4_IMPRINT", "D1_DISTILL", "R1_BALANCED", "R2_AWARE")
EPS = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def excluding(value, key):
    return {k: v for k, v in value.items() if k != key}


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str(value.dtype).encode() + str(tuple(value.shape)).encode()
                          + value.numpy().tobytes()).hexdigest()


def log(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False), flush=True)


def load_old_code(code_root):
    root = Path(code_root).resolve()
    names = ("protocol", "head_train", "novel_head", "audit_registration",
             "target_data", "target_adapter", "build_support_cache", "run_head_training")
    for name in names:
        require((root / (name + ".py")).is_file(), "Missing authored module: " + name)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == root / (name + ".py"),
                    "Refuse module shadowing: " + name)
    sys.path.insert(0, str(root))
    modules = {name: importlib.import_module(name) for name in names}
    for name, module in modules.items():
        require(Path(module.__file__).resolve() == root / (name + ".py"), "Wrong module origin")
    hashes = {name + ".py": hashlib.sha256((root / (name + ".py")).read_bytes()).hexdigest()
              for name in names}
    return SimpleNamespace(root=root, cache=modules["build_support_cache"],
        train=modules["head_train"], head=modules["novel_head"], runner=modules["run_head_training"],
        source_hashes=hashes)


def validate_spec(spec):
    require(spec["schema"] == "cross_domain_round2_support_development_v1", "Wrong spec schema")
    require(spec["seeds"] == [20261106, 20261107] and spec["folds"] == [1, 2, 3], "Changed seed/fold budget")
    expected = (("random", 0., 0., "uniform"), ("random", 0., .1, "uniform"),
        ("random", 1., 0., "uniform"), ("copy", 1., 0., "uniform"),
        ("imprint_copy", 1., 0., "uniform"), ("imprint_copy", 1., 1., "uniform"),
        ("imprint_copy", 1., 1., "class_balanced"), ("imprint_copy", 1., 1., "class_balanced_novel_aware"))
    require(tuple(c["id"] for c in spec["candidates"]) == CANDIDATES, "Require the eight registered candidates")
    for c, values in zip(spec["candidates"], expected):
        require(tuple(c[k] for k in ("init", "orth_weight", "anchor_weight", "anchor")) == values,
                "Candidate differs from registration")
    require(spec["candidates"][-1]["novel_similarity_quantile"] == .1, "Changed novel quantile")
    hp = spec["training"]
    fixed = dict(passes=10, learning_rate=.001, weight_decay=.01, positive_points=1024,
        unlabelled_points=1024, gradient_clip=5., source_confidence_threshold=.9,
        optimizer="AdamW", validation_chunk_points=2048, checkpoint_selection="fixed last step only")
    require(hp == fixed, "Changed fixed training budget")
    require(spec["resources"] == dict(gpu=7, device="cuda:0", memory_fraction=.85, concurrent_processes=1),
            "Changed resource boundary")
    sel = spec["selection"]
    require(sel["candidate_registration_frozen_before_oof"] and sel["report_all_candidates"]
            and not sel["query_scoring_during_selection"] and sel["minimum_nonnegative_folds"] == 4,
            "Changed selection boundary")
    require(all(sel[k] is True for k in ("require_both_seeds_accuracy_ge_B1",
        "require_mean_accuracy_strict_gain", "require_both_seeds_ce_le_B1",
        "require_both_seeds_mass_loss_and_takeover_le_B1")), "Changed selection rules")
    require(sel["tie_break"] == ["macro_positive_accuracy_desc", "macro_positive_ce_asc",
        "proxy_mass_loss_asc", "candidate_id_asc"], "Changed tie-break")


def configure_device(device, spec):
    device = torch.device(device)
    if device.type == "cpu":
        return device
    require(str(device) == "cuda:0" and os.environ.get("CUDA_VISIBLE_DEVICES") == "7",
            "CUDA requires exactly CUDA_VISIBLE_DEVICES=7 and cuda:0")
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(spec["resources"]["memory_fraction"], device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def subregistration(registration, ids, fold, role):
    selected = set(ids)
    result = {k: v for k, v in registration.items() if k != "manifest_sha256"}
    result["entries"] = [e for e in registration["entries"] if e["relative_path"] in selected]
    require(len(result["entries"]) == len(ids), "Subregistration omitted/duplicated entries")
    result.update(entry_count=len(ids), parent_scene_count=len({e["parent_scene"] for e in result["entries"]}),
        parent_registration_canonical_sha256=digest(registration), development_fold_sha256=fold["fold_sha256"],
        development_role=role)
    # The official shot field is provenance; this is explicitly a development subset.
    result["manifest_sha256"] = digest(result)
    return result


def whitelist(entries, ids, parents):
    require(len(entries) == len(ids) == len(set(ids)), "Wrong or duplicate entry whitelist")
    require({e["entry_id"] for e in entries} == set(ids), "Entry outside fold whitelist")
    require({e["parent_scene"] for e in entries} == set(parents), "Parent outside fold whitelist")


def split_fold(old, entries, registration, fold, *, synthetic=False):
    lookup = {e["entry_id"]: e for e in entries}
    registered = {e["relative_path"] for e in registration["entries"]}
    require(len(lookup) == len(entries) and set(lookup) == registered, "Cache/registration coverage mismatch")
    ti, vi = fold["train_entry_ids"], fold["val_entry_ids"]
    require(set(ti).isdisjoint(vi) and set(ti) | set(vi) == registered, "Incomplete/overlapping fold")
    require(set(fold["train_parents"]).isdisjoint(fold["val_parents"]), "Parent leakage")
    train, val = [lookup[i] for i in ti], [lookup[i] for i in vi]
    whitelist(train, ti, fold["train_parents"])
    whitelist(val, vi, fold["val_parents"])
    classes = SYNTHETIC_CLASSES if synthetic else CLASSES
    tr, vr = subregistration(registration, ti, fold, "train"), subregistration(registration, vi, fold, "val")
    for group, reg in ((train, tr), (val, vr)):
        old.train.validate_entries(group, registration["protocol_sha256"], old.cache.SOURCE_SHA256,
                                   reg, require_all_novel=not synthetic)
        require({e["authorized_class_id"] for e in group} == set(classes), "Missing development class")
    if not synthetic:
        require(len(entries) == 90 and len(train) == 60 and len(val) == 30, "Wrong production fold sizes")
        require(len(fold["train_parents"]) == 52 and len(fold["val_parents"]) == 26, "Wrong parent counts")
        for c in CLASSES:
            nt = sum(e["authorized_class_id"] == c for e in train)
            nv = sum(e["authorized_class_id"] == c for e in val)
            require(nt in (3, 4) and nv in (1, 2) and nt + nv == 5, "Wrong per-class holdout")
            require((fold["class_counts"][str(c)]["train"], fold["class_counts"][str(c)]["val"]) == (nt, nv),
                    "Declared class counts differ")
    return train, val, tr, vr


def validate_inputs(old, entries, registration, folds, spec, cache_manifest):
    require(folds["canonical_sha256"] == digest(excluding(folds, "canonical_sha256"))
            == spec["folds_canonical_sha256"], "Fold hash mismatch")
    require(registration["manifest_sha256"] == digest(excluding(registration, "manifest_sha256")), "Registration hash mismatch")
    binding, identity = folds["input_binding"], cache_manifest["identity"]
    require(binding["registration_full_canonical_sha256"] == digest(registration)
            == identity["registration_manifest_sha256"], "Registration provenance mismatch")
    require(spec["cache_identity_sha256"] == cache_manifest["cache_identity_sha256"], "Wrong cache identity")
    require(spec["protocol_sha256"] == registration["protocol_sha256"] == identity["protocol_sha256"], "Protocol mismatch")
    require(binding["execution_spec_canonical_sha256"] == identity["execution_spec_sha256"], "Original cache spec mismatch")
    for name in ("source_checkpoint_sha256", "source_config_sha256", "train_split_sha256"):
        require(binding[name] == identity[name], "Input binding differs: " + name)
    require(binding["query_split_sha256"] == identity["val_split_sha256"], "Fixed query identity differs")
    reg = {e["relative_path"]: e for e in registration["entries"]}
    require(len(reg) == len(folds["registered_entries"]) == 90, "Wrong registry size")
    for e in folds["registered_entries"]:
        require(e["entry_id"] in reg and all(e[k] == v for k, v in reg[e["entry_id"]].items())
                and e["authorized_tuple"] == [e["entry_id"], e["raw_class_id"]], "Tuple whitelist differs")
    seen = Counter()
    require([f["fold_id"] for f in folds["folds"]] == spec["folds"], "Wrong fold IDs")
    for fold in folds["folds"]:
        require(fold["fold_sha256"] == digest(excluding(fold, "fold_sha256")), "Fold self-hash differs")
        split_fold(old, entries, registration, fold)
        seen.update(fold["val_entry_ids"])
    require(seen == {i: 1 for i in reg}, "Not exact-once validation coverage")
    for name, expected in identity["implementation_sha256"].items():
        if name in old.source_hashes:
            require(old.source_hashes[name] == expected, "Cached author implementation changed: " + name)


def residual(features, base_proto):
    base = F.normalize(base_proto.detach().float(), dim=-1)
    f = features.detach().float()
    return f - (f @ base.t()) @ base


def unit_nonzero(value, context):
    norms = value.norm(dim=-1, keepdim=True)
    require(bool(torch.isfinite(value).all()) and bool((norms > 1e-8).all()), "Near-zero/nonfinite " + context)
    return value / norms


def fit_imprint(head, train, *, allowed_ids, allowed_parents, quantile=None):
    whitelist(train, allowed_ids, allowed_parents)
    require(head.base_proto.device.type == "cpu", "Fit imprint on CPU before training")
    classes = sorted({e["authorized_class_id"] for e in train})
    directions, by_class = {}, {}
    with torch.no_grad():
        for e in train:
            pos = torch.nonzero(e["support_target"] == e["authorized_class_id"]).flatten()
            require(len(pos) > 0, "Missing authorized positives for imprint")
            parts = [unit_nonzero(residual(e["features"][ids], head.base_proto), "positive residual")
                     for ids in pos.split(2048)]
            directions[e["entry_id"]] = unit_nonzero(torch.cat(parts).mean(0), "entry residual mean")
        for c in classes:
            by_class[c] = unit_nonzero(torch.stack([directions[e["entry_id"]] for e in train
                           if e["authorized_class_id"] == c]).mean(0), "class imprint mean")
        prototypes = torch.stack([by_class[c] for c in classes])
        thresholds, sampling = [], []
        if quantile is not None:
            require(quantile == .1, "Only the registered quantile is supported")
            for c in classes:
                group = [e for e in train if e["authorized_class_id"] == c]
                count = min(1024, min(int((e["support_target"] == c).sum()) for e in group))
                similarities = []
                for e in group:
                    pos = torch.nonzero(e["support_target"] == c).flatten()
                    fixed_seed = int(digest([10, "novel-aware", e["entry_id"]])[:15], 16)
                    generator = torch.Generator(device="cpu").manual_seed(fixed_seed)
                    ids = pos[torch.randperm(len(pos), generator=generator)[:count]]
                    unit = unit_nonzero(residual(e["features"][ids], head.base_proto), "threshold residual")
                    similarities.append(unit @ by_class[c])
                    sampling.append(dict(entry_id=e["entry_id"], count=count,
                        point_ids_sha256=tensor_digest(e["point_id"][ids])))
                thresholds.append(torch.quantile(torch.cat(similarities), quantile))
    info = dict(training_entry_ids=sorted(allowed_ids), training_parents=sorted(allowed_parents),
        classes=classes, prototypes_sha256=tensor_digest(prototypes), threshold_sampling=sampling,
        thresholds=[float(x) for x in thresholds], quantile=quantile,
        policy="normalize residual points; normalize entry mean; normalize equal-entry class mean")
    aware = None if quantile is None else dict(prototypes=prototypes.detach().clone(),
        thresholds=torch.stack(thresholds).detach(), classes=classes)
    return prototypes, info, aware


def prepare_head(old, source_state, candidate, train, fold, seed):
    whitelist(train, fold["train_entry_ids"], fold["train_parents"])
    head = old.head.CrossDomainHead.from_source_state(source_state, old.head.SOURCE_BASE_NAMES, seed=seed)
    random_hash = old.train.tensor_state_hash(head)
    base_hash = old.train.tensor_state_hash(head, ("base_proto", "classifier"))
    info, aware = {}, None
    if candidate["init"] in ("copy", "imprint_copy"):
        head.classifier_n.load_state_dict(head.classifier.state_dict(), strict=True)
        for p, q in zip(head.classifier.parameters(), head.classifier_n.parameters()):
            require(p.data_ptr() != q.data_ptr() and torch.equal(p, q), "Copied classifier aliases source")
    if candidate["init"] == "imprint_copy":
        prototypes, info, aware = fit_imprint(head, train, allowed_ids=fold["train_entry_ids"],
            allowed_parents=fold["train_parents"], quantile=candidate.get("novel_similarity_quantile"))
        with torch.no_grad():
            for c, proto in zip(info["classes"], prototypes):
                head.novel_proto[c - 12].copy_(proto)
    old.runner._assert_base(head, base_hash)
    info.update(init=candidate["init"], random_initial_head_sha256=random_hash,
        initial_head_sha256=old.train.tensor_state_hash(head), frozen_base_sha256=base_hash)
    return head, info, aware


def source_mask(source, labels, threshold=.9):
    probability = source.detach().softmax(-1)
    confidence, prediction = probability.max(-1)
    return (confidence >= threshold) & (prediction >= 5) & (prediction < 12) & (labels == -1)


def protection_loss(logits, source, labels, *, mode="uniform", threshold=.9, residuals=None, aware=None):
    require(mode in ("uniform", "class_balanced", "class_balanced_novel_aware"), "Unknown anchor mode")
    mask = source_mask(source, labels, threshold)
    if mode == "class_balanced_novel_aware":
        require(aware is not None and residuals is not None, "Missing fixed novel evidence")
        with torch.no_grad():
            similarity = F.normalize(residuals.detach(), dim=-1) @ aware["prototypes"].t()
            mask &= ~(similarity >= aware["thresholds"][None, :]).any(-1)
    if not mask.any():
        return logits.sum() * 0., mask
    q = source.detach().softmax(-1)[mask]
    terms = (q * (source.detach().log_softmax(-1)[mask] - logits.log_softmax(-1)[mask, :12])).sum(-1)
    if mode == "uniform":
        return terms.mean(), mask
    predicted = source.detach().argmax(-1)[mask]
    return torch.stack([terms[predicted == c].mean() for c in predicted.unique(sorted=True)]).mean(), mask


def orthogonality_loss(head):
    novel = F.normalize(head.novel_proto, dim=-1)
    base = F.normalize(head.base_proto.detach(), dim=-1)
    # Preserve the source's rectangular mask AND its selected-element denominator.
    similarity = novel @ torch.cat((novel, base), dim=0).t()
    upper = torch.triu(torch.ones_like(similarity, dtype=torch.bool), diagonal=1)
    return similarity[upper].abs().mean()


def train_candidate(old, head, train, registration, candidate, hp, *, seed, device="cpu", aware=None,
                    synthetic=False, on_record=None):
    device = torch.device(device)
    require(not synthetic or device.type == "cpu", "Synthetic seam is CPU only")
    old.train.validate_entries(train, registration["protocol_sha256"], old.cache.SOURCE_SHA256,
                               registration, require_all_novel=not synthetic)
    classes = SYNTHETIC_CLASSES if synthetic else CLASSES
    require({e["authorized_class_id"] for e in train} == set(classes), "Training class coverage mismatch")
    require({e["entry_id"] for e in train} == {e["relative_path"] for e in registration["entries"]},
            "Training must exactly match subset registration")
    if not synthetic:
        require(len(train) == 60 and hp["passes"] == 10, "Require 600 production updates")
    head.to(device).train()
    counts = old.runner.parameter_counts(head)
    base_hash = old.train.tensor_state_hash(head, ("base_proto", "classifier"))
    input_hash = old.train.cache_hash(train)
    if aware is not None:
        aware = {k: v.to(device).detach() if isinstance(v, torch.Tensor) else v for k, v in aware.items()}
    parameters = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    exposure = {e["entry_id"]: 0 for e in train}
    fingerprint, records, step = "0" * 64, [], 0
    started = time.perf_counter()
    for _ in range(hp["passes"]):
        for index in torch.randperm(len(train), generator=generator).tolist():
            e = train[index]
            target = e["support_target"]
            pos = old.train._sample(torch.nonzero(target >= 0).flatten(), hp["positive_points"], generator)
            unlab = old.train._sample(torch.nonzero(target == -1).flatten(), hp["unlabelled_points"], generator)
            ids = torch.cat((pos, unlab))
            feature, labels = e["features"][ids].to(device), target[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(feature)
            source = logits[:, :12].detach()  # CrossDomainHead returns its unchanged source path here.
            ce = F.cross_entropy(logits[:len(pos)], labels[:len(pos)])
            anchor, mask = protection_loss(logits, source, labels, mode=candidate["anchor"],
                threshold=hp["source_confidence_threshold"], aware=aware,
                residuals=residual(feature, head.base_proto) if aware is not None else None)
            orth = orthogonality_loss(head)
            loss = ce + candidate["anchor_weight"] * anchor + candidate["orth_weight"] * orth
            require(bool(torch.isfinite(loss)), "Nonfinite training loss")
            loss.backward()
            require(all(p.grad is None for n, p in head.named_parameters() if n in old.runner.BASE_NAMES),
                    "Frozen source received gradients")
            norm = torch.nn.utils.clip_grad_norm_(parameters, hp["gradient_clip"])
            require(bool(torch.isfinite(norm)), "Nonfinite gradient")
            optimizer.step()
            step += 1
            exposure[e["entry_id"]] += 1
            fingerprint = old.runner._sampling_fingerprint(fingerprint, e["entry_id"], e["point_id"][ids])
            if step % 90 == 0 or step == hp["passes"] * len(train):
                old.runner._assert_base(head, base_hash)
                record = dict(step=step, ce=float(ce.detach()), anchor=float(anchor.detach()), orth=float(orth.detach()),
                    loss=float(loss.detach()), protected_points=int(mask.sum()), gradient_norm=float(norm),
                    sampling_fingerprint=fingerprint)
                records.append(record)
                log("training_record", candidate=candidate["id"], seed=seed, **record)
                if on_record:
                    on_record(record)
    old.runner._assert_base(head, base_hash)
    require(old.train.cache_hash(train) == input_hash and set(exposure.values()) == {hp["passes"]},
            "Cache changed or exposure differs")
    return dict(steps=step, exposure=exposure, sampling_fingerprint=fingerprint, cache_sha256=input_hash,
        frozen_base_sha256=base_hash, final_head_sha256=old.train.tensor_state_hash(head),
        checks=dict(frozen_base_unchanged=True, source_gradients_absent=True, cache_unchanged=True,
                    exact_exposure=True, finite=True), parameter_counts=counts, records=records,
        elapsed_seconds=time.perf_counter() - started)


@torch.no_grad()
def evaluate_entries(head, entries, *, chunk_points=2048, threshold=.9):
    require(0 < chunk_points <= 2048 and threshold == .9, "Invalid fixed evaluation budget")
    head.eval()
    device = head.base_proto.device
    metrics = []
    for e in entries:
        target, raw_ids = e["support_target"], e["point_id"]
        require(set(target.tolist()) <= {-1, e["authorized_class_id"]}, "Unauthorized heldout label")
        sums = dict(positive_ce=0., positive_correct=0., proxy_mass_loss=0., proxy_takeover=0.,
                    proxy_cond_kl=0., proxy_full_kl=0., proxy_source_mass=0.)
        positives = unlabelled = protected = 0
        max_error = decomposition_error = conditional_max = 0.
        proxy_fingerprint, positive_fingerprint = hashlib.sha256(), hashlib.sha256()
        for start in range(0, len(target), chunk_points):
            stop = min(len(target), start + chunk_points)
            feature = e["features"][start:stop].to(device)
            labels = target[start:stop].to(device)
            logits = head(feature)
            source = head.source_logits(feature)
            require(logits.shape == (stop - start, 30) and bool(torch.isfinite(logits).all())
                    and bool(torch.isfinite(source).all()), "Nonfinite/wrong validation logits")
            error = (logits[:, :12] - source).abs()
            require(bool((error <= 1e-5 + 1e-6 * source.abs()).all()), "Source logits changed")
            max_error = max(max_error, float(error.max()))
            pos = labels >= 0
            if pos.any():
                positives += int(pos.sum())
                sums["positive_ce"] += float(F.cross_entropy(logits[pos].double(), labels[pos], reduction="sum"))
                sums["positive_correct"] += int((logits[pos].argmax(-1) == labels[pos]).sum())
                positive_fingerprint.update(raw_ids[start:stop][pos.cpu()].numpy().tobytes())
            unlabelled += int((labels == -1).sum())
            mask = source_mask(source, labels, threshold)
            if mask.any():
                protected += int(mask.sum())
                proxy_fingerprint.update(raw_ids[start:stop][mask.cpu()].numpy().tobytes())
                logp = logits[mask].double().log_softmax(-1)
                logq = source[mask].double().log_softmax(-1)
                logr = logits[mask, :12].double().log_softmax(-1)
                q = logq.exp()
                cond = (q * (logq - logr)).sum(-1)
                full = (q * (logq - logp[:, :12])).sum(-1)
                mass_loss = -torch.logsumexp(logp[:, :12], dim=-1)
                gap = (full - cond - mass_loss).abs()
                decomposition_error = max(decomposition_error, float(gap.max()))
                conditional_max = max(conditional_max, float(cond.abs().max()))
                require(bool((gap <= 1e-8).all()) and bool((cond.abs() <= 1e-8).all()), "Conditional KL invariant failed")
                sums["proxy_mass_loss"] += float(mass_loss.sum())
                sums["proxy_takeover"] += int((logits[mask].argmax(-1) >= 12).sum())
                sums["proxy_cond_kl"] += float(cond.sum())
                sums["proxy_full_kl"] += float(full.sum())
                sums["proxy_source_mass"] += float((-mass_loss).exp().sum())
        require(positives > 0, "Heldout entry has no authorized positives")
        result = dict(entry_id=e["entry_id"], class_id=e["authorized_class_id"], parent_scene=e["parent_scene"],
            positive_points=positives, positive_accuracy=sums["positive_correct"] / positives,
            positive_ce=sums["positive_ce"] / positives, unlabelled_points=unlabelled,
            proxy_points=protected, proxy_point_coverage=protected / unlabelled if unlabelled else None,
            proxy_mask_sha256=proxy_fingerprint.hexdigest(), positive_point_ids_sha256=positive_fingerprint.hexdigest(),
            source_logits_max_abs_error=max_error, kl_decomposition_max_abs_error=decomposition_error,
            conditional_kl_max_abs=conditional_max)
        result.update({k: v / protected if protected else None for k, v in sums.items() if k.startswith("proxy_")})
        metrics.append(result)
    return dict(entries=metrics, checks=dict(source_logits_unchanged=True, conditional_kl_checked=True,
        kl_decomposition_checked=True, finite=True, fixed_source_mask=True, no_query_gt=True))


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def aggregate_entries(entry_metrics, registration):
    expected = {e["relative_path"]: e for e in registration["entries"]}
    require(len(entry_metrics) == len(expected) and {e["entry_id"] for e in entry_metrics} == set(expected),
            "Incomplete/duplicate OOF entries")
    classes = sorted({e["internal_class_id"] for e in expected.values()})
    for e in entry_metrics:
        reg = expected[e["entry_id"]]
        require(e["class_id"] == reg["internal_class_id"] and e["parent_scene"] == reg["parent_scene"], "Metric identity mismatch")
        require(e["positive_points"] > 0 and math.isfinite(e["positive_accuracy"]) and math.isfinite(e["positive_ce"]),
                "Invalid positive metrics")
        require(0 <= e["positive_accuracy"] <= 1 and e["positive_ce"] >= 0, "Invalid classification range")
        for k in ("proxy_mass_loss", "proxy_takeover", "proxy_cond_kl", "proxy_full_kl", "proxy_source_mass"):
            require((e[k] is None and e["proxy_points"] == 0) or
                    (e["proxy_points"] > 0 and e[k] is not None and math.isfinite(e[k])), "Invalid proxy missingness")
    per_class = {}
    for c in classes:
        group = [e for e in entry_metrics if e["class_id"] == c]
        per_class[str(c)] = dict(entries=len(group), entry_ids=sorted(e["entry_id"] for e in group),
            positive_accuracy=mean(e["positive_accuracy"] for e in group), positive_ce=mean(e["positive_ce"] for e in group))
    valid = [e for e in entry_metrics if e["proxy_points"] > 0]
    result = dict(per_class=per_class, entries=len(entry_metrics),
        macro_positive_accuracy=mean(v["positive_accuracy"] for v in per_class.values()),
        macro_positive_ce=mean(v["positive_ce"] for v in per_class.values()),
        proxy_valid_entries=len(valid), proxy_entry_coverage=len(valid) / len(entry_metrics),
        positive_points=sum(e["positive_points"] for e in entry_metrics),
        unlabelled_points=sum(e["unlabelled_points"] for e in entry_metrics),
        proxy_points=sum(e["proxy_points"] for e in entry_metrics))
    result.update({k: mean(e[k] for e in valid) for k in
                   ("proxy_mass_loss", "proxy_takeover", "proxy_cond_kl", "proxy_full_kl", "proxy_source_mass")})
    return result


def select_candidates(candidate_summaries, spec):
    """candidate_summaries[id] = {oof_by_seed:{str(seed):metrics}, fold_by_seed:{'fold:seed':metrics}, checks}."""
    base, checks, passing = candidate_summaries["B1"], {}, []
    for candidate in spec["candidates"]:
        cid = candidate["id"]
        current = candidate_summaries[cid]
        pairs = [(current["oof_by_seed"][str(s)], base["oof_by_seed"][str(s)]) for s in spec["seeds"]]
        nonnegative = sum(current["fold_by_seed"][key]["macro_positive_accuracy"] + EPS >=
                          baseline["macro_positive_accuracy"] for key, baseline in base["fold_by_seed"].items())
        gains = [a["macro_positive_accuracy"] - b["macro_positive_accuracy"] for a, b in pairs]
        proxy_present = all(a["proxy_valid_entries"] > 0 and b["proxy_valid_entries"] > 0 for a, b in pairs)
        tests = dict(implementation=all(current["checks"].values()),
            both_seeds_accuracy_ge_B1=all(g >= -EPS for g in gains),
            mean_accuracy_strict_gain=mean(gains) > EPS,
            both_seeds_ce_le_B1=all(a["macro_positive_ce"] <= b["macro_positive_ce"] + EPS for a, b in pairs),
            minimum_nonnegative_folds=nonnegative >= spec["selection"]["minimum_nonnegative_folds"],
            proxy_coverage=proxy_present,
            both_seeds_mass_loss_le_B1=proxy_present and all(a["proxy_mass_loss"] <= b["proxy_mass_loss"] + EPS for a, b in pairs),
            both_seeds_takeover_le_B1=proxy_present and all(a["proxy_takeover"] <= b["proxy_takeover"] + EPS for a, b in pairs))
        checks[cid] = dict(passed=all(tests.values()), checks=tests, failed_checks=[k for k, v in tests.items() if not v],
                          accuracy_gains_by_seed=dict(zip(map(str, spec["seeds"]), gains)), nonnegative_folds=nonnegative)
        if checks[cid]["passed"]:
            passing.append(cid)
    def rank(cid):
        values = list(candidate_summaries[cid]["oof_by_seed"].values())
        return (-round(mean(v["macro_positive_accuracy"] for v in values), 6),
                round(mean(v["macro_positive_ce"] for v in values), 6),
                round(mean(v["proxy_mass_loss"] for v in values), 6), cid)
    ranking = sorted(passing, key=rank)
    return dict(selected_candidate=ranking[0] if ranking else "B1", checks_by_candidate=checks, ranking=ranking,
        stable_improvement_found=bool(ranking), fallback_reason=None if ranking else "尚无稳定方法收益证据；保留B1",
        query_gt_used=False, partial_hm_computed=False)


def build_candidate_summaries(runs, registration, spec):
    summaries = {}
    for candidate in spec["candidates"]:
        cid = candidate["id"]
        group = [r for r in runs if r["candidate"] == cid]
        require(len(group) == 6, "Candidate lacks six complete runs")
        oof = {}
        for seed in spec["seeds"]:
            rows = [e for r in group if r["seed"] == seed for e in r["evaluation"]["entries"]]
            oof[str(seed)] = aggregate_entries(rows, registration)
        summaries[cid] = dict(candidate=candidate, status="complete", oof_by_seed=oof,
            fold_by_seed={f'{r["fold_id"]}:{r["seed"]}': r["metrics"] for r in group},
            checks=dict(all_runs_complete=all(r["status"] == "complete" for r in group),
                        all_invariants=all(all(r["checks"].values()) for r in group)),
            result_sha256=[r["result_sha256"] for r in group],
            checkpoint_sha256=[r["checkpoint_sha256"] for r in group])
    base = summaries["B1"]
    for cid, summary in summaries.items():
        for seed in spec["seeds"]:
            per = summary["oof_by_seed"][str(seed)]["per_class"]
            ref = base["oof_by_seed"][str(seed)]["per_class"]
            changes = {c: per[c]["positive_accuracy"] - ref[c]["positive_accuracy"] for c in per}
            summary["oof_by_seed"][str(seed)]["per_class_accuracy_change_vs_B1"] = changes
            summary["oof_by_seed"][str(seed)]["worst_class_accuracy_change_vs_B1"] = min(changes.values())
    return summaries


def paired_checks(runs):
    checks = []
    for fold in (1, 2, 3):
        for seed in (20261106, 20261107):
            group = [r for r in runs if (r["fold_id"], r["seed"]) == (fold, seed)]
            if not group:
                continue
            base = next(r for r in group if r["candidate"] == "B1")
            for r in group:
                fields = ("sampling_fingerprint", "exposure", "cache_sha256", "frozen_base_sha256")
                same = all(r["training"][k] == base["training"][k] for k in fields)
                source_init = r["initialization"]["random_initial_head_sha256"] == base["initialization"]["random_initial_head_sha256"]
                signature = lambda x: [(e["entry_id"], e["positive_point_ids_sha256"], e["proxy_mask_sha256"],
                                       e["positive_points"], e["proxy_points"]) for e in x["evaluation"]["entries"]]
                same_mask = signature(r) == signature(base)
                require(same and source_init and same_mask, "Candidate pairing failed")
                checks.append(dict(candidate=r["candidate"], fold_id=fold, seed=seed,
                    same_sampling_exposure_cache_base=True, same_seed_random_initialization=True, same_validation_points_masks=True))
    return checks


def run_one(old, source_state, train, val, train_reg, val_reg, candidate, fold, spec, *, seed, device,
            output, binding, source_head_hash, on_record=None):
    head, initialization, aware = prepare_head(old, source_state, candidate, train, fold, seed)
    identity = dict(**binding, candidate=candidate, fold_id=fold["fold_id"], fold_sha256=fold["fold_sha256"],
        seed=seed, device=str(device), initial_head_sha256=initialization["initial_head_sha256"],
        subset_registration_sha256=digest(train_reg))
    token = digest(identity)
    stem = f'{candidate["id"]}_fold{fold["fold_id"]}_{seed}'
    checkpoint_path, result_path = output / f"head_{stem}.pth", output / f"result_{stem}.json"
    if result_path.exists():
        result = old.cache.read_json(result_path)
        require(result.get("status") == "complete" and result.get("run_identity_sha256") == token
                and result.get("run_identity") == identity, "Completed run identity mismatch")
        require(result["result_sha256"] == digest(excluding(result, "result_sha256")), "Result commit hash differs")
        require(checkpoint_path.is_file() and old.cache.sha256_file(checkpoint_path) == result["checkpoint_sha256"],
                "Completed checkpoint hash differs")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        old.runner._verify_checkpoint(payload, head, arm=candidate["id"], seed=seed,
            initial_hash=initialization["initial_head_sha256"], cache_identity=binding["cache_identity_sha256"],
            protocol_hash=spec["protocol_sha256"], source_head_file_sha256=source_head_hash)
        require(payload.get("run_identity_sha256") == token and payload["step"] == 600
                and payload.get("status") == "complete", "Partial checkpoint cannot be reused")
        require(result["training"]["steps"] == 600 and result["training"]["cache_sha256"] == old.train.cache_hash(train)
                and result["initialization"] == initialization and all(result["checks"].values()), "Completed run failed checks")
        require(result["metrics"] == aggregate_entries(result["evaluation"]["entries"], val_reg), "Stored metrics differ")
        log("run_skip_complete", candidate=candidate["id"], fold_id=fold["fold_id"], seed=seed)
        return result
    if checkpoint_path.exists():
        log("restart_uncommitted_run", candidate=candidate["id"], fold_id=fold["fold_id"], seed=seed)
    started = time.perf_counter()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training = train_candidate(old, head, train, train_reg, candidate, spec["training"], seed=seed,
                               device=device, aware=aware, on_record=on_record)
    evaluation = evaluate_entries(head, val, chunk_points=spec["training"]["validation_chunk_points"])
    old.runner._assert_base(head, initialization["frozen_base_sha256"])
    metrics = aggregate_entries(evaluation["entries"], val_reg)
    payload = old.runner.head_payload(head, arm=candidate["id"], seed=seed, step=600,
        initial_hash=initialization["initial_head_sha256"], cache_identity=binding["cache_identity_sha256"],
        protocol_hash=spec["protocol_sha256"], source_head_file_sha256=source_head_hash)
    payload.update(status="complete", candidate=candidate, fold_id=fold["fold_id"],
        fold_sha256=fold["fold_sha256"], spec_sha256=binding["spec_sha256"],
        cache_sha256=training["cache_sha256"], run_identity_sha256=token, development_only=True)
    old.cache.atomic_torch(checkpoint_path, payload)
    result = dict(schema="cross_domain_development_run_v1", status="complete", candidate=candidate["id"],
        fold_id=fold["fold_id"], seed=seed, run_identity=identity, run_identity_sha256=token,
        initialization=initialization, training=training, evaluation=evaluation, metrics=metrics,
        checks={**training["checks"], **evaluation["checks"], "entry_parent_whitelist": True, "train_only_initialization": True},
        checkpoint=checkpoint_path.name, checkpoint_sha256=old.cache.sha256_file(checkpoint_path),
        elapsed_seconds=time.perf_counter() - started, peak_memory=old.cache.peak_memory(device))
    result["result_sha256"] = digest(result)
    old.cache.atomic_json(result_path, result)  # Only this atomic commit permits future skipping.
    return result


def run_development(*, code_root, cache, folds_path, spec_path, output, device="cuda:0"):
    old = load_old_code(code_root)
    spec, folds = old.cache.read_json(spec_path), old.cache.read_json(folds_path)
    validate_spec(spec)
    registration = old.cache.read_json(old.root / "evidence/target_k5_trial1_manifest.json")
    # load_cache uses CPU tensors, allow_pickle=False and restricted CPU torch.load only.
    entries, source_state, cache_manifest = old.cache.load_cache(cache, registration, require_all=True)
    validate_inputs(old, entries, registration, folds, spec, cache_manifest)
    device = configure_device(device, spec)
    output = Path(output)
    binding = dict(spec_sha256=digest(spec), folds_canonical_sha256=folds["canonical_sha256"],
        cache_identity_sha256=cache_manifest["cache_identity_sha256"], cache_manifest_sha256=digest(cache_manifest),
        source_head_file_sha256=cache_manifest["source_head"]["file_sha256"],
        old_code_sha256=old.source_hashes, runner_sha256=old.cache.sha256_file(__file__))
    splits = {f["fold_id"]: split_fold(old, entries, registration, f) for f in folds["folds"]}
    started = time.perf_counter()
    with old.cache.directory_lock(output):
        summary_path, progress_path = output / "development_summary.json", output / "progress.json"
        if summary_path.exists():
            previous = old.cache.read_json(summary_path)
            require(previous["binding"] == binding, "Output directory belongs to different inputs/code")
        summary = dict(schema="cross_domain_development_summary_v1", status="running", binding=binding,
            candidate_registration=spec["candidates"], runs=[], candidates={}, selection=None,
            completed=0, total=48, query_gt_used=False, partial_hm_computed=False)
        runs = []
        def progress(active=None, step=None, status="running"):
            elapsed = time.perf_counter() - started
            # Completed run timings provide an execution estimate even when prior runs are skipped.
            cost = mean(r["elapsed_seconds"] for r in runs)
            value = dict(status=status, completed=len(runs), total=48, active=active, active_step=step,
                elapsed_seconds=elapsed, eta_seconds=None if cost is None else cost * (48 - len(runs)),
                binding_sha256=digest(binding))
            old.cache.atomic_json(progress_path, value)
        old.cache.atomic_json(summary_path, summary)
        progress()
        try:
            for candidate in spec["candidates"]:
                for fold in folds["folds"]:
                    train, val, train_reg, val_reg = splits[fold["fold_id"]]
                    for seed in spec["seeds"]:
                        active = dict(candidate=candidate["id"], fold_id=fold["fold_id"], seed=seed)
                        log("run_start", **active, completed=len(runs), total=48)
                        progress(active, 0)
                        result = run_one(old, source_state, train, val, train_reg, val_reg, candidate, fold, spec,
                            seed=seed, device=device, output=output, binding=binding,
                            source_head_hash=binding["source_head_file_sha256"],
                            on_record=lambda record: progress(active, record["step"]))
                        runs.append(result)
                        paired_checks(runs)
                        summary["runs"].append(dict(candidate=result["candidate"], fold_id=result["fold_id"],
                            seed=seed, status="complete", result=f'result_{candidate["id"]}_fold{fold["fold_id"]}_{seed}.json',
                            result_sha256=result["result_sha256"], checkpoint=result["checkpoint"],
                            checkpoint_sha256=result["checkpoint_sha256"], metrics=result["metrics"]))
                        summary["completed"] = len(runs)
                        old.cache.atomic_json(summary_path, summary)
                        progress()
                        log("run_complete", **active, completed=len(runs), total=48, metrics=result["metrics"])
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
            summary["paired_checks"] = paired_checks(runs)
            summary["candidates"] = build_candidate_summaries(runs, registration, spec)
            summary["selection"] = select_candidates(summary["candidates"], spec)
            summary["status"] = "complete"
            summary["elapsed_seconds"] = time.perf_counter() - started
            summary["summary_sha256"] = digest(summary)
            old.cache.atomic_json(summary_path, summary)
            progress(status="complete")
            return summary
        except BaseException as exc:
            summary.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
            old.cache.atomic_json(summary_path, summary)
            progress(status="failed")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--folds", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    summary = run_development(code_root=args.code_root, cache=args.cache, folds_path=args.folds,
                              spec_path=args.spec, output=args.out, device=args.device)
    log("development_complete", status=summary["status"], completed=summary["completed"],
        selected_candidate=summary["selection"]["selected_candidate"], summary_sha256=summary["summary_sha256"])


if __name__ == "__main__":
    main()
