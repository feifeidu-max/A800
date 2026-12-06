"""Sequential production head-only training from the committed CPU support cache.

The original head_train.py remains CPU-only. This runner reuses its validation,
point sampler and losses, and never imports/loads a backbone or target dataset.
All .pth artifacts use schema cross_domain_head_v1 and a flat state_dict of the
8 head tensors. Restricted CPU loading with weights_only=True is supported.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from build_support_cache import (HERE, SEEDS, SOURCE_SHA256, CacheBoundaryError,
    atomic_json, atomic_torch, configure_device, directory_lock, load_cache,
    peak_memory, read_json, sha256_file, validate_spec)
from head_train import (TrainingBoundaryError, _sample, cache_hash,
    forward_base_mass_loss, protection_mask, tensor_state_hash, validate_entries)
from novel_head import CrossDomainHead, SOURCE_BASE_NAMES
from protocol import digest_json

HEAD_SCHEMA = "cross_domain_head_v1"
SUMMARY_SCHEMA = "cross_domain_training_summary_v1"
TRAINABLE_NAMES = frozenset(("novel_proto", "classifier_n.0.weight",
                            "classifier_n.2.weight", "classifier_n.4.weight"))
BASE_NAMES = frozenset(("base_proto", "classifier.0.weight", "classifier.2.weight", "classifier.4.weight"))


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu(v) for v in value)
    return value


def rng_state(device):
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=dict(kind=state[0], keys=torch.from_numpy(state[1].astype(np.int64)),
        pos=int(state[2]), has_gauss=int(state[3]), cached_gaussian=float(state[4])),
        torch_cpu=torch.random.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state(device).cpu() if torch.device(device).type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value["kind"], value["keys"].numpy().astype(np.uint32), value["pos"],
                         value["has_gauss"], value["cached_gaussian"]))
    torch.random.set_rng_state(state["torch_cpu"])
    if torch.device(device).type == "cuda" and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def parameter_counts(head):
    named = dict(head.named_parameters())
    if set(named) != TRAINABLE_NAMES | BASE_NAMES:
        raise TrainingBoundaryError("Only the eight head tensors are permitted; no backbone")
    if {name for name, value in named.items() if value.requires_grad} != TRAINABLE_NAMES:
        raise TrainingBoundaryError("Only novel_proto and classifier_n may train")
    return dict(total=sum(v.numel() for v in named.values()),
        trainable=sum(v.numel() for k, v in named.items() if k in TRAINABLE_NAMES),
        frozen_source_head=sum(v.numel() for k, v in named.items() if k in BASE_NAMES),
        backbone_loaded=False, by_parameter={k: dict(numel=v.numel(), requires_grad=v.requires_grad)
                                             for k, v in named.items()})


def _assert_base(head, expected_hash):
    if any(p.requires_grad or p.grad is not None for n, p in head.named_parameters() if n in BASE_NAMES):
        raise TrainingBoundaryError("Frozen source head received a gradient")
    if tensor_state_hash(head, ("base_proto", "classifier")) != expected_hash:
        raise TrainingBoundaryError("Frozen base head changed")


def head_payload(head, *, arm, seed, step, initial_hash, cache_identity, protocol_hash,
                 source_head_file_sha256):
    return dict(schema=HEAD_SCHEMA, state_dict=_cpu(head.state_dict()), arm=arm, seed=int(seed), step=int(step),
        initial_head_sha256=initial_hash, head_sha256=tensor_state_hash(head),
        frozen_base_sha256=tensor_state_hash(head, ("base_proto", "classifier")),
        cache_identity_sha256=cache_identity, protocol_sha256=protocol_hash,
        source_checkpoint_sha256=SOURCE_SHA256, source_head_file_sha256=source_head_file_sha256,
        internal_class_names=list(SOURCE_BASE_NAMES), num_internal_classes=30,
        state_dict_contract="8 head tensors only; no backbone; source12 then target18")


def _verify_checkpoint(payload, head, *, arm, seed, initial_hash, cache_identity, protocol_hash,
                       source_head_file_sha256):
    expected = dict(schema=HEAD_SCHEMA, arm=arm, seed=int(seed), initial_head_sha256=initial_hash,
        cache_identity_sha256=cache_identity, protocol_sha256=protocol_hash,
        source_checkpoint_sha256=SOURCE_SHA256, source_head_file_sha256=source_head_file_sha256)
    if any(payload.get(k) != v for k, v in expected.items()):
        raise TrainingBoundaryError("Head checkpoint identity differs")
    if set(payload["state_dict"]) != TRAINABLE_NAMES | BASE_NAMES:
        raise TrainingBoundaryError("Checkpoint includes non-head state or missing head tensors")
    base_hash = tensor_state_hash(head, ("base_proto", "classifier"))
    head.load_state_dict(payload["state_dict"], strict=True)
    if tensor_state_hash(head) != payload["head_sha256"] or payload["frozen_base_sha256"] != base_hash:
        raise TrainingBoundaryError("Checkpoint head tensor hash differs")
    _assert_base(head, base_hash)


def save_initialization(source_state, output, *, seed, cache_identity, protocol_hash,
                        source_head_file_sha256):
    head = CrossDomainHead.from_source_state(source_state, SOURCE_BASE_NAMES, seed=seed)
    parameter_counts(head)
    initial_hash = tensor_state_hash(head)
    path = Path(output) / f"head_Sinit_{seed}.pth"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        _verify_checkpoint(checkpoint, head, arm="Sinit", seed=seed, initial_hash=initial_hash,
            cache_identity=cache_identity, protocol_hash=protocol_hash,
            source_head_file_sha256=source_head_file_sha256)
        if checkpoint["step"] != 0 or checkpoint["head_sha256"] != initial_hash:
            raise TrainingBoundaryError("Sinit must be the untouched initialized head")
    else:
        atomic_torch(path, head_payload(head, arm="Sinit", seed=seed, step=0, initial_hash=initial_hash,
            cache_identity=cache_identity, protocol_hash=protocol_hash,
            source_head_file_sha256=source_head_file_sha256))
    return dict(seed=seed, checkpoint=path.name, checkpoint_sha256=sha256_file(path),
                initial_head_sha256=initial_hash,
                frozen_base_sha256=tensor_state_hash(head, ("base_proto", "classifier")))


def _sampling_fingerprint(previous, entry_id, point_id):
    digest = hashlib.sha256(bytes.fromhex(previous))
    digest.update(entry_id.encode())
    digest.update(point_id.contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_one(head, entries, registration, *, output, arm, seed, cache_identity, protocol_hash,
              source_head_file_sha256, device="cpu", passes=10, positive_points=1024,
              unlabelled_points=1024, learning_rate=0.001, weight_decay=0.01,
              anchor_weight=0.0, confidence_threshold=0.9, gradient_clip=5.0,
              log_every=90, require_all=True, interrupt_after=None):
    """A production run, with a CPU synthetic seam for exact interrupted-resume tests."""
    validate_entries(entries, protocol_hash, SOURCE_SHA256, registration, require_all_novel=require_all)
    if (isinstance(passes, bool) or not isinstance(passes, int) or passes < 1
            or positive_points < 1 or unlabelled_points < 0 or log_every < 1
            or not 0 <= confidence_threshold <= 1 or arm not in ("B1", "A1")
            or any(not math.isfinite(x) for x in (learning_rate, weight_decay, anchor_weight, gradient_clip))
            or learning_rate <= 0 or weight_decay < 0 or anchor_weight < 0 or gradient_clip <= 0):
        raise TrainingBoundaryError("Invalid predeclared training settings")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path, result_path = output / f"head_{arm}_{seed}.pth", output / f"result_{arm}_{seed}.json"
    device = torch.device(device)
    head.to(device)
    counts = parameter_counts(head)
    initial_hash, base_hash = tensor_state_hash(head), tensor_state_hash(head, ("base_proto", "classifier"))
    input_hash = cache_hash(entries)
    config = dict(passes=passes, positive_points=positive_points, unlabelled_points=unlabelled_points,
        learning_rate=learning_rate, weight_decay=weight_decay, anchor_weight=anchor_weight,
        confidence_threshold=confidence_threshold, gradient_clip=gradient_clip, optimizer="AdamW",
        device=str(device), seed=seed, arm=arm, log_every=log_every)
    parameters = [p for name, p in head.named_parameters() if name in TRAINABLE_NAMES]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = dict(step=0, order=[], position=0, exposure={e["entry_id"]: 0 for e in entries},
        sampling_fingerprint="0" * 64, records=[], elapsed_seconds=0.0,
        totals=dict(ce=0.0, anchor=0.0, loss=0.0, gradient_norm=0.0,
                    positive_points=0, unlabelled_points=0, protected_points=0),
        window=dict(steps=0, ce=0.0, anchor=0.0, loss=0.0, gradient_norm=0.0,
                    positive_points=0, unlabelled_points=0, protected_points=0))
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        _verify_checkpoint(checkpoint, head, arm=arm, seed=seed, initial_hash=initial_hash,
            cache_identity=cache_identity, protocol_hash=protocol_hash,
            source_head_file_sha256=source_head_file_sha256)
        if checkpoint.get("config") != config or checkpoint.get("cache_sha256") != input_hash:
            raise TrainingBoundaryError("Cannot resume with changed hyperparameters or cache tensors")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        generator.set_state(checkpoint["sampling_generator_state"])
        restore_rng(checkpoint["rng_state"], device)
        state = checkpoint["training_state"]
        if (state["step"] != checkpoint["step"] or state["step"] > passes * len(entries)
                or sum(state["exposure"].values()) != state["step"]
                or set(state["exposure"]) != {e["entry_id"] for e in entries}):
            raise TrainingBoundaryError("Checkpoint exposure/step state is inconsistent")
        del checkpoint
    elif result_path.exists():
        raise TrainingBoundaryError("Result exists without its head checkpoint")
    head.train()
    last_saved_time = time.perf_counter()

    def save_checkpoint():
        nonlocal last_saved_time
        now = time.perf_counter()
        state["elapsed_seconds"] += now - last_saved_time
        last_saved_time = now
        _assert_base(head, base_hash)
        payload = head_payload(head, arm=arm, seed=seed, step=state["step"], initial_hash=initial_hash,
            cache_identity=cache_identity, protocol_hash=protocol_hash,
            source_head_file_sha256=source_head_file_sha256)
        payload.update(config=config, cache_sha256=input_hash, optimizer_state_dict=_cpu(optimizer.state_dict()),
            sampling_generator_state=generator.get_state(), rng_state=rng_state(device), training_state=copy.deepcopy(state))
        atomic_torch(checkpoint_path, payload)

    while state["step"] < passes * len(entries):
        if state["position"] == len(state["order"]):
            state["order"] = torch.randperm(len(entries), generator=generator).tolist()
            state["position"] = 0
        entry = entries[state["order"][state["position"]]]
        target = entry["support_target"]
        pos = _sample(torch.nonzero(target >= 0).flatten(), positive_points, generator)
        unlab = _sample(torch.nonzero(target == -1).flatten(), unlabelled_points, generator)
        ids = torch.cat((pos, unlab))
        # Cache stays on CPU; only this <=2048-point mini-batch moves to CUDA.
        feature, labels = entry["features"][ids].to(device), target[ids].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = head(feature)
        source_logits = logits[:, :12].detach()
        ce = F.cross_entropy(logits[:len(pos)], labels[:len(pos)])
        protect = protection_mask(source_logits, labels, confidence_threshold)
        anchor = forward_base_mass_loss(logits, source_logits, protect)
        loss = ce + anchor_weight * anchor
        if not torch.isfinite(loss):
            raise TrainingBoundaryError("Non-finite head loss")
        loss.backward()
        if any(p.grad is not None for name, p in head.named_parameters() if name in BASE_NAMES):
            raise TrainingBoundaryError("Source head has a gradient")
        norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
        if not torch.isfinite(norm):
            raise TrainingBoundaryError("Non-finite novel-head gradients")
        optimizer.step()
        state["sampling_fingerprint"] = _sampling_fingerprint(state["sampling_fingerprint"],
            entry["entry_id"], entry["point_id"][ids])
        state["position"] += 1
        state["step"] += 1
        state["exposure"][entry["entry_id"]] += 1
        values = dict(ce=float(ce.detach()), anchor=float(anchor.detach()), loss=float(loss.detach()),
            gradient_norm=float(norm), positive_points=len(pos), unlabelled_points=len(unlab),
            protected_points=int(protect.sum()))
        for key, value in values.items():
            state["totals"][key] += value
            state["window"][key] += value
        state["window"]["steps"] += 1
        if state["step"] % log_every == 0 or state["step"] == passes * len(entries):
            window = state["window"]
            record = dict(step=state["step"], completed_passes=state["step"] // len(entries),
                sampling_fingerprint=state["sampling_fingerprint"], **{
                    k: v / window["steps"] for k, v in window.items() if k != "steps"})
            state["records"].append(record)
            print(json.dumps(dict(stage="head_training", arm=arm, seed=seed, **record)), flush=True)
            state["window"] = {key: 0 for key in window}
            save_checkpoint()
        if interrupt_after is not None and state["step"] == interrupt_after:
            save_checkpoint()
            return dict(status="interrupted_cpu_test", step=state["step"])
        del feature, labels, logits, source_logits, ce, anchor, loss, protect
    _assert_base(head, base_hash)
    if cache_hash(entries) != input_hash or set(state["exposure"].values()) != {passes}:
        raise TrainingBoundaryError("Cache mutated or support-entry exposure differs")
    if not checkpoint_path.exists():
        save_checkpoint()
    result = dict(status="complete", arm=arm, seed=seed, steps=state["step"],
        initial_head_sha256=initial_hash, final_head_sha256=tensor_state_hash(head),
        frozen_base_sha256=base_hash, frozen_base_unchanged=True, source_gradients=False,
        cache_identity_sha256=cache_identity, cache_sha256=input_hash, cache_unchanged=True,
        sampling_fingerprint=state["sampling_fingerprint"], exposure=state["exposure"],
        parameter_counts=counts, checkpoint=checkpoint_path.name, checkpoint_sha256=sha256_file(checkpoint_path),
        elapsed_seconds=state["elapsed_seconds"], peak_memory=peak_memory(device), config=config,
        training_metrics=dict(means={k: v / state["step"] for k, v in state["totals"].items()},
                              totals=state["totals"], records=state["records"]),
        training_feature_policy="frozen mean fragment features; source head recomputed on these features",
        target_validation_accessed=False, target_base_ground_truth_accessed=False,
        hyperparameter_search=False)
    atomic_json(result_path, result)
    return result


def paired_checks(results, seeds):
    checks = []
    for seed in seeds:
        b = next(r for r in results if r["seed"] == seed and r["arm"] == "B1")
        a = next(r for r in results if r["seed"] == seed and r["arm"] == "A1")
        check = dict(seed=seed, same_initialization=b["initial_head_sha256"] == a["initial_head_sha256"],
            same_sampling=b["sampling_fingerprint"] == a["sampling_fingerprint"],
            same_exposure=b["exposure"] == a["exposure"],
            same_frozen_base=b["frozen_base_sha256"] == a["frozen_base_sha256"],
            same_cache=b["cache_sha256"] == a["cache_sha256"])
        if not all(value for key, value in check.items() if key != "seed"):
            raise TrainingBoundaryError("B1/A1 pairing failed")
        checks.append(check)
    return checks


def run_training(*, cache, registration, spec, output, device="cuda:0"):
    validate_spec(spec)
    entries, source_state, manifest = load_cache(cache, registration)
    identity = manifest["identity"]
    if identity["protocol_sha256"] != spec["protocol_sha256"] or identity["execution_spec_sha256"] != digest_json(spec):
        raise CacheBoundaryError("Training specification does not match feature extraction")
    device = configure_device(device)
    output = Path(output)
    hp, token = spec["head_training"], manifest["cache_identity_sha256"]
    source_file_hash = manifest["source_head"]["file_sha256"]
    with directory_lock(output):
        summary_path = output / "training_summary.json"
        if summary_path.exists():
            previous = read_json(summary_path)
            if (previous.get("cache_identity_sha256") != token
                    or previous.get("execution_spec_sha256") != digest_json(spec)):
                raise TrainingBoundaryError("Existing training output has a different experiment identity")
        summary = dict(schema=SUMMARY_SCHEMA, status="running", cache_identity_sha256=token,
            protocol_sha256=identity["protocol_sha256"], source_checkpoint_sha256=SOURCE_SHA256,
            execution_spec_sha256=digest_json(spec), initializations=[], runs=[], paired_checks=[],
            source_head_file_sha256=source_file_hash, seeds=list(SEEDS), shot=5, trial=1,
            recipe_sha256=identity["recipe_sha256"], additional_augmentation=False,
            run_order=[dict(seed=seed, arm=arm) for seed in SEEDS for arm in ("B1", "A1")])
        for seed in SEEDS:
            initial = save_initialization(source_state, output, seed=seed, cache_identity=token,
                protocol_hash=identity["protocol_sha256"], source_head_file_sha256=source_file_hash)
            summary["initializations"].append(initial)
            atomic_json(summary_path, summary)
            for arm in ("B1", "A1"):
                # No source checkpoint or backbone is loaded here, on either CPU or CUDA.
                head = CrossDomainHead.from_source_state(source_state, SOURCE_BASE_NAMES, seed=seed)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                result = train_one(head, entries, registration, output=output, arm=arm, seed=seed,
                    cache_identity=token, protocol_hash=identity["protocol_sha256"],
                    source_head_file_sha256=source_file_hash, device=device,
                    passes=hp["steps_per_entry"], positive_points=hp["positive_points_per_entry"],
                    unlabelled_points=hp["unlabelled_points_per_entry"], learning_rate=hp["learning_rate"],
                    weight_decay=hp["weight_decay"], anchor_weight=hp["anchor_weight_" + arm],
                    confidence_threshold=hp["source_confidence_threshold"], gradient_clip=hp["gradient_clip_norm"])
                if result["initial_head_sha256"] != initial["initial_head_sha256"]:
                    raise TrainingBoundaryError("Training and saved Sinit initialization differ")
                summary["runs"].append(result)
                atomic_json(summary_path, summary)
                del head
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        summary["paired_checks"] = paired_checks(summary["runs"], SEEDS)
        summary["status"] = "complete"
        atomic_json(summary_path, summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--execution-spec", default=str(HERE / "execution_spec_gpu.json"))
    ap.add_argument("--registration-manifest", default=str(HERE / "evidence/target_k5_trial1_manifest.json"))
    ap.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    args = ap.parse_args()
    # Bound CPU work for validation and artifact hashing without affecting the GPU budget.
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    result = run_training(cache=args.cache, registration=read_json(args.registration_manifest),
                          spec=read_json(args.execution_spec), output=args.output, device=args.device)
    print(json.dumps(dict(status=result["status"], runs=len(result["runs"]),
                          paired_checks=result["paired_checks"])), flush=True)


if __name__ == "__main__":
    main()
