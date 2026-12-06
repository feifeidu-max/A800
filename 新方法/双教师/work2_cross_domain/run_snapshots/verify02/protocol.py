"""Pure-CPU label-space compiler for the proposed source-free cross-domain task.

No dataset samples, checkpoints or GPUs are opened here. Names/IDs must come from
recorded dataset metadata. Query GT mapping is evaluator-only; the adaptation
mask exposes only the registered target novel class for a support entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


class ProtocolError(ValueError):
    pass


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_group(rows, label):
    if not isinstance(rows, list) or not rows:
        raise ProtocolError(label + " must contain metadata rows")
    names, ids = set(), set()
    for row in rows:
        if not isinstance(row.get("name"), str) or not row["name"].strip():
            raise ProtocolError(label + " has an invalid name")
        raw = row.get("raw_id")
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ProtocolError(label + " has an invalid raw ID")
        if row["name"] in names or raw in ids:
            raise ProtocolError(label + " duplicates a name or raw ID")
        names.add(row["name"])
        ids.add(raw)
    return names


def compile_protocol(evidence):
    groups = ("source_base", "source_novel", "target_base", "target_novel")
    names = {key: validate_group(evidence[key], key) for key in groups}
    for domain in ("source", "target"):
        if names[domain + "_base"] & names[domain + "_novel"]:
            raise ProtocolError(domain + " base/novel names overlap")
        ids = [row["raw_id"] for key in (domain + "_base", domain + "_novel")
               for row in evidence[key]]
        if len(set(ids)) != len(ids):
            raise ProtocolError(domain + " metadata aliases multiple classes to the same raw ID")
    if names["source_base"] & names["target_novel"]:
        raise ProtocolError("target novel has source base label exposure")
    source_base = [r["name"] for r in evidence["source_base"]]
    target_novel = [r["name"] for r in evidence["target_novel"]]
    common = [name for name in source_base if name in names["target_base"]]
    if not common:
        raise ProtocolError("no shared base classes")
    internal = source_base + target_novel
    evaluated = common + target_novel
    internal_to_eval = [evaluated.index(n) if n in evaluated else -2 for n in internal]
    target_lookup = {r["raw_id"]: r["name"] for key in ("target_base", "target_novel")
                     for r in evidence[key]}
    target_gt_map = {str(raw): evaluated.index(name) if name in evaluated else -1
                     for raw, name in target_lookup.items()}
    novel_raw_to_internal = {str(r["raw_id"]): internal.index(r["name"])
                            for r in evidence["target_novel"]}
    result = {
        "version": 1,
        "protocol_name": "SF-CD-GFS-partial-base-7plus18-candidate",
        "status": "candidate_metadata_only_not_gpu_ready",
        "original_equal_base_gate": names["source_base"] == names["target_base"],
        "source_base_names": source_base,
        "common_base_names": common,
        "source_only_base_names": [n for n in source_base if n not in common],
        "target_only_base_names": [r["name"] for r in evidence["target_base"]
                                    if r["name"] not in names["source_base"]],
        "target_novel_names": target_novel,
        "phase2_exposed_target_novel_names": [n for n in target_novel if n in names["source_novel"]],
        "internal_class_names": internal,
        "evaluation_class_names": evaluated,
        "num_source_base": len(source_base),
        "num_evaluation_base": len(common),
        "num_evaluation_novel": len(target_novel),
        "num_internal_classes": len(internal),
        "internal_to_eval": internal_to_eval,
        "target_raw_to_eval": target_gt_map,
        "target_novel_raw_to_internal": novel_raw_to_internal,
        "unknown_gt": -1,
        "source_private_prediction": -2,
        "prediction_policy": "argmax all internal classes; source-private predictions count as errors on valid GT",
        "target_adaptation_labels": "registered novel positive points only; all other points ignore",
        "source_free_boundary": "no source samples during target adaptation; metadata/provenance audit is separate",
        "source_model_policy": "base-only Phase1 with verified provenance; reject source Phase2 and target-trained models",
        "evidence_sha256": digest_json(evidence),
        "claims_not_established": ["semantic equivalence beyond exact names", "new method efficacy",
                                    "novelty", "source checkpoint provenance beyond provided records"],
    }
    result["protocol_sha256"] = digest_json(result)
    return result


def authorized_support_mask(raw_labels, *, scene, registered_raw_class, entries, protocol):
    """Return only current entry positives, without allowing target base labels."""
    allowed = {(str(e["scene"]), int(e["raw_class_id"])) for e in entries}
    pair = (str(scene), int(registered_raw_class))
    if pair not in allowed:
        raise ProtocolError("unregistered scene/class support request")
    mapping = protocol["target_novel_raw_to_internal"]
    key = str(registered_raw_class)
    if key not in mapping:
        raise ProtocolError("support request is not a target novel class")
    return [mapping[key] if int(value) == registered_raw_class else -1 for value in raw_labels]


def evaluation_confusion(pred_internal, gt_raw, protocol):
    """Rectangular confusion: last prediction column records source-private errors.

    The last column is never excluded from target-class unions. Ignoring that
    column would incorrectly reward predictions of source-only classes.
    """
    if len(pred_internal) != len(gt_raw):
        raise ProtocolError("prediction/GT lengths differ")
    count = len(protocol["evaluation_class_names"])
    cm = [[0] * (count + 1) for _ in range(count)]
    pred_map = protocol["internal_to_eval"]
    gt_map = protocol["target_raw_to_eval"]
    for pred, raw in zip(pred_internal, gt_raw):
        if isinstance(pred, bool) or not isinstance(pred, int) or not 0 <= pred < len(pred_map):
            raise ProtocolError("invalid internal prediction")
        target = gt_map.get(str(raw), -1)
        if target < 0:
            continue
        mapped = pred_map[pred]
        cm[target][mapped if mapped >= 0 else count] += 1
    return cm


def metrics(cm, num_base):
    count = len(cm)
    if not 0 < num_base < count or any(len(row) != count + 1 for row in cm):
        raise ProtocolError("expected C by C+1 confusion with both base and novel")
    iou = []
    for c in range(count):
        intersection = cm[c][c]
        union = sum(cm[c]) + sum(row[c] for row in cm) - intersection
        iou.append(intersection / union if union else 0.0)
    base = sum(iou[:num_base]) / num_base
    novel = sum(iou[num_base:]) / (count - num_base)
    return {"base": base, "novel": novel, "all": sum(iou) / count,
            "hm": 2 * base * novel / (base + novel) if base + novel else 0.0,
            "iou": iou, "source_private_predictions_on_valid_gt": sum(row[-1] for row in cm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    result = compile_protocol(evidence)
    path = Path(args.out)
    if path.exists():
        raise FileExistsError("Refuse overwriting a protocol snapshot")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "original_equal_base_gate", "common_base_names", "source_only_base_names",
        "target_only_base_names", "target_novel_names", "num_internal_classes",
        "num_evaluation_base", "num_evaluation_novel", "protocol_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
