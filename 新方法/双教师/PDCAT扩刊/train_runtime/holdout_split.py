"""Create and verify the fixed, base-only PDCAT training holdout inventory.

This module reads only adapter.json and the two registered support manifests.
It never opens geometry or point-label arrays. The manifest hash is an
integrity check, not a signature; validation recomputes the entire split.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


SCHEMA = "pdcat_training_holdout_v1"
ALGORITHM = "sha256_scene_rank_v1"
SEED = 20261126
MIN_SCENES = 4
MAX_SCENES = 16
SAMPLE_MULTIPLE = 8
TRAIN_SPLITS = {"sc200": "train", "scpp": "train_grid1mm_chunk6x6_stride3x3"}


def _need(value, message):
    if not value:
        raise ValueError(message)


def _relative(value, field):
    _need(isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
          field + " must be a canonical relative path")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    _need(not posix.is_absolute() and not windows.is_absolute() and not windows.drive
          and all(x not in ("", ".", "..") for x in value.split("/")),
          field + " must be a canonical relative path")
    return value


def _inside(root, value, field):
    path = (root / _relative(value, field)).resolve()
    _need(root in path.parents, field + " escapes adapter_root")
    return path


def _sha(value, field):
    _need(isinstance(value, str) and len(value) == 64
          and all(c in "0123456789abcdef" for c in value), field + " must be a SHA-256")
    return value


def _load_json(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw.decode("utf-8"))
    _need(isinstance(value, dict), "expected a JSON object: " + str(path))
    return value, hashlib.sha256(raw).hexdigest()


def _canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _check_base(root, dataset, rel, row):
    _relative(rel, "base relative_path")
    _need(isinstance(row, dict), "invalid base label record")
    parts = rel.split("/")
    _need(len(parts) == 2, "invalid training sample path")
    scene = row.get("scene")
    _need(isinstance(scene, str) and scene and "/" not in scene and "\\" not in scene,
          "invalid original scene")
    if parts[0] == "train":
        _need(parts[1] == scene and row.get("relative_chunk") is None,
              "full-scene path does not match its scene")
    else:
        _need(dataset == "scpp" and parts[0] == TRAIN_SPLITS["scpp"]
              and row.get("relative_chunk") == rel and parts[1].startswith(scene + "_")
              and parts[1][len(scene) + 1:].isdigit(), "chunk does not match its parent scene")
    _inside(root, row.get("path"), "base label path")
    _sha(row.get("sha256"), "base label sha256")
    _sha(row.get("coord_sha256"), "coord sha256")
    _need(isinstance(row.get("n_points"), int) and not isinstance(row["n_points"], bool)
          and row["n_points"] > 0, "invalid base point count")
    return scene


def create_holdout_manifest(adapter_path, dataset, fold=2):
    """Return the frozen split for a dataset and both shots of one fold."""
    _need(dataset in TRAIN_SPLITS, "dataset must be sc200 or scpp")
    _need(isinstance(fold, int) and not isinstance(fold, bool) and 1 <= fold <= 5,
          "fold must be an integer from 1 to 5")
    adapter_path = Path(adapter_path).resolve()
    root = adapter_path.parent
    _need(adapter_path.name == "adapter.json", "expected adapter.json")
    adapter, adapter_sha = _load_json(adapter_path)
    _need(adapter.get("schema") == "pdcat_budget_adapter_v1" and adapter.get("complete") is True,
          "budget adapter is invalid or incomplete")
    spec = adapter.get("datasets", {}).get(dataset)
    _need(isinstance(spec, dict), "dataset absent from adapter")
    classes, base_names = spec.get("classes"), spec.get("base_names")
    _need(isinstance(classes, list) and isinstance(base_names, list) and len(base_names) == 12
          and classes[:12] == base_names and all(isinstance(x, str) and x for x in classes)
          and len(set(classes)) == len(classes), "invalid base-first classes")
    prefixes = spec.get("allowed_train_prefixes")
    split = TRAIN_SPLITS[dataset]
    _need(isinstance(prefixes, list) and split in prefixes and "train" in prefixes,
          "adapter does not authorize the required training inventories")
    labels = spec.get("base_labels")
    _need(isinstance(labels, dict) and labels, "missing base labels")
    train_samples = sorted(rel for rel in labels if rel.startswith(split + "/"))
    _need(train_samples, "empty training inventory")
    scenes = {rel: _check_base(root, dataset, rel, labels[rel]) for rel in train_samples}
    all_scenes = sorted(set(scenes.values()))
    full_paths = {}
    for scene in all_scenes:
        rel = "train/" + scene
        _need(rel in labels and _check_base(root, dataset, rel, labels[rel]) == scene,
              "original train scene missing its adapter base labels: " + scene)
        full_paths[scene] = rel

    registrations = {}
    support_scenes = set()
    for shot in (1, 5):
        name = "%s_k%d_r%d" % (dataset, shot, fold)
        entry = adapter.get("registrations", {}).get(name)
        _need(isinstance(entry, dict) and entry.get("dataset") == dataset
              and entry.get("shot") == shot and entry.get("fold") == fold,
              "required paired registration missing or mismatched: " + name)
        support_sha = _sha(entry.get("support_sha256"), "support_sha256")
        registry, registry_sha = _load_json(_inside(root, entry.get("path"), "registration path"))
        _need(registry_sha == _sha(entry.get("sha256"), "registration sha256"),
              "registration SHA-256 mismatch: " + name)
        _need(registry.get("schema") == "pdcat_budget_registration_v1"
              and registry.get("dataset") == dataset and registry.get("shot") == shot
              and registry.get("fold") == fold and registry.get("support_sha256") == support_sha,
              "registration identity mismatch: " + name)
        records = registry.get("records")
        _need(isinstance(records, list) and records, "empty paired registration: " + name)
        for record in records:
            _need(isinstance(record, dict), "invalid support record")
            rel = _relative(record.get("relative_path"), "support relative_path")
            _need(rel in labels, "support absent from adapter base inventory")
            scene = _check_base(root, dataset, rel, labels[rel])
            base = labels[rel]
            _need(record.get("scene") == scene and record.get("relative_chunk") == base["relative_chunk"]
                  and record.get("coord_sha256") == base["coord_sha256"]
                  and record.get("n_points") == base["n_points"], "support/base geometry mismatch")
            support_scenes.add(scene)
        registrations[name] = {"shot": shot, "registration_sha256": registry_sha,
                               "support_sha256": support_sha}

    candidates = sorted(set(all_scenes) - support_scenes,
                        key=lambda scene: (hashlib.sha256(
                            ("%s:%d:%s" % (ALGORITHM, SEED, scene)).encode("utf-8")
                        ).hexdigest(), scene))
    _need(len(candidates) >= MIN_SCENES, "fewer than four support-disjoint original scenes")
    for count in range(min(MAX_SCENES, len(candidates)), MIN_SCENES - 1, -1):
        heldout = set(candidates[:count])
        remaining = [rel for rel in train_samples if scenes[rel] not in heldout]
        if len(remaining) >= SAMPLE_MULTIPLE:
            break
    else:
        raise ValueError("not enough training samples after holding out four original scenes")
    keep = len(remaining) - len(remaining) % SAMPLE_MULTIPLE
    kept, truncated = remaining[:keep], remaining[keep:]
    heldout_records = []
    for scene in sorted(heldout):
        rel = full_paths[scene]
        row = labels[rel]
        heldout_records.append({"scene": scene, "relative_path": rel,
                                "base_label_path": row["path"], "base_label_sha256": row["sha256"],
                                "coord_sha256": row["coord_sha256"], "n_points": row["n_points"]})
    manifest = {"schema": SCHEMA, "dataset": dataset, "adapter_sha256": adapter_sha,
                "classes": classes, "fold": fold, "train_split": split,
                "algorithm": ALGORITHM, "seed": SEED, "min_scenes": MIN_SCENES,
                "max_scenes": MAX_SCENES, "sample_multiple": SAMPLE_MULTIPLE,
                "registrations": registrations, "support_scenes": sorted(support_scenes),
                "all_train_scenes": all_scenes,
                "train_scenes_before_truncation": sorted({scenes[rel] for rel in remaining}),
                "train_scenes": sorted({scenes[rel] for rel in kept}),
                "heldout_scenes": sorted(heldout), "train_samples": kept,
                "truncated_samples": truncated, "heldout_samples": heldout_records}
    manifest["split_sha256"] = _canonical_digest(manifest)
    return manifest


def resolve_manifest_path(adapter_root, value):
    path = Path(value)
    _need(".." not in path.parts, "holdout manifest contains path traversal")
    if not path.is_absolute():
        path = _inside(Path(adapter_root).resolve(), str(value), "holdout manifest")
    return path.resolve()


def load_holdout_manifest(adapter_path, manifest_path, dataset, registration, split=None):
    """Read and fully recompute a manifest; reject any altered inventory or binding."""
    path = resolve_manifest_path(Path(adapter_path).resolve().parent, manifest_path)
    manifest, _ = _load_json(path)
    fold = manifest.get("fold")
    expected = create_holdout_manifest(adapter_path, dataset, fold)
    _need(manifest == expected, "holdout manifest does not match the adapter and paired registrations")
    _need(registration in expected["registrations"], "registration is not bound by holdout manifest")
    if split is not None:
        _need(split == expected["train_split"], "holdout training split mismatch")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(TRAIN_SPLITS), required=True)
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = create_holdout_manifest(args.adapter, args.dataset, args.fold)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "dataset": args.dataset,
                      "heldout_scenes": len(manifest["heldout_scenes"]),
                      "train_samples": len(manifest["train_samples"]),
                      "truncated_samples": len(manifest["truncated_samples"]),
                      "split_sha256": manifest["split_sha256"]}))


if __name__ == "__main__":
    main()
