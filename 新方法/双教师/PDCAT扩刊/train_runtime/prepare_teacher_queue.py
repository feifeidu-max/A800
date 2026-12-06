"""Publish a GPU teacher-preparation queue only after CPU input checks."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
REPO = BASE / "repo"
ADAPTER = BASE / "budget_assets/full_20261125T110940Z/adapter.json"
READER = BASE / "p0/strict_reader_raw_input_20261125T114746Z_3749487.json"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exclusive_json(path, value):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2, sort_keys=True)
        fp.write("\n")


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "queue preparation is CPU-only")
    require(1 <= args.revision <= 100, "invalid queue revision")
    adapter = json.loads(ADAPTER.read_text(encoding="utf-8"))
    sha = digest(ADAPTER)
    require(adapter.get("complete") is True, "incomplete budget export")
    original_path = BASE / "p0/original_configs_manifest.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    require(original.get("complete") is True and original.get("query_or_val_gt_used") is False,
            "configuration snapshot did not pass its input audit")
    reader = json.loads(READER.read_text(encoding="utf-8"))
    require(reader.get("schema") == "pdcat_strict_reader_raw_input_v1"
            and reader.get("status") == "raw_input_only" and reader.get("adapter_sha256") == sha,
            "reader audit does not match the completed budget export")
    require(reader.get("gpu_started") is False and reader.get("training_success") is False,
            "preparation must not be mistaken for a training result")
    require(set(reader["geometry_file_opens"]) == {"coord.npy", "color.npy", "normal.npy"},
            "reader audit opened unexpected original files")
    require(digest(reader["reader_path"]) == reader["reader_sha256"], "reader source changed")
    keys = [f"{d}_k{k}_r2" for d in ("sc200", "scpp") for k in (1, 5)]
    require({c["registration"] for c in reader["cases"]} == set(keys), "reader audit misses a setting")
    for case in reader["cases"]:
        require(case["status"] == "raw_input_only" and case["train_output_points"] > 0
                and case["support_positive_points"] > 0 and len(case["mixed_novel_ids"]) == 3,
                "real training reader did not expose valid supervision")
    for key in keys:
        record = adapter["registrations"][key]
        support = ADAPTER.parent / record["path"]
        require(digest(support) == record["sha256"], "support registry changed")
        data = json.loads(support.read_text(encoding="utf-8"))
        require(data["support_sha256"] == original["entries"][key]["support_sha256"],
                "configuration/support identity mismatch")
        require(digest(original["entries"][key]["path"]) == original["entries"][key]["sha256"],
                "original configuration snapshot changed")
    weights = {
        "regionplc": (REPO / "pretrain_weights/sparseunet32_636.pth",
                      "2386bc977085fcdf59bf6d714bf6a983eb25bb0470d455b75add36502944aeaf"),
        "clip": (BASE / "assets/clip/ViT-B-32.pt",
                 "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
    }
    for path, expected in weights.values():
        require(digest(path) == expected, "teacher weight differs from the fixed original")
    for ds in ("sc200", "scpp"):
        report = BASE / "p0" / ("alignment_corrected_" + ds + ".json")
        test = json.loads(report.read_text(encoding="utf-8"))
        require(test.get("passed") is True and digest(test["source"]) == test["sha256"],
                "point identity correction has not passed real geometry replay")
    sys.path[:0] = [str(REPO), str(REPO / "pointcept/models/PLA"),
                   str(REPO / "dual_teacher_v4"), str(REPO / "ext_train")]
    import torch
    import pdcat_trainer
    from pointcept.engines.train import TRAINERS
    require(TRAINERS.get("PDCATExtTrainer") is pdcat_trainer.PDCATExtTrainer,
            "real trainer registry does not contain the new training class")
    require(not torch.cuda.is_initialized(), "CPU readiness check unexpectedly initialized CUDA")
    script = REPO / "ext_train/export_strict_teacher.py"
    source_sha = digest(script)
    gate = {
        "schema": "pdcat_teacher_preparation_gate_v1", "complete": True,
        "training_ready": False, "query_or_val_gt_used": False,
        "scope": "four-setting teacher preparation only; not the complete training P0 gate",
        "adapter": {"path": str(ADAPTER), "sha256": sha},
        "reader_audit": {"path": str(READER), "sha256": digest(READER)},
        "configurations": {"path": str(original_path), "sha256": digest(original_path)},
        "teacher_source": {"path": str(script), "sha256": source_sha},
        "software": {name: importlib.metadata.version(name) for name in (
            "torch", "numpy", "spconv-cu118", "flash-attn", "tensorboardX", "protobuf", "clip-anytorch")},
        "cuda_initialized": False,
    }
    gate_path = BASE / "p0" / ("teacher_preparation_gate_r" + str(args.revision) + ".json")
    exclusive_json(gate_path, gate)
    stages = []
    modes = [("p0", 2)] + ([("full", None)] if args.include_full else [])
    for mode, limit in modes:
        for key in keys:
            ds, k, _ = key.split("_")
            directory = BASE / "teacher_evidence" / (mode + "_r" + str(args.revision)) / key
            command = [str(BASE / "env_pointcept/bin/python"), "-I", str(script),
                       "--adapter", str(ADAPTER), "--dataset", ds,
                       "--shot", k[1:], "--fold", "2",
                       "--config", original["entries"][key]["path"], "--repo", str(REPO),
                       "--out-dir", str(directory), "--save-features"]
            if limit is not None:
                command += ["--scene-limit", str(limit)]
            stages.append({"id": f"teacher_{mode}_{key}_rev{args.revision}",
                           "kind": "teacher_export", "command": command,
                           "script_sha256": source_sha,
                           "gates": [{"path": str(gate_path), "sha256": digest(gate_path)}]})
    queue = {"schema": "pdcat_reserved_queue_v1", "reservation_id": 12, "gpu": 2,
             "start_utc8": "2026-11-26 00:00", "end_utc8": "2026-11-28 00:00",
             "scope": "teacher preparation; formal model training is a separate, gated stage",
             "ready": True, "stages": stages}
    queue_path = BASE / "p0" / ("teacher_queue_r" + str(args.revision) + ".json")
    from run_reserved import validate_queue
    validate_queue(queue)
    exclusive_json(queue_path, queue)
    print(json.dumps({"queue": str(queue_path), "stages": len(stages), "gpu": 2,
                      "reservation_id": 12, "training_ready": False,
                      "teacher_gate": str(gate_path)}))


if __name__ == "__main__":
    main()
