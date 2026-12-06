"""Check real CPU training batches before authorizing a limited GPU probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
REPO = BASE / "repo"
sys.path[:0] = [str(REPO), str(REPO / "pointcept/models/PLA"),
               str(REPO / "dual_teacher_v4"), str(REPO / "ext_train")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "input audit is CPU-only")
    require(not args.output.exists(), "input gate already exists")
    protocol_path = args.config.with_suffix(".protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    require(protocol["config_sha256"] == digest(args.config), "configuration changed")
    for item in protocol["inputs"].values():
        require(digest(item["path"]) == item["sha256"], "bound input changed")
    import torch
    import pdcat_trainer
    import pointcept.datasets.strict_datasets
    from pointcept.datasets import build_dataset, collate_fn
    from pointcept.utils.config import Config
    cfg = Config.fromfile(str(args.config))
    require(cfg.train.type == "PDCATExtTrainer" and not cfg.evaluate, "unexpected training entry")
    original_load = np.load
    opened_original = set()
    geometry_roots = (Path("/chencen005/server_management/datasets/public/ScanNet200"),
                      Path("/chencen005/server_management/datasets/public/ScanNetpp"))

    def guarded_load(file, *positional, **keywords):
        if isinstance(file, (str, os.PathLike)):
            path = Path(file).resolve()
            for root in geometry_roots:
                if root == path or root in path.parents:
                    require(path.name in {"coord.npy", "color.npy", "normal.npy"},
                            "training reader attempted original GT access")
                    opened_original.add(str(path))
        return original_load(file, *positional, **keywords)

    np.load = guarded_load
    cases = []
    try:
        train = build_dataset(cfg.data.train)
        support = build_dataset(getattr(cfg.data, cfg.regis_train_list[0]))
        random.seed(cfg.seed)
        np.random.seed(cfg.seed % (2 ** 32))
        samples = [train[index] for index in (0, len(train) // 2)]
        batch = collate_fn(samples)
        n = len(batch["segment"])
        required = ("anchor_conf", "anchor_mask", "mask", "ext_source_id", "ext_point_id",
                    "ext_source_kind", "ext_epoch", "ext_instance_label", "ext_instance_conf", "ext_instance_valid")
        require(all(k in batch and len(batch[k]) == n for k in required), "batch lost a point-level field")
        def array(value):
            return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        target = array(batch["segment"]).reshape(-1)
        kinds = array(batch["ext_source_kind"]).reshape(-1)
        anchors = array(batch["anchor_mask"]).reshape(-1).astype(bool)
        pdcat_trainer.validate_point_identity(array(batch["ext_source_id"]).reshape(-1),
            array(batch["ext_point_id"]).reshape(-1), kinds, array(batch["mask"]).reshape(-1), train.source_table)
        pdcat_trainer.source_partitions(target, target, np.zeros(n, dtype=bool), kinds,
                                       anchors, cfg.data.num_bases, cfg.data.num_base_novels)
        require(np.count_nonzero(kinds == 1) > 0, "base supervision was lost")
        require(np.isfinite(array(batch["coord"])).all() and np.isfinite(array(batch["feat"])).all(),
                "nonfinite real model inputs")
        # Verify actual authorized identities, not just equal array lengths.
        source = array(batch["ext_source_id"]).reshape(-1)
        point = array(batch["ext_point_id"]).reshape(-1)
        for sid in np.unique(source):
            row = train.source_table[int(sid)]
            at = source == sid
            rel = row["relative_path"]
            if row["kind"] == "base":
                base = original_load(str(train.adapter_root / train.base_labels[rel]["path"]), allow_pickle=False)
                protected = at & (kinds == 1)
                require(np.array_equal(target[protected], base[point[protected]]), "base label/point identity changed")
            else:
                record = train.records[row["record_index"]]
                mask = original_load(str(train.adapter_root / record["mask_path"]), allow_pickle=False)
                known = at & (kinds == 2)
                require(np.all(mask[point[known]]) and np.all(target[known] == record["basefirst_id"]),
                        "support supervision is not its registered positive mask")
        for index in (0, len(support) // 2):
            sample = support[index]
            labels = array(sample["segment"]).reshape(-1)
            require(np.any(labels >= cfg.data.num_bases) and np.all((labels == -1) |
                    ((labels >= cfg.data.num_bases) & (labels < cfg.data.num_base_novels))),
                    "support loader exposed an unregistered/base label")
        cases.append({"batch_points": n, "source_counts": np.bincount(kinds, minlength=4).tolist(),
                      "instance_valid_points": int(array(batch["ext_instance_valid"]).sum()),
                      "support_records": len(support), "train_scenes": len(train),
                      "original_geometry_files_opened": len(opened_original),
                      "original_label_files_opened": 0})
    finally:
        np.load = original_load
    require(not torch.cuda.is_initialized(), "CPU preflight initialized a GPU")
    result = {"schema": "pdcat_training_readiness_v1", "complete": True,
              "scope": "training_input_probe", "training_inputs_ready": True,
              "training_ready": True, "full_p0_pass": False, "query_or_val_gt_used": False,
              "config_sha256": digest(args.config), "protocol_sha256": digest(protocol_path),
              "registration": protocol["registration"], "variant": protocol["variant"], "checks": cases,
              "reader_sha256": digest(REPO / "pointcept/datasets/strict_datasets.py"),
              "trainer_sha256": digest(REPO / "ext_train/pdcat_trainer.py"),
              "actual_model_forward_passed": False, "model_parameters_trained": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2)
        fp.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
