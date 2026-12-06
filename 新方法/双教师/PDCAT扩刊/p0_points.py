"""Replay the exact training transforms with reversible per-point markers."""

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

import numpy as np


NAMES = ("RandomDropout", "GridSample", "SphereCrop")
FIELDS = ("anchor_mask", "anchor_conf", "anchor_teacher", "anchor_weight")


def load_classes(source, raw):
    nodes = {n.name: n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef)}
    selected = [nodes[name] for name in NAMES]
    for node in selected:
        node.decorator_list = []
    scope = {"np": np, "random": random}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), scope)
    return [scope[name] for name in NAMES]


def replay(classes, coord):
    drop, grid, crop = classes
    out = []
    for seed in (10, 20, 30):
        for apply_dropout in (False, True):
            random.seed(seed)
            np.random.seed(seed)
            point_ids = np.arange(len(coord), dtype=np.int64)
            markers = {
                "anchor_mask": point_ids % 3 == 0,
                "anchor_conf": (point_ids + 1.0) / (len(coord) + 1),
                "anchor_teacher": point_ids % 5,
                "anchor_weight": (point_ids + 1.0) / (len(coord) + 1) + 0.25,
            }
            data = {"coord": coord.copy(), "segment": point_ids % 57,
                    "all_segment": point_ids.copy(),
                    **{k: v.copy() for k, v in markers.items()}}
            stages = (
                drop(dropout_ratio=0.2, dropout_application_ratio=float(apply_dropout)),
                grid(grid_size=0.02, mode="train", keys=("coord", "segment")),
                crop(point_max=max(1, len(coord) // 8)),
            )
            for name, transform in zip(NAMES, stages):
                before = len(data["coord"])
                data = transform(data)
                ids = data["all_segment"]
                status = {}
                for field in FIELDS:
                    values = data[field]
                    status[field] = {"size": len(values), "mismatched": (
                        int(np.count_nonzero(values != markers[field][ids]))
                        if len(values) == len(ids) else None
                    )}
                if not np.array_equal(data["segment"], ids % 57):
                    raise ValueError("reference point IDs lost alignment with segment")
                out.append({"seed": seed, "dropout": apply_dropout, "stage": name,
                            "before": before, "points": len(ids), "fields": status})
    return out


def verify(source, coords):
    raw = source.read_bytes()
    classes = load_classes(source, raw)
    if coords is None:
        rng = np.random.default_rng(10)
        coord = rng.uniform(-1.0, 1.0, size=(4096, 3)).astype(np.float32)
        coord[1::2] = coord[::2] + 0.001
    else:
        coord = np.load(coords, mmap_mode="r", allow_pickle=False)
        if coord.ndim != 2 or coord.shape[1] != 3 or len(coord) < 10:
            raise ValueError("expected [points, 3] training coordinates")
        coord = coord[:100_000]
        if not np.isfinite(coord).all():
            raise ValueError("non-finite training coordinates")
    result = replay(classes, coord)
    failures = [row for row in result if any(
        item["size"] != row["points"] or item["mismatched"] != 0
        for item in row["fields"].values()
    )]
    if not any(r["dropout"] and r["stage"] == NAMES[0] and r["points"] < r["before"]
               for r in result):
        raise ValueError("dropout branch not exercised")
    if not any(r["stage"] == NAMES[2] and r["points"] < r["before"] for r in result):
        raise ValueError("crop branch not exercised")
    return {"source": str(source), "sha256": hashlib.sha256(raw).hexdigest(),
            "input": str(coords) if coords else "synthetic_training_points",
            "n_input": len(coord), "replay_checks": result,
            "passed": not failures, "failed_stages": sorted({x["stage"] for x in failures})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transform", type=Path)
    parser.add_argument("--coord", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.transform, args.coord)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
        fp.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "replay_checks"}))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
