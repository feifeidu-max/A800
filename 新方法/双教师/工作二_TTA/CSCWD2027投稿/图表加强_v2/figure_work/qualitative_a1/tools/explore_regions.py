#!/usr/bin/env python3
"""Find spatially connected post-hoc qualitative candidates, using raw points."""
import io
import json
import os
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import numpy as np
from scipy import ndimage

OUT = Path(sys.argv[1]).resolve()
DATA = Path("/chencen005/server_management/datasets/public")
CANDIDATES = [
    ("scpp", "1ada7a0617", "blinds"),
    ("scpp", "21d970d8de", "blinds"),
    ("scpp", "21d970d8de", "whiteboard"),
    ("scpp", "3864514494", "sink"),
    ("scpp", "3db0a1c8f3", "doorframe"),
    ("scpp", "3db0a1c8f3", "sink"),
    ("sc200", "scene0575_02", "office chair"),
    ("sc200", "scene0653_00", "office chair"),
    ("sc200", "scene0435_00", "office chair"),
]


def confusion_names(pred, mask, names):
    counts = np.bincount(pred[mask], minlength=len(names))
    return [{"name": names[i], "class_id": int(i), "points": int(counts[i])}
            for i in np.argsort(counts)[::-1] if counts[i] > 0][:8]


def run():
    stats = {d: json.loads((OUT / (d + "_all_scene_statistics.json")).read_text()) for d in ("scpp", "sc200")}
    cache = {}
    results = []
    for dataset, scene, target_name in CANDIDATES:
        st = stats[dataset]
        names, rawids = st["classes"], st["raw_class_ids"]
        c = names.index(target_name)
        k = (dataset, scene)
        if k not in cache:
            root = DATA / ("ScanNetpp" if dataset == "scpp" else "ScanNet200") / "val" / scene
            with np.load(Path(st["query_run"]) / "predictions" / (scene + ".npz"), allow_pickle=False) as z:
                p = z["pred"]
            raw = np.load(root / ("segment.npy" if dataset == "scpp" else "segment200.npy"), allow_pickle=False)
            raw = raw[:, 0] if raw.ndim == 2 else raw
            lookup = np.full(max(rawids) + 1, -1, dtype=np.int16)
            lookup[rawids] = np.arange(len(names))
            y = np.full(len(raw), -1, dtype=np.int16)
            validraw = (raw >= 0) & (raw < len(lookup))
            y[validraw] = lookup[raw[validraw]]
            xyz = np.load(root / "coord.npy", allow_pickle=False)
            cache[k] = (xyz, y, p)
        xyz, y, p = cache[k]
        fixed = (y == c) & (p[0] != c) & (p[2] == c)
        fcoords = xyz[fixed]
        if len(fcoords) < 100:
            continue
        voxel = 0.12
        lo = fcoords.min(axis=0) - voxel
        grid = np.floor((fcoords - lo) / voxel).astype(np.int32)
        shape = tuple((grid.max(axis=0) + 3).tolist())
        occupancy = np.zeros(shape, dtype=bool)
        occupancy[tuple(grid.T)] = True
        grown = ndimage.binary_dilation(occupancy, structure=np.ones((3, 3, 3), dtype=bool))
        components, _ = ndimage.label(grown, structure=np.ones((3, 3, 3), dtype=bool))
        point_components = components[tuple(grid.T)]
        counts = np.bincount(point_components)
        for component in np.argsort(counts[1:])[::-1][:3] + 1:
            nfixed = int(counts[component])
            if nfixed < 200:
                continue
            pts = fcoords[point_components == component]
            extent_lo = np.quantile(pts, 0.01, axis=0)
            extent_hi = np.quantile(pts, 0.99, axis=0)
            margin = np.array([0.7, 0.7, 0.55])
            boxlo, boxhi = extent_lo - margin, extent_hi + margin
            inside = np.all((xyz >= boxlo) & (xyz <= boxhi), axis=1)
            target = inside & (y == c)
            valid = inside & (y >= 0)
            source_correct = valid & (p[0] == y)
            raw_correct = valid & (p[2] == y)
            result = {
                "dataset": dataset, "scene": scene, "target": target_name, "target_id": c,
                "component_fixed_points": nfixed, "voxel_m": voxel,
                "component_bounds_1_99_m": [extent_lo.tolist(), extent_hi.tolist()],
                "roi_bounds_m": [boxlo.tolist(), boxhi.tolist()],
                "roi_raw_points": int(inside.sum()), "roi_valid_points": int(valid.sum()),
                "roi_fixed_all_classes": int((valid & ~source_correct & raw_correct).sum()),
                "roi_introduced_all_classes": int((source_correct & ~raw_correct).sum()),
                "target_points": int(target.sum()), "target_source_correct": int((target & (p[0] == c)).sum()),
                "target_raw_correct": int((target & (p[2] == c)).sum()),
                "target_fixed": int((target & (p[0] != c) & (p[2] == c)).sum()),
                "target_introduced": int((target & (p[0] == c) & (p[2] != c)).sum()),
                "source_confusion_for_target": confusion_names(p[0], target, names),
                "raw_confusion_for_target": confusion_names(p[2], target, names),
            }
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    (OUT / "candidate_regions.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
