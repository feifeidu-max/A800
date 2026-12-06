"""Compare historical ScanNet200 1/5-shot anchor coverage by scene and class.

Read-only on a800. This analyzes manifest counts, never pointwise matches.
"""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path("/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4")
GROUPS = tuple(f"regis{i}" for i in range(1, 6))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_manifest(path):
    require(ROOT.resolve() in path.resolve(strict=True).parents, f"bank outside the archived cache: {path}")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    require(manifest["split"] == "train" and manifest["scene_root"] == "/datasets/public/ScanNet200/train"
            and manifest["target_mode"] == "f2_anchor", f"wrong bank type: {path}")
    return path, manifest, digest(raw)


def scene_index(bank):
    rows = bank["scenes"]
    result = {row["scene"]: row for row in rows}
    require(len(result) == len(rows) == bank["n_scenes"] == 1201, "invalid scene inventory")
    require(sum(row["n_points"] for row in rows) == bank["total_points"], "scene sizes do not reconcile")
    return result


def measure(bank, scenes):
    meta = bank["class_space"]
    allowed = set(range(57)) - set(meta["base_ids_gfs57_interleaved"])
    require(meta["class_counts_space"] == "gfs57_interleaved" and len(allowed) == 45, "wrong ID space")
    coverage, covered_scenes, total = set(), set(), 0
    for scene, row in scenes.items():
        counts = {int(k): v for k, v in row["class_counts"].items()}
        require(set(counts) <= allowed and all(type(v) is int and v >= 0 for v in counts.values()),
                f"invalid novel-class counts: {scene}")
        n = sum(counts.values())
        require(n == row["accepted_points"] and 0 <= n <= row["n_points"], f"bad accepted count: {scene}")
        total += n
        if n:
            covered_scenes.add(scene)
        coverage.update((scene, k) for k, v in counts.items() if v)
    require(total == bank["anchor_points"] and total > 0, "anchor count does not reconcile")
    return {"anchor_points": total, "n_scenes_with_anchors": len(covered_scenes),
            "n_classes_with_anchors": len({k for _, k in coverage}),
            "n_scene_class_pairs": len(coverage)}, coverage


def compare(expected):
    rows = []
    for group in GROUPS:
        receipt = expected[group]
        stem = f"f2_anchor_isb_{group}"
        _, final5, sha5 = read_manifest(ROOT / (stem + "_v2c") / "manifest.json")
        require(sha5 == receipt["final5"], f"5-shot frozen manifest mismatch: {group}")
        path_parent5 = Path(final5["parent_manifest"])
        allowed_parents = {ROOT / name / "manifest.json" for name in (stem, stem + "_v2")}
        require(path_parent5 in allowed_parents, f"unexpected 5-shot manifest parent: {group}")
        _, parent5, sha_parent5 = read_manifest(path_parent5)
        _, bank1, sha1 = read_manifest(ROOT / (stem + "_v2c_k1calib") / "manifest.json")
        require(final5["calibration_sha256"] == receipt["cal5"]
                and parent5["calibration_sha256"] == receipt["cal5"]
                and bank1["calibration_sha256"] == receipt["cal1"], f"frozen calibration mismatch: {group}")
        for field in ("scene_set_sha256", "class_space", "parameters", "total_points"):
            require(final5[field] == parent5[field] == bank1[field], f"unmatched {field}: {group}")
        s1, s5, final_s5 = map(scene_index, (bank1, parent5, final5))
        require(s1.keys() == s5.keys() == final_s5.keys(), f"unaligned scene names: {group}")
        for scene in s5:
            old, new = s5[scene], final_s5[scene]
            require(old["anchor_sha256"] == new["anchor_sha256"]
                    and s1[scene]["n_points"] == old["n_points"] == new["n_points"],
                    f"scene size or 5-shot parent hashes changed: {group}/{scene}")
        require(parent5["anchor_points"] == final5["anchor_points"], f"different 5-shot anchor total: {group}")
        a, q1 = measure(bank1, s1)
        b, q5 = measure(parent5, s5)
        n_both, n_either = len(q1 & q5), len(q1 | q5)
        rows.append({"dataset": "ScanNet200", "registration": group, "matched_scene_records": len(s1),
                     "cache_point_count": final5["total_points"],
                     **{f"shot1_{k}": v for k, v in a.items()}, **{f"shot5_{k}": v for k, v in b.items()},
                     "n_common_scene_class_pairs": n_both, "n_only_1shot_scene_class_pairs": len(q1 - q5),
                     "n_only_5shot_scene_class_pairs": len(q5 - q1),
                     "scene_class_pair_jaccard_pct": 100 * n_both / n_either,
                     "shot1_manifest_current_sha256": sha1, "shot1_frozen_calibration_sha256": receipt["cal1"],
                     "shot5_manifest_frozen_sha256": sha5, "shot5_parent_manifest_sha256": sha_parent5,
                     "shot5_frozen_calibration_sha256": receipt["cal5"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_root", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote is not None:
        print(json.dumps(compare(json.loads(base64.b64decode(args.remote)))))
        return
    if args.frozen_root is None or args.output is None:
        parser.error("frozen_root and output are required")
    if args.output.exists():
        parser.error("refusing to overwrite a previous analysis")
    bundle = args.frozen_root / "repro_artifacts_partial"
    counts = json.loads((args.frozen_root / "frozen_v2c_recalculation/frozen_v2c_all5.json").read_bytes())
    receipts = {g: {"final5": counts["folds"][g]["manifest"]["sha256"],
                    "cal1": digest((bundle / "calibration_v2_k1fix" / (g + ".json")).read_bytes()),
                    "cal5": digest((bundle / "calibration_v2" / (g + ".json")).read_bytes())} for g in GROUPS}
    encoded = base64.b64encode(json.dumps(receipts).encode()).decode("ascii")
    remote = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "a800",
                             "python3 -I -B - --remote " + encoded], input=Path(__file__).read_bytes(),
                            capture_output=True, timeout=70)
    if remote.returncode:
        raise RuntimeError(remote.stderr.decode("utf-8", errors="replace"))
    rows = json.loads(remote.stdout)
    require([row["registration"] for row in rows] == list(GROUPS), "unexpected group set in result")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["registration"], "1/5-shot anchors", row["shot1_anchor_points"], row["shot5_anchor_points"],
              "scene/class pairs", row["shot1_n_scene_class_pairs"], row["shot5_n_scene_class_pairs"],
              "Jaccard (%)", round(row["scene_class_pair_jaccard_pct"], 2))


if __name__ == "__main__":
    main()
