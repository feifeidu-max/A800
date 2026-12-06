"""Freeze D12/C24 development and confirmation scene lists without any labels.

Rule (fixed in the 2026-11-11 plan):
    key = sha256("work2-anchor-plan-20261111-v1|" + dataset + "|" + original_scene_id)
Order by (key, scene_id). For ScanNet200, whole physical parents (sceneXXXX) are
kept together so D12 and C24 never share a room.

Writes JSON only. Reads the source ledger for the scene inventory and verifies
its SHA against the manifest; never touches labels.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
SALT = "work2-anchor-plan-20261111-v1"


def key(dataset, scene):
    return hashlib.sha256(f"{SALT}|{dataset}|{scene}".encode()).hexdigest()


def main(out_path):
    manifest = json.loads((ROOT / "plans_v1/manifest.json").read_text())
    ledger_path = ROOT / "plans_v1/source_ledger.json"
    data = ledger_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest["ledger_sha256"]:
        raise SystemExit("ledger SHA mismatch: %s" % digest)
    ledger = json.loads(data)

    result = {"salt": SALT, "ledger_sha256": digest, "datasets": {}}

    # ScanNet200: 5-shot and 1-shot share the same 312 validation scans.
    scenes = ledger["entries"]["sc200_k5_r1"]["query_scenes"]
    parents = {}
    for scene in scenes:
        if not re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", scene):
            raise SystemExit("unexpected ScanNet200 scene id: %s" % scene)
        parents.setdefault(scene[:9], []).append(scene)
    groups = sorted(parents, key=lambda g: (key("sc200", g), g))
    d12, used, count = [], [], 0
    for g in groups:
        members = sorted(parents[g])
        d12.extend(members)
        used.append(g)
        count += len(members)
        if count >= 12:
            break
    rest, c24, count = [g for g in groups if g not in used], [], 0
    for g in rest:
        members = sorted(parents[g])
        c24.extend(members)
        count += len(members)
        if count >= 24:
            break
    overlap = set(d12) & set(c24)
    if overlap:
        raise SystemExit("D12/C24 overlap for sc200: %s" % sorted(overlap))
    result["datasets"]["sc200"] = {
        "d12": d12, "c24": c24,
        "d12_parents": sorted({s[:9] for s in d12}),
        "c24_parents": sorted({s[:9] for s in c24}),
    }

    # ScanNet++: scenes are already parent-level ids.
    pp_scenes = ledger["entries"]["scpp_k5_r1"]["query_scenes"]
    ordered = sorted(pp_scenes, key=lambda s: (key("scpp", s), s))
    result["datasets"]["scpp"] = {
        "d12": ordered[:12], "c24": ordered[12:36],
        "d12_parents": ordered[:12], "c24_parents": ordered[12:36],
    }

    for name, entry in result["datasets"].items():
        if set(entry["d12"]) & set(entry["c24"]):
            raise SystemExit("overlap for %s" % name)

    Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    for name, entry in result["datasets"].items():
        print(name, "D12", len(entry["d12"]), "C24", len(entry["c24"]),
              "parents", len(entry["d12_parents"]), len(entry["c24_parents"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
