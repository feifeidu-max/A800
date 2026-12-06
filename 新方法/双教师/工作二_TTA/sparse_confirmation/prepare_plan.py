#!/usr/bin/env python3
"""Select confirmation rooms using official names and geometry only."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D")
BANK = ROOT / "dual_teacher_v4/work2_selective_20261106/runs/bank/manifest.json"
BANK_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
SELECTION_SHA = "fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a"
INDEX = ROOT / "pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt"
INDEX_SHA = "b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha(BANK) != BANK_SHA or sha(INDEX) != INDEX_SHA or sha(args.selection_plan) != SELECTION_SHA:
        raise ValueError("fixed bank/index/selection identities changed")
    bank = json.loads(BANK.read_text(encoding="utf-8"))
    old = json.loads(args.selection_plan.read_text(encoding="utf-8"))
    support = sorted(set(bank["physical_scene_by_scene"].values()))
    locked = sorted(old["excluded_locked_rooms"])
    selection = sorted(row["physical_room"] for row in old["scenes"])
    if len(support) != 191 or len(locked) != 7 or len(set(selection)) != 12:
        raise ValueError("fixed exclusion inventory")
    names = INDEX.read_text(encoding="utf-8").splitlines()
    if len(names) != 312 or len(set(names)) != 312 or any(not re.fullmatch(r"scene\d{4}_\d{2}", name) for name in names):
        raise ValueError("official validation inventory")
    excluded = set(support + locked + selection)
    seen, selected = set(), []
    for scene in sorted(names):
        room = scene[:9]
        if room in excluded or room in seen:
            continue
        folder = Path("/datasets/public/ScanNet200/val") / scene
        geometry = {key: dict(path=str(folder / (key + ".npy")), sha256=sha(folder / (key + ".npy")))
                    for key in ("coord", "color", "normal")}
        selected.append(dict(scene=scene, physical_room=room, geometry=geometry))
        seen.add(room)
        if len(selected) == 24:
            break
    if len(selected) != 24:
        raise ValueError("not enough disjoint confirmation rooms")
    plan = dict(schema_version=1, partition="validation_development", confirmation_role="disjoint_from_selection",
                split="val", source_seed=20261106, num_classes=57, num_base=12, data_root="/datasets/public/ScanNet200",
                official_index_path=str(INDEX), official_index_sha256=INDEX_SHA, official_scene_count=312,
                selection_plan_sha256=SELECTION_SHA, selection_rule="sorted official names; first 24 unique physical rooms excluding support, locked and 12 selection rooms",
                bank_manifest_sha256=BANK_SHA, excluded_support_room_count=191, excluded_support_rooms=support,
                excluded_locked_rooms=locked, excluded_selection_rooms=selection, scenes=selected, labels_read=False,
                selection_used_labels=False, selection_used_predictions=False, historical_validation_exposure=True)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    path = args.out_dir / "scene_plan.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(plan_sha256=sha(path), scenes=[row["scene"] for row in selected], labels_read=False)))


if __name__ == "__main__":
    main()
