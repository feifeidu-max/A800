"""Read-only audit of the 1/5/10-shot registration metadata on A800.

    python -I -B audit_e3_registrations.py --out NEW.json
    python -I -B audit_e3_registrations.py --inventory sc200 --registration 1 --source-sha256 SHA

The default reports aggregate counts and hashes; the opt-in, hash-pinned
inventory prints the exact future training allocation to stdout. Nothing is
written on A800 and no item named by the registration files is opened.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
from typing import NamedTuple

ROOT = Path("/chencen005/server_management/datasets/public")
DATASETS = {
    "sc200": ("ScanNet200", "train", r"scene[0-9]{4}_[0-9]{2}",
              (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
               5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31, 42, 81, 25,
               36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65)),
    "scpp": ("ScanNetpp", "train_grid1mm_chunk6x6_stride3x3", r"[0-9a-fA-F]{10}_[0-9]+",
             (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7,
              27, 61, 28, 18, 37, 24, 38, 76)),
}
NUM_BASE = 12
PREFIXES = (1, 2, 3, 5, 10)
REGISTRATIONS = (1, 2, 3, 4, 5)
SCHEMA = "HCIS_FedFold3D_E3_registration_audit_v1"
MAX_TABLE = 64 * 1024


class Entry(NamedTuple):
    source_line: int
    raw_class: int
    native_class: int
    class_rank: int
    train_relative_item: str
    naming_derived_room: str


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def safe_read_txt(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        st = os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= MAX_TABLE, "unbounded registration file")
        blob = stream.read(MAX_TABLE + 1)
        stream.seek(0)
        require(len(blob) == st.st_size and blob == stream.read(MAX_TABLE + 1), "registration changed while reading")
    return blob


def parse(blob, ds, shots):
    _, split, item_re, raw_ids = DATASETS[ds]
    raw_to_class = {r: c for c, r in enumerate(raw_ids) if c >= NUM_BASE}
    ranks = Counter()
    entries, seen = [], set()
    for n, line in enumerate(blob.decode("ascii").splitlines(), 1):
        parts = line.split("\t")
        require(len(parts) == 2 and re.fullmatch(r"[0-9]+", parts[0]), f"malformed metadata line {n}")
        raw = int(parts[0])
        require(raw in raw_to_class, f"unexpected non-novel raw class on line {n}")
        rel = parts[1]
        require(re.fullmatch(re.escape(split) + "/" + item_re, rel), f"unexpected non-training item on line {n}")
        require((raw, rel) not in seen, f"duplicate class-item on line {n}")
        seen.add((raw, rel))
        ranks[raw] += 1
        item = rel.split("/", 1)[1]
        room = item[:9] if ds == "sc200" else item.split("_", 1)[0].lower()
        entries.append(Entry(n, raw, raw_to_class[raw], ranks[raw], rel, room))
    require(set(ranks) == set(raw_to_class) and set(ranks.values()) == {shots}, "wrong class coverage or shots per class")
    return tuple(entries)


def read_registration(ds, shots, reg):
    require(ds in DATASETS and shots in (1, 5, 10) and reg in REGISTRATIONS, "not an allowlisted registration")
    directory = ROOT / DATASETS[ds][0]
    name = f"{ds}_regis_{shots}_{10 * reg}.txt"
    path = directory / name
    require(path.resolve(strict=True) == path, "registration path leaves its literal allowlisted location")
    blob = safe_read_txt(path)
    return {"file": str(path), "sha256": sha(blob), "bytes": len(blob)}, parse(blob, ds, shots)


def pairs(entries):
    return {(e.raw_class, e.train_relative_item) for e in entries}


def room_pairs(entries):
    return {(e.raw_class, e.naming_derived_room) for e in entries}


def item_keys(entries, attribute):
    return {getattr(e, attribute) for e in entries}


def full_index(entries):
    """Fixed column order for the canonical allocation hash."""
    return [list(e) for e in entries]


def by_item(entries):
    allocation = defaultdict(list)
    for e in entries:
        allocation[e.train_relative_item].append(e.native_class)
    return dict(allocation)


def overview(entries):
    room_count = Counter(raw for raw, _ in room_pairs(entries))
    return {"class_item_keys": len(entries), "unique_training_items": len(item_keys(entries, "train_relative_item")),
            "naming_derived_physical_rooms": len(item_keys(entries, "naming_derived_room")),
            "class_room_keys": len(room_pairs(entries)), "registered_novel_classes": len(room_count),
            "min_max_distinct_rooms_per_novel_class": [min(room_count.values()), max(room_count.values())]}


def compare(small, large):
    a, b = pairs(small), pairs(large)
    ap, bp = room_pairs(small), room_pairs(large)
    count = Counter(e.raw_class for e in small)
    prefix = tuple(e for e in large if e.class_rank <= count[e.raw_class])

    def within_class_order(entries):
        seq = defaultdict(list)
        for e in entries:
            seq[e.raw_class].append(e.train_relative_item)
        return seq

    return {"smaller_keys": len(a), "larger_keys": len(b), "intersection": len(a & b),
            "smaller_only": len(a - b), "larger_only": len(b - a), "smaller_is_subset": a <= b,
            "same_original_sequence_as_larger_per_class_prefix": within_class_order(small) == within_class_order(prefix),
            "smaller_only_at_class_room_level": len(ap - bp)}


def ordered_prefix_plan(ds, reg, full, source_identity, detailed=False):
    """Inventory is a metadata allocation, not a new official table or an extraction."""
    previous = ()
    stages = []
    full_pairs = pairs(full)
    for t in PREFIXES:
        now = tuple(e for e in full if e.class_rank <= t)
        delta = tuple(e for e in now if e.class_rank > (stages[-1]["shots_per_novel_class"] if stages else 0))
        a, b, d = pairs(previous), pairs(now), pairs(delta)
        require(a < b <= full_pairs and d == b - a, "not an exact incremental subset")
        require(set(Counter(e.raw_class for e in now).values()) == {t}, "prefix changed source class order/count")
        prev_items, prev_rooms = (item_keys(previous, key) for key in ("train_relative_item", "naming_derived_room"))
        meta = {"shots_per_novel_class": t, **overview(now),
                "added_class_item_keys": len(d),
                "new_training_items": len(item_keys(now, "train_relative_item") - prev_items),
                "previous_items_receiving_additional_novel_classes": len(item_keys(delta, "train_relative_item") & prev_items),
                "new_naming_derived_physical_rooms": len(item_keys(now, "naming_derived_room") - prev_rooms),
                "inventory_sha256": sha(canonical(full_index(now))), "delta_sha256": sha(canonical(full_index(delta)))}
        if detailed:
            meta.update(inventory=full_index(now), delta_inventory=full_index(delta),
                        allowlist_by_training_item=by_item(now), delta_allowlist_by_training_item=by_item(delta))
        stages.append(meta)
        previous = now
    require(previous == full, "10-shot prefix no longer reproduces the source sequence")
    return {"protocol": "ordered_per_class_prefixes_of_single_exact_10shot_source_v1", "dataset_key": ds,
            "registration": reg, "source_10shot": source_identity, "support_role": "novel_train_metadata_only",
            "base_classes_in_table": 0, "base_classes_require_separate_fixed_authorized_support": NUM_BASE,
            "inventory_row_columns": list(Entry._fields),
            "inventory_hash_encoding": "ASCII compact JSON array of rows in original source line order, no trailing LF",
            "room_count_is_not_shot_count": True, "guarantees": ["strict nested class-item keys", "original within-class order"],
            "deferred_checks": ["physical item payloads not opened", "point-label coverage and realized rooms not verified",
                                "extractor/frozen-model and support/query isolation need a separate authorized execution"],
            "stages": stages}


def all_audit():
    result = {}
    for ds in DATASETS:
        rows = []
        for reg in REGISTRATIONS:
            i1, a1 = read_registration(ds, 1, reg)
            i5, a5 = read_registration(ds, 5, reg)
            i10, a10 = read_registration(ds, 10, reg)
            rows.append({"registration": reg, "filename_suffix": 10 * reg,
                         "official_tables": {str(k): {**i, **overview(a)} for k, i, a in
                                             ((1, i1, a1), (5, i5, a5), (10, i10, a10))},
                         "official_relationships": {"1_in_5": compare(a1, a5), "1_in_10": compare(a1, a10),
                                                    "5_in_10": compare(a5, a10)},
                         "proposed_prefixes": ordered_prefix_plan(ds, reg, a10, i10)})
        result[ds] = rows
    return {"schema": SCHEMA, "boundary": {"only_allowlisted_registration_txt_contents_opened": True,
                                            "no_point_data_labels_or_query_GT_read": True, "no_fit_or_extraction": True,
                                            "aggregate_only_no_item_identifiers": True},
            "official_comparison_key": "(raw class, train-relative scene/chunk item)",
            "physical_room_derivation": {"sc200": "sceneXXXX before scan suffix", "scpp": "ten-hex parent before chunk suffix"},
            "datasets": result}


def run_readonly(ns):
    require(os.name == "posix" and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "expected isolated A800 CPU invocation")
    if ns.inventory is not None:
        ident, entries = read_registration(ns.inventory, 10, ns.registration)
        require(ident["sha256"] == ns.source_sha256, "source 10-shot digest differs from the approved audit")
        result = ordered_prefix_plan(ns.inventory, ns.registration, entries, ident, detailed=True)
    else:
        result = all_audit()
    sys.stdout.buffer.write(canonical(result) + b"\n")


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode, "Use python -I -B")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inventory", choices=tuple(DATASETS))
    cli.add_argument("--registration", type=int, choices=REGISTRATIONS)
    cli.add_argument("--source-sha256")
    cli.add_argument("--out", type=Path, help="new workstation aggregate evidence JSON; never overwrite")
    cli.add_argument("--on-a800", action="store_true", help=argparse.SUPPRESS)
    ns = cli.parse_args()
    if ns.inventory:
        require(ns.registration is not None and re.fullmatch(r"[a-f0-9]{64}", ns.source_sha256 or "") and ns.out is None,
                "inventory requires a registration and the audited source SHA; stdout only")
    else:
        require(ns.registration is None and ns.source_sha256 is None, "pin options apply to a single inventory only")
    if ns.on_a800:
        require(ns.out is None, "remote filesystem is read-only")
        run_readonly(ns)
        return
    if ns.out is not None:
        require(ns.out.suffix == ".json" and not ns.out.exists(), "output must be a new JSON")
    source = Path(__file__).read_bytes()
    remote_args = ["env", "CUDA_VISIBLE_DEVICES=", "python", "-I", "-B", "-", "--on-a800"]
    if ns.inventory:
        remote_args += ["--inventory", ns.inventory, "--registration", str(ns.registration), "--source-sha256", ns.source_sha256]
    remote = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "a800", shlex.join(remote_args)],
                            input=source, stdout=subprocess.PIPE, check=True, timeout=90).stdout
    require(len(remote) <= 2 * 1024**2, "oversized audit response")
    result = json.loads(remote)
    result["audit_script_sha256"] = sha(source)
    output = json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    if ns.out is None:
        sys.stdout.write(output)
    else:
        with ns.out.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(output)
        print(f"{ns.out}: {sum(len(rows) for rows in result['datasets'].values())} registration pairs audited")


if __name__ == "__main__":
    main()
