"""Audit candidate anchor coverage and reweighting in the frozen ScanNet200 5-shot banks."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


GROUPS = tuple(f"regis{i}" for i in range(1, 6))
NOVEL_IDS = tuple(range(12, 57))
MEASURES = {"count_only": "count", "confidence_only": "sum_wconf",
            "class_weight_only": "sum_wclass", "combined": "sum_product"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def concentrations(values):
    require(all(math.isfinite(x) and x >= 0 for x in values), "invalid class mass")
    total = math.fsum(values)
    require(total > 0, "empty anchor mass")
    shares = [x / total for x in values]
    return 1 / math.fsum(s * s for s in shares), 100 * math.fsum(sorted(shares, reverse=True)[:5])


def summarize(artifact):
    banks = artifact["folds"]
    require(set(banks) == set(GROUPS), "five original support groups are required")
    counts_by_id = {class_id: {} for class_id in NOVEL_IDS}
    names = {}
    summaries = []
    for group in GROUPS:
        bank = banks[group]
        counts = bank["class_counts_bf"]
        stats = bank["integrity"]
        require(len(counts) == 57 and all(type(x) is int and x >= 0 for x in counts) and not any(counts[:12]),
                f"invalid base-first class counts in {group}")
        require(stats["anchor_points_manifest_matches"] is True and stats["total_points_manifest_matches"] is True
                and sum(counts) == stats["n_anchor"] <= stats["n_points_scanned"], f"manifest accounting: {group}")
        records = {record["bf"]: record for record in bank["per_class"]}
        require(len(records) == len(bank["per_class"]) and set(records) == {k for k in NOVEL_IDS if counts[k]},
                f"per-class inventory mismatch: {group}")
        for k in NOVEL_IDS:
            counts_by_id[k][group] = counts[k]
            if k in records:
                item = records[k]
                require(item["kind"] == "novel" and item["count"] == counts[k], f"class identity/count: {group}/{k}")
                require(names.setdefault(k, item["name"]) == item["name"], f"class name drift: {group}/{k}")
        row = {"dataset": "ScanNet200", "shots": 5, "support_group": group,
               "n_cache_points": stats["n_points_scanned"], "n_candidate_anchors": stats["n_anchor"],
               "candidate_coverage_pct": 100 * stats["n_anchor"] / stats["n_points_scanned"],
               "n_novel_classes_with_candidates": len(records), "bank_manifest_sha256": bank["manifest"]["sha256"]}
        for mode, field in MEASURES.items():
            values = [records[k][field] if k in records else 0 for k in NOVEL_IDS]
            if mode != "count_only":
                require(math.isclose(math.fsum(values), bank["weights_raw"][field], rel_tol=1e-9),
                        f"inconsistent aggregate {field}: {group}")
            eff, share5 = concentrations(values)
            row[f"effective_classes_{mode}"] = eff
            row[f"top5_share_pct_{mode}"] = share5
        row["effective_classes_delta_combined_minus_count"] = (
            row["effective_classes_combined"] - row["effective_classes_count_only"])
        summaries.append(row)
    coverage = [{"base_first_class_id": k, "archived_class_name_if_observed": names.get(k, ""),
                 "n_groups_with_candidate_anchors": sum(n > 0 for n in counts_by_id[k].values()),
                 **{f"count_{g}": counts_by_id[k][g] for g in GROUPS}} for k in NOVEL_IDS]
    return summaries, coverage


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    summaries, coverage = summarize(json.loads(raw))
    sha = hashlib.sha256(raw).hexdigest()
    for row in summaries + coverage:
        row["source_sha256"] = sha
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_rows(args.output_dir / "candidate_weight_concentration.csv", summaries)
    write_rows(args.output_dir / "class_coverage_across_support_sets.csv", coverage)
    print(f"Verified {len(summaries)} banks, {len(coverage)} base-first novel classes. Source SHA-256: {sha}")


if __name__ == "__main__":
    main()
