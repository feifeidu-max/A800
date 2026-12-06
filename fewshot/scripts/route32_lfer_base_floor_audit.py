#!/usr/bin/env python3
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tmp" / "route32_current"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K5_CURRENT = ROOT / "tmp" / "route25_current" / "feature_only_router_v2_final_table.csv"
K5_POOL = ROOT / "tmp" / "route25_current" / "router_action_value_counterfactual_all_actions.csv"
K1_CURRENT = ROOT / "tmp" / "route26_current" / "route26_p4_final_ulfr_replay.csv"
K1_REFERENCE = ROOT / "tmp" / "route23_current" / "route21_p6_final_per_split.csv"

PAPER = {
    1: {
        "scannet200": {"mIoU": 0.3745, "Base": 0.6848, "Novel": 0.2918, "HM": 0.4092},
        "scannetpp": {"mIoU": 0.3621, "Base": 0.6139, "Novel": 0.1942, "HM": 0.2947},
    },
    5: {
        "scannet200": {"mIoU": 0.3923, "Base": 0.6757, "Novel": 0.3167, "HM": 0.4312},
        "scannetpp": {"mIoU": 0.3702, "Base": 0.6005, "Novel": 0.2166, "HM": 0.3182},
    },
}


@dataclass(frozen=True)
class K5Action:
    shot: int
    dataset: str
    split: str
    method: str
    family: str
    mIoU: float
    Base: float
    Novel: float
    HM: float


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def load_k5_pool() -> dict[tuple[str, str, str], K5Action]:
    pool: dict[tuple[str, str, str], K5Action] = {}
    for raw in read_csv(K5_POOL):
        action = K5Action(
            shot=5,
            dataset=raw["dataset"],
            split=raw["split"],
            method=raw["method"],
            family=raw["family"],
            mIoU=float(raw["mIoU"]),
            Base=float(raw["Base"]),
            Novel=float(raw["Novel"]),
            HM=float(raw["HM"]),
        )
        pool[(action.dataset, action.split, action.method)] = action
    return pool


def k5_base_floor_action(raw: dict[str, str], pool: dict[tuple[str, str, str], K5Action]) -> tuple[K5Action, str]:
    current = pool[(raw["dataset"], raw["split"], raw["selected_method"])]
    selected_method = raw["selected_method"]
    aggressive = selected_method.startswith("BudgetCW") or selected_method.startswith("CW_")
    weak_support = float(raw["support_margin_mean"]) < 1.9
    base_pressure = float(raw["base_win_ratio"]) > 0.70
    fallback = pool.get((raw["dataset"], raw["split"], "v3U"))
    if aggressive and weak_support and base_pressure and fallback is not None:
        return fallback, "base_floor_to_v3U"
    return current, "unchanged"


def build_k5_rows() -> list[dict[str, object]]:
    pool = load_k5_pool()
    rows: list[dict[str, object]] = []
    for raw in read_csv(K5_CURRENT):
        current = pool[(raw["dataset"], raw["split"], raw["selected_method"])]
        base_floor, reason = k5_base_floor_action(raw, pool)
        for policy, action in (("current_lfer", current), ("base_floor_lfer", base_floor)):
            rows.append(
                {
                    "policy": policy,
                    "shot": 5,
                    "dataset": action.dataset,
                    "split": action.split,
                    "method": action.method,
                    "family": action.family,
                    "changed_vs_current": policy == "base_floor_lfer" and action.method != current.method,
                    "change_reason": reason if policy == "base_floor_lfer" and action.method != current.method else "",
                    "mIoU": action.mIoU,
                    "Base": action.Base,
                    "Novel": action.Novel,
                    "HM": action.HM,
                    "support_margin_mean": raw["support_margin_mean"],
                    "base_win_ratio": raw["base_win_ratio"],
                }
            )
    return rows


def build_k1_rows() -> list[dict[str, object]]:
    # For 1-shot, the final ULFR replay contains HM for all selected actions, while
    # the prior reference router keeps Base/Novel/HM. We retain all available fields
    # and explicitly mark mIoU as unavailable instead of silently fabricating it.
    reference_by_key = {
        (raw["dataset"], raw["split"], raw["selected_method"]): raw
        for raw in read_csv(K1_REFERENCE)
        if raw.get("shot") == "1"
    }
    rows: list[dict[str, object]] = []
    for raw in read_csv(K1_CURRENT):
        if raw.get("shot") != "1":
            continue
        ref = reference_by_key.get((raw["dataset"], raw["split"], raw["selected_method"]))
        rows.append(
            {
                "policy": "base_floor_lfer",
                "shot": 1,
                "dataset": raw["dataset"],
                "split": raw["split"],
                "method": raw["selected_method"],
                "family": raw["selected_family"],
                "changed_vs_current": False,
                "change_reason": "k1_not_in_base_floor_trigger_domain",
                "mIoU": "",
                "Base": parse_float(raw.get("Base")) if parse_float(raw.get("Base")) is not None else parse_float(ref.get("Base") if ref else None),
                "Novel": parse_float(raw.get("Novel")) if parse_float(raw.get("Novel")) is not None else parse_float(ref.get("Novel") if ref else None),
                "HM": float(raw["HM"]),
                "support_margin_mean": "",
                "base_win_ratio": "",
            }
        )
    return rows


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["policy"]), int(row["shot"]), str(row["dataset"]))].append(row)

    summaries: list[dict[str, object]] = []
    for (policy, shot, dataset), items in sorted(groups.items()):
        summary: dict[str, object] = {"policy": policy, "shot": shot, "dataset": dataset, "n": len(items)}
        all_positive_fields: list[bool] = []
        for metric in ("mIoU", "Base", "Novel", "HM"):
            values = [float(item[metric]) for item in items if item.get(metric) not in ("", None)]
            if not values:
                summary[metric] = ""
                summary[f"delta_{metric}_vs_paper"] = ""
                summary[f"{metric}_positive_vs_paper"] = ""
                continue
            value = sum(values) / len(values)
            delta = value - PAPER[shot][dataset][metric]
            summary[metric] = value
            summary[f"delta_{metric}_vs_paper"] = delta
            positive = delta > 0
            summary[f"{metric}_positive_vs_paper"] = positive
            all_positive_fields.append(positive)
        summary["all_available_metrics_positive"] = bool(all_positive_fields) and all(all_positive_fields)
        summary["changed_splits"] = sum(1 for item in items if str(item.get("changed_vs_current")).lower() == "true" or item.get("changed_vs_current") is True)
        summaries.append(summary)
    return summaries


def main() -> int:
    k5_rows = build_k5_rows()
    k1_rows = build_k1_rows()
    rows = k1_rows + k5_rows

    per_split_fields = [
        "policy",
        "shot",
        "dataset",
        "split",
        "method",
        "family",
        "changed_vs_current",
        "change_reason",
        "mIoU",
        "Base",
        "Novel",
        "HM",
        "support_margin_mean",
        "base_win_ratio",
    ]
    summary_fields = [
        "policy",
        "shot",
        "dataset",
        "n",
        "mIoU",
        "Base",
        "Novel",
        "HM",
        "delta_mIoU_vs_paper",
        "delta_Base_vs_paper",
        "delta_Novel_vs_paper",
        "delta_HM_vs_paper",
        "mIoU_positive_vs_paper",
        "Base_positive_vs_paper",
        "Novel_positive_vs_paper",
        "HM_positive_vs_paper",
        "all_available_metrics_positive",
        "changed_splits",
    ]
    write_csv(OUT_DIR / "route32_base_floor_per_split.csv", rows, per_split_fields)
    summaries = summarize(rows)
    write_csv(OUT_DIR / "route32_base_floor_summary.csv", summaries, summary_fields)

    print("route32_base_floor_summary")
    for row in summaries:
        print(
            f"{row['policy']} k{row['shot']} {row['dataset']}: "
            f"mIoU={row['mIoU']} Base={row['Base']} Novel={row['Novel']} HM={row['HM']} | "
            f"deltas=({row['delta_mIoU_vs_paper']},{row['delta_Base_vs_paper']},"
            f"{row['delta_Novel_vs_paper']},{row['delta_HM_vs_paper']}) | "
            f"all_available_positive={row['all_available_metrics_positive']} changed={row['changed_splits']}"
        )
    print(f"wrote {OUT_DIR / 'route32_base_floor_per_split.csv'}")
    print(f"wrote {OUT_DIR / 'route32_base_floor_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
