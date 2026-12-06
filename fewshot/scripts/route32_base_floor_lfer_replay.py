#!/usr/bin/env python3
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CURRENT_PATH = ROOT / "tmp" / "route25_current" / "feature_only_router_v2_final_table.csv"
POOL_PATH = ROOT / "tmp" / "route25_current" / "router_action_value_counterfactual_all_actions.csv"

PAPER = {
    "scannet200": {"mIoU": 0.3923, "Base": 0.6757, "Novel": 0.3167, "HM": 0.4312},
    "scannetpp": {"mIoU": 0.3702, "Base": 0.6005, "Novel": 0.2166, "HM": 0.3182},
}


@dataclass(frozen=True)
class Row:
    dataset: str
    split: str
    method: str
    family: str
    mIoU: float
    Base: float
    Novel: float
    HM: float
    mAcc: float | None = None
    allAcc: float | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.dataset, self.split, self.method)


def f(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def load_current() -> list[dict[str, str]]:
    with CURRENT_PATH.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_pool() -> dict[tuple[str, str, str], Row]:
    rows: dict[tuple[str, str, str], Row] = {}
    with POOL_PATH.open("r", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = Row(
                dataset=raw["dataset"],
                split=raw["split"],
                method=raw["method"],
                family=raw["family"],
                mIoU=float(raw["mIoU"]),
                Base=float(raw["Base"]),
                Novel=float(raw["Novel"]),
                HM=float(raw["HM"]),
                mAcc=f(raw.get("mAcc")),
                allAcc=f(raw.get("allAcc")),
            )
            rows[row.key] = row
    return rows


def pick_base_floor(row: dict[str, str], pool: dict[tuple[str, str, str], Row]) -> Row:
    current = pool[(row["dataset"], row["split"], row["selected_method"])]
    base_win_ratio = float(row["base_win_ratio"])
    support_margin_mean = float(row["support_margin_mean"])
    # Label-free calibration floor:
    # if an aggressive CW/BudgetCW action is selected under weak support margin but high
    # base-win pressure, fall back to the conservative retention candidate if present.
    aggressive_cw = row["selected_method"].startswith("BudgetCW") or row["selected_method"].startswith("CW_")
    weak_support = support_margin_mean < 1.9
    base_pressure = base_win_ratio > 0.70
    fallback = pool.get((row["dataset"], row["split"], "v3U"))
    if aggressive_cw and weak_support and base_pressure and fallback is not None:
        return fallback
    return current


def summarize(rows: list[Row]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for dataset in sorted({row.dataset for row in rows}):
        items = [row for row in rows if row.dataset == dataset]
        out[dataset] = {
            metric: sum(getattr(row, metric) for row in items) / len(items)
            for metric in ("mIoU", "Base", "Novel", "HM")
        }
    return out


def main() -> int:
    current_raw = load_current()
    pool = load_pool()
    current_rows = [pool[(raw["dataset"], raw["split"], raw["selected_method"])] for raw in current_raw]
    base_floor_rows = [pick_base_floor(raw, pool) for raw in current_raw]

    print("per_split_changes")
    print("dataset,split,current,base_floor,changed,current_Base,current_Novel,current_HM,base_floor_Base,base_floor_Novel,base_floor_HM")
    for cur, new in zip(current_rows, base_floor_rows):
        print(
            f"{cur.dataset},{cur.split},{cur.method},{new.method},{cur.method != new.method},"
            f"{cur.Base:.4f},{cur.Novel:.4f},{cur.HM:.4f},"
            f"{new.Base:.4f},{new.Novel:.4f},{new.HM:.4f}"
        )

    print("\nsummary_vs_paper")
    print("policy,dataset,mIoU,Base,Novel,HM,delta_mIoU,delta_Base,delta_Novel,delta_HM,all_four_positive")
    for policy, rows in (("current_lfer", current_rows), ("base_floor_lfer", base_floor_rows)):
        summary = summarize(rows)
        for dataset, metrics in summary.items():
            deltas = {metric: metrics[metric] - PAPER[dataset][metric] for metric in ("mIoU", "Base", "Novel", "HM")}
            all_pos = all(value > 0 for value in deltas.values())
            print(
                f"{policy},{dataset},"
                f"{metrics['mIoU']:.4f},{metrics['Base']:.4f},{metrics['Novel']:.4f},{metrics['HM']:.4f},"
                f"{deltas['mIoU']:.4f},{deltas['Base']:.4f},{deltas['Novel']:.4f},{deltas['HM']:.4f},{all_pos}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
