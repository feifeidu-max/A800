#!/usr/bin/env python3
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "route28_current"


def f(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_csv_any(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    write_csv(path, rows)


def diag_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in ["scannet200", "scannetpp"]:
        paths = [
            ROOT / "tmp" / "route23_current" / f"route23_family_diag_regis1_{dataset}.csv",
            ROOT / "tmp" / "route23_current" / f"route23_p2_pair_diag_{dataset}_b12.csv",
        ]
        if dataset == "scannet200":
            paths.append(ROOT / "tmp" / "route23_current" / "route23_p3_pair_diag_balanced_missing_b12.csv")
        seen: set[tuple[str, str]] = set()
        for path in paths:
            for row in read_csv(path):
                if row.get("dataset", dataset) != dataset:
                    continue
                split = row.get("split", "regis1")
                if split != "regis1":
                    continue
                candidate = row.get("candidate") or row.get("candidate_method") or row.get("method") or ""
                key = (split, candidate)
                if key in seen:
                    continue
                seen.add(key)
                reference = f(row.get("safe_HM_audit_only") or row.get("route21_HM"))
                hm = f(row.get("candidate_HM_audit_only") or row.get("candidate_HM") or row.get("HM"))
                rows.append(
                    {
                        "scope": "k1_train_candidates",
                        "shot": 1,
                        "dataset": dataset,
                        "split": split,
                        "candidate": candidate,
                        "family": row.get("family") or row.get("candidate_method") or candidate,
                        "HM": hm,
                        "reference_HM": reference,
                        "delta_HM": hm - reference,
                        "delta_novel_mass": f(row.get("delta_novel_mass")),
                        "delta_entropy": f(row.get("delta_entropy")),
                        "delta_abs_margin": f(row.get("delta_abs_margin")),
                        "base_to_novel_ratio": f(row.get("base_to_novel_ratio")),
                        "high_conf_base_flip_ratio": f(row.get("high_conf_base_flip_ratio")),
                        "disagreement_ratio": f(row.get("candidate_ref_disagreement_ratio") or row.get("disagreement_ratio")),
                        "low_margin_change_total_ratio": f(row.get("low_margin_change_total_ratio")),
                    }
                )
    for dataset in ["scannet200", "scannetpp"]:
        path = ROOT / "tmp" / "route25_current" / f"route25_k5_v3u_vs_v3j_pair_diag_{dataset}_b12.csv"
        for row in read_csv(path):
            candidate = row.get("candidate") or row.get("candidate_method") or ""
            rows.append(
                {
                    "scope": "k5_trained_pair_gate" if row.get("split") == "regis1" else "k5_trained_pair_gate_all_splits_audit",
                    "shot": 5,
                    "dataset": dataset,
                    "split": row.get("split", "regis1"),
                    "candidate": candidate,
                    "family": row.get("candidate_method") or candidate,
                    "HM": f(row.get("candidate_HM")),
                    "reference_HM": f(row.get("route21_HM")),
                    "delta_HM": f(row.get("delta_vs_route21") or row.get("delta_vs_reference_HM")),
                    "delta_novel_mass": f(row.get("delta_novel_mass")),
                    "delta_entropy": f(row.get("delta_entropy")),
                    "delta_abs_margin": f(row.get("delta_abs_margin")),
                    "base_to_novel_ratio": f(row.get("base_to_novel_ratio")),
                    "high_conf_base_flip_ratio": f(row.get("high_conf_base_flip_ratio")),
                    "disagreement_ratio": f(row.get("candidate_ref_disagreement_ratio") or row.get("disagreement_ratio")),
                    "low_margin_change_total_ratio": f(row.get("low_margin_change_total_ratio")),
                }
            )
    return rows


def score(row: dict[str, object], name: str) -> float:
    dnm = f(row["delta_novel_mass"])
    dent = f(row["delta_entropy"])
    dam = f(row["delta_abs_margin"])
    b2n = f(row["base_to_novel_ratio"])
    hfb = f(row["high_conf_base_flip_ratio"])
    dis = f(row["disagreement_ratio"])
    lmc = f(row["low_margin_change_total_ratio"])
    if name == "route26_recovery":
        return -dnm - dent + dam - hfb - b2n - 0.25 * dis
    if name == "conservative_margin":
        return dam - b2n - hfb - 0.5 * dis
    if name == "bounded_cleanup":
        if dnm < -0.10 or dent < -0.20 or dnm >= 0 or dent >= 0 or dam <= 0:
            return -999.0
        return -dnm - dent + dam - b2n - hfb - 0.25 * dis
    if name == "min_intervention":
        if dnm >= 0 or dent >= 0 or dam <= 0:
            return -999.0
        return -(abs(dnm) + abs(dent) + abs(dam)) - b2n - hfb
    if name == "low_risk":
        return -(b2n + hfb + dis + lmc)
    if name == "dual_shape_gate":
        cleanup = (
            dnm < 0
            and dent < 0
            and dam > 0
            and dnm >= -0.10
            and dent >= -0.20
            and b2n < 0.08
            and hfb < 0.05
        )
        gentle_preserve = (
            abs(dnm) <= 0.05
            and abs(dent) <= 0.06
            and abs(dam) <= 0.03
            and b2n < 0.12
            and hfb < 0.08
            and dis < 0.25
        )
        if not (cleanup or gentle_preserve):
            return -999.0
        return -abs(dnm) - abs(dent) - abs(dam) - b2n - hfb - 0.25 * dis
    raise ValueError(name)


def deployable(row: dict[str, object]) -> bool:
    family = str(row.get("family", ""))
    candidate = str(row.get("candidate", ""))
    if family in {"disabled_ai", "block_ablation", "original_fgtight"}:
        return False
    if candidate.endswith("_fgtight") and "expand" not in candidate and "bgcap" not in candidate:
        return False
    return True


def audit_topk(rows: list[dict[str, object]], proxy: str) -> tuple[list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)

    out = []
    top1_hits = 0
    top2_hits = 0
    positive_top1 = 0
    positive_top2 = 0
    total = 0
    delta_top1 = []
    delta_best = []
    for key, group in sorted(grouped.items()):
        if not group:
            continue
        total += 1
        best = max(group, key=lambda r: f(r["delta_HM"]))
        ranked = sorted(group, key=lambda r: score(r, proxy), reverse=True)
        top1 = ranked[0]
        top2 = ranked[:2]
        hit1 = top1["candidate"] == best["candidate"]
        hit2 = any(row["candidate"] == best["candidate"] for row in top2)
        top1_hits += int(hit1)
        top2_hits += int(hit2)
        positive_top1 += int(f(top1["delta_HM"]) > 0)
        positive_top2 += int(any(f(row["delta_HM"]) > 0 for row in top2))
        delta_top1.append(f(top1["delta_HM"]))
        delta_best.append(f(best["delta_HM"]))
        out.append(
            {
                "scope": str(top1.get("scope", "")),
                "proxy": proxy,
                "shot": key[0],
                "dataset": key[1],
                "split": key[2],
                "best_candidate": best["candidate"],
                "best_delta_HM": best["delta_HM"],
                "top1_candidate": top1["candidate"],
                "top1_delta_HM": top1["delta_HM"],
                "top1_score": score(top1, proxy),
                "top2_candidates": ";".join(str(row["candidate"]) for row in top2),
                "top2_deltas": ";".join(f"{f(row['delta_HM']):+.4f}" for row in top2),
                "top1_hits_best": hit1,
                "top2_contains_best": hit2,
            }
        )

    summary = {
        "scope": str(rows[0].get("scope", "")) if rows else "",
        "proxy": proxy,
        "groups": total,
        "top1_match_best": top1_hits / total if total else 0.0,
        "top2_contains_best": top2_hits / total if total else 0.0,
        "top1_positive_rate": positive_top1 / total if total else 0.0,
        "top2_positive_rate": positive_top2 / total if total else 0.0,
        "mean_top1_delta_HM": mean(delta_top1) if delta_top1 else 0.0,
        "mean_best_delta_HM": mean(delta_best) if delta_best else 0.0,
        "training_reduction_keep_top2": mean([max(0.0, 1.0 - 2 / len(group)) for group in grouped.values() if group]),
    }
    return out, summary


def screening_replay(rows: list[dict[str, object]], proxy: str, top_k: int = 2) -> tuple[list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["shot"]), str(row["dataset"]), str(row["split"]))].append(row)

    out = []
    deltas = []
    selected = 0
    for key, group in sorted(grouped.items()):
        ranked = sorted(group, key=lambda r: score(r, proxy), reverse=True)
        shortlist = ranked[: min(top_k, len(ranked))]
        usable = [row for row in shortlist if deployable(row) and score(row, proxy) > -100.0]
        if usable:
            chosen = max(usable, key=lambda r: score(r, proxy))
            selected += 1
            delta = f(chosen["delta_HM"])
            method = chosen["candidate"]
            family = chosen["family"]
        else:
            chosen = None
            delta = 0.0
            method = "fallback_reference"
            family = "reference"
        deltas.append(delta)
        best = max(group, key=lambda r: f(r["delta_HM"]))
        out.append(
            {
                "scope": str(group[0].get("scope", "")),
                "proxy": proxy,
                "shot": key[0],
                "dataset": key[1],
                "split": key[2],
                "selected_method": method,
                "selected_family": family,
                "selected_delta_HM": delta,
                "best_candidate": best["candidate"],
                "best_delta_HM": best["delta_HM"],
                "shortlist": ";".join(str(row["candidate"]) for row in shortlist),
                "shortlist_deltas": ";".join(f"{f(row['delta_HM']):+.4f}" for row in shortlist),
                "selected_by_screen": chosen is not None,
            }
        )
    summary = {
        "scope": str(rows[0].get("scope", "")) if rows else "",
        "proxy": proxy,
        "groups": len(grouped),
        "top_k": top_k,
        "selected_count": selected,
        "selected_rate": selected / len(grouped) if grouped else 0.0,
        "mean_selected_delta_HM": mean(deltas) if deltas else 0.0,
        "training_reduction_keep_topk": mean([max(0.0, 1.0 - top_k / len(group)) for group in grouped.values() if group]),
    }
    return out, summary


def audit_gate(rows: list[dict[str, object]], proxy: str) -> tuple[list[dict[str, object]], dict[str, object]]:
    out = []
    kept = 0
    positive_kept = 0
    negative_rejected = 0
    total = 0
    deltas = []
    for row in rows:
        total += 1
        value = score(row, proxy)
        keep = value > -100.0
        delta = f(row["delta_HM"])
        kept += int(keep)
        positive_kept += int(keep and delta > 0)
        negative_rejected += int((not keep) and delta <= 0)
        deltas.append(delta if keep else 0.0)
        out.append(
            {
                "scope": row.get("scope", ""),
                "proxy": proxy,
                "shot": row["shot"],
                "dataset": row["dataset"],
                "split": row["split"],
                "candidate": row["candidate"],
                "delta_HM": delta,
                "score": value,
                "proxy_keep": keep,
                "decision_correct": (keep and delta > 0) or ((not keep) and delta <= 0),
            }
        )
    summary = {
        "scope": str(rows[0].get("scope", "")) if rows else "",
        "proxy": proxy,
        "groups": total,
        "keep_rate": kept / total if total else 0.0,
        "positive_kept_rate": positive_kept / max(kept, 1),
        "negative_rejected_rate": negative_rejected / max(total - kept, 1),
        "decision_accuracy": sum(1 for row in out if row["decision_correct"]) / total if total else 0.0,
        "mean_deployed_delta_HM": mean(deltas) if deltas else 0.0,
        "training_reduction_keep_only_pass": 1.0 - kept / total if total else 0.0,
    }
    return out, summary


def main() -> int:
    rows = diag_rows()
    proxies = ["route26_recovery", "bounded_cleanup", "dual_shape_gate", "conservative_margin", "min_intervention", "low_risk"]
    all_audits = []
    summaries = []
    replay_rows = []
    replay_summaries = []
    for scope in sorted({str(row.get("scope", "")) for row in rows}):
        scoped = [row for row in rows if str(row.get("scope", "")) == scope]
        if scope.startswith("k5_trained_pair_gate"):
            for proxy in proxies:
                audit_rows, summary = audit_gate(scoped, proxy)
                all_audits.extend(audit_rows)
                summaries.append(summary)
        else:
            for proxy in proxies:
                audit_rows, summary = audit_topk(scoped, proxy)
                all_audits.extend(audit_rows)
                summaries.append(summary)
            replay, replay_summary = screening_replay(scoped, "bounded_cleanup", top_k=2)
            replay_rows.extend(replay)
            replay_summaries.append(replay_summary)
    write_csv_any(OUT / "route28_p3_proxy_audit_rows.csv", all_audits)
    write_csv_any(OUT / "route28_p3_proxy_audit_summary.csv", summaries)
    write_csv_any(OUT / "route28_p3_screening_replay_rows.csv", replay_rows)
    write_csv_any(OUT / "route28_p3_screening_replay_summary.csv", replay_summaries)
    print("Route28 P3 proxy audit")
    for row in summaries:
        if str(row["scope"]).startswith("k5_trained_pair_gate"):
            print(
                "{scope}/{proxy}: keep={keep_rate:.3f} acc={decision_accuracy:.3f} "
                "mean_deployed_delta={mean_deployed_delta_HM:+.4f} reduction={training_reduction_keep_only_pass:.3f}".format(**row)
            )
        else:
            print(
                "{scope}/{proxy}: top1={top1_match_best:.3f} top2={top2_contains_best:.3f} "
                "top1_pos={top1_positive_rate:.3f} top2_pos={top2_positive_rate:.3f} "
                "mean_top1_delta={mean_top1_delta_HM:+.4f} reduction={training_reduction_keep_top2:.3f}".format(**row)
            )
    if replay_summaries:
        print("Route28 P3 screening replay")
        for row in replay_summaries:
            print(
                "{scope}/{proxy}/top{top_k}: selected={selected_count}/{groups} "
                "mean_delta={mean_selected_delta_HM:+.4f} reduction={training_reduction_keep_topk:.3f}".format(**row)
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
