#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


FINAL_CLASS_RE = re.compile(r"Class_(\d+) - (.+?) Final Result: iou ([0-9.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build diagnosis-driven hard-class NB-Mix sampling weights."
    )
    parser.add_argument("--dataset", required=True, choices=["scannet200", "scannetpp"])
    parser.add_argument("--diag-json", required=True)
    parser.add_argument("--test-logs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--power", type=float, default=1.0)
    parser.add_argument("--max-weight-ratio", type=float, default=6.0)
    parser.add_argument("--min-weight", type=float, default=1.0)
    return parser.parse_args()


def parse_class_iou(log_paths: list[str]) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for path_str in log_paths:
        path = Path(path_str)
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in FINAL_CLASS_RE.finditer(text):
            class_name = match.group(2).strip()
            values[class_name].append(float(match.group(3)))
    return values


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def normalize_rows(rows: list[dict]) -> tuple[dict[str, float], dict[str, dict]]:
    if not rows:
        return {}, {}

    raw_scores = {}
    detail = {}
    for row in rows:
        class_name = str(row["class_name"])
        iou_mean = safe_float(row.get("iou_mean"), 0.0)
        ai_fill = safe_float(row.get("ai_filled_points"), 0.0)
        raw_pred = safe_float(row.get("raw_pred_points"), 0.0)
        seed_cons = safe_float(row.get("seed_consensus_ratio"), 1.0)
        ai_cons = safe_float(row.get("ai_consensus_ratio"), 1.0)
        proto = safe_float(row.get("prototype_similarity_mean"), 0.0)

        low_iou = 1.0 - max(0.0, min(1.0, iou_mean))
        ai_pressure = math.log1p(max(0.0, ai_fill)) / 12.0
        vlm_pressure = math.log1p(max(0.0, raw_pred)) / 14.0
        inconsistency = max(0.0, 1.0 - seed_cons) + 0.5 * max(0.0, 1.0 - ai_cons)
        proto_uncertainty = max(0.0, 1.0 - proto)

        score = (
            1.0
            + 2.0 * low_iou
            + 0.6 * ai_pressure
            + 0.3 * vlm_pressure
            + 1.2 * inconsistency
            + 0.5 * proto_uncertainty
        )
        raw_scores[class_name] = max(score, 1e-6)
        detail[class_name] = {
            "iou_mean": iou_mean,
            "low_iou": low_iou,
            "ai_pressure": ai_pressure,
            "vlm_pressure": vlm_pressure,
            "inconsistency": inconsistency,
            "prototype_uncertainty": proto_uncertainty,
            "raw_score": raw_scores[class_name],
        }
    return raw_scores, detail


def main() -> int:
    args = parse_args()
    diag = json.loads(Path(args.diag_json).read_text(encoding="utf-8"))
    class_iou = parse_class_iou(args.test_logs)

    by_name: dict[str, dict] = {}
    for split, split_row in diag["results"].items():
        for row in split_row.get("class_rows", []):
            name = str(row["class_name"])
            slot = by_name.setdefault(name, defaultdict(float))
            slot["count"] += 1.0
            for key in [
                "ai_filled_points",
                "raw_pred_points",
                "seed_consensus_ratio",
                "ai_consensus_ratio",
                "prototype_similarity_mean",
            ]:
                slot[key] += safe_float(row.get(key), 0.0)

    rows = []
    for name, row in by_name.items():
        count = max(1.0, row["count"])
        merged = {"class_name": name}
        for key in [
            "ai_filled_points",
            "raw_pred_points",
            "seed_consensus_ratio",
            "ai_consensus_ratio",
            "prototype_similarity_mean",
        ]:
            merged[key] = row[key] / count
        ious = class_iou.get(name, [])
        merged["iou_mean"] = sum(ious) / len(ious) if ious else 0.0
        rows.append(merged)

    raw_scores, detail = normalize_rows(rows)
    if not raw_scores:
        raise RuntimeError("no hard-class scores were generated")

    min_score = min(raw_scores.values())
    max_weight = float(args.min_weight) * float(args.max_weight_ratio)
    weights = {}
    for name, score in raw_scores.items():
        weight = float(args.min_weight) * ((score / min_score) ** float(args.power))
        weights[name] = min(max_weight, max(float(args.min_weight), weight))

    output = {
        "dataset": args.dataset,
        "method": "nbmix_hardclass",
        "formula": "1 + 2*low_iou + 0.6*ai_pressure + 0.3*vlm_pressure + 1.2*inconsistency + 0.5*prototype_uncertainty",
        "class_name_weights": dict(sorted(weights.items(), key=lambda item: item[0])),
        "detail": detail,
        "top_classes": [
            {"class_name": name, "weight": weights[name], **detail[name]}
            for name in sorted(weights, key=lambda n: weights[n], reverse=True)[:12]
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for item in output["top_classes"][:8]:
        print(f"{item['class_name']}: weight={item['weight']:.4f} iou={item['iou_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
