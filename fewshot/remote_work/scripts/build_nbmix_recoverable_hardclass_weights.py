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
        description="Build reliability-gated hard-class NB-Mix sampling weights."
    )
    parser.add_argument("--dataset", required=True, choices=["scannet200", "scannetpp"])
    parser.add_argument("--diag-json", required=True)
    parser.add_argument("--test-logs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-weight-ratio", type=float, default=1.6)
    return parser.parse_args()


def parse_class_iou(log_paths: list[str]) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for path_str in log_paths:
        text = Path(path_str).read_text(encoding="utf-8", errors="ignore")
        for match in FINAL_CLASS_RE.finditer(text):
            values[match.group(2).strip()].append(float(match.group(3)))
    return values


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def bell(value: float, center: float, width: float) -> float:
    return math.exp(-((value - center) ** 2) / (2.0 * width * width))


def main() -> int:
    args = parse_args()
    diag = json.loads(Path(args.diag_json).read_text(encoding="utf-8"))
    class_iou = parse_class_iou(args.test_logs)

    by_name: dict[str, dict] = {}
    for split_row in diag["results"].values():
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

    weights = {}
    detail = {}
    for name, row in by_name.items():
        count = max(1.0, row["count"])
        ious = class_iou.get(name, [])
        iou = sum(ious) / len(ious) if ious else 0.0
        seed_cons = row["seed_consensus_ratio"] / count
        ai_cons = row["ai_consensus_ratio"] / count
        proto = row["prototype_similarity_mean"] / count
        ai_fill = row["ai_filled_points"] / count
        raw_pred = row["raw_pred_points"] / count

        low_iou = 1.0 - max(0.0, min(1.0, iou))
        reliability = (
            0.35 * ramp(seed_cons, 0.90, 0.99)
            + 0.25 * ramp(ai_cons, 0.80, 0.95)
            + 0.25 * ramp(proto, 0.75, 0.95)
            + 0.15 * ramp(math.log1p(max(0.0, ai_fill)), 7.0, 11.0)
        )
        # Near-zero IoU classes often indicate missing geometry/context rather than
        # recoverable under-sampling, so they are enhanced conservatively.
        too_hard_penalty = 0.35 if iou < 0.02 else 0.60 if iou < 0.05 else 1.0
        moderate_hardness = bell(iou, center=0.18, width=0.16)
        vlm_presence = ramp(math.log1p(max(0.0, raw_pred)), 9.0, 14.0)
        score = (
            1.0
            + 0.55 * low_iou * reliability * too_hard_penalty
            + 0.25 * moderate_hardness * reliability
            + 0.10 * vlm_presence * reliability
        )
        weight = min(float(args.max_weight_ratio), max(1.0, score))
        weights[name] = weight
        detail[name] = {
            "iou_mean": iou,
            "seed_consensus_ratio": seed_cons,
            "ai_consensus_ratio": ai_cons,
            "prototype_similarity_mean": proto,
            "ai_filled_points": ai_fill,
            "raw_pred_points": raw_pred,
            "reliability": reliability,
            "too_hard_penalty": too_hard_penalty,
            "moderate_hardness": moderate_hardness,
            "vlm_presence": vlm_presence,
            "weight": weight,
        }

    if not weights:
        raise RuntimeError("no recoverable hard-class weights were generated")

    output = {
        "dataset": args.dataset,
        "method": "nbmix_recoverable_hardclass",
        "intent": "Reweight NB-Mix toward low-IoU classes only when PS/AI diagnostics indicate recoverable evidence.",
        "class_name_weights": dict(sorted(weights.items(), key=lambda item: item[0])),
        "detail": detail,
        "top_classes": [
            {"class_name": name, **detail[name]}
            for name in sorted(weights, key=lambda n: weights[n], reverse=True)[:12]
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for item in output["top_classes"][:8]:
        print(
            f"{item['class_name']}: weight={item['weight']:.4f} "
            f"iou={item['iou_mean']:.4f} reliability={item['reliability']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
