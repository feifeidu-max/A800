#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

import torch
import torch.utils.data

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from pointcept.datasets import build_dataset, collate_fn  # noqa: E402
from extract_active_5ep_pair_diag import (  # noqa: E402
    entropy,
    infer_scene,
    load_cfg,
    load_model,
)


def clean(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def candidate_stats(args: argparse.Namespace, row: dict[str, object]) -> dict[str, object]:
    device = args.device
    cfg = load_cfg(clean(row["dataset"]), clean(row["config"]), clean(row["checkpoint_5ep_path"]))
    loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )
    model = load_model(cfg, device)
    num_bases = int(cfg.data.num_bases)

    total_points = 0.0
    scene_count = 0
    sums = {
        "mean_max_probability_5e": 0.0,
        "conditional_entropy_5e": 0.0,
        "query_entropy_5e": 0.0,
        "query_abs_margin_5e": 0.0,
        "query_base_win_ratio_5e": 0.0,
        "query_novel_mass_5e": 0.0,
    }
    prob_sum: torch.Tensor | None = None

    for idx, batch in enumerate(loader):
        if args.max_val_batches > 0 and idx >= args.max_val_batches:
            break
        prob = infer_scene(model, cfg, batch[0], device).float()
        n = float(prob.shape[0])
        top2 = torch.topk(prob, k=2, dim=1).values
        top_val, top_idx = prob.max(dim=1)
        ent = entropy(prob)
        novel_mass = prob[:, num_bases:].sum(dim=1)

        sums["mean_max_probability_5e"] += top_val.mean().item() * n
        sums["conditional_entropy_5e"] += ent.mean().item() * n
        sums["query_entropy_5e"] += ent.mean().item() * n
        sums["query_abs_margin_5e"] += (top2[:, 0] - top2[:, 1]).mean().item() * n
        sums["query_base_win_ratio_5e"] += (top_idx < num_bases).float().mean().item() * n
        sums["query_novel_mass_5e"] += novel_mass.mean().item() * n
        prob_sum = prob.sum(dim=0) if prob_sum is None else prob_sum + prob.sum(dim=0)
        total_points += n
        scene_count += 1
        del prob
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    out: dict[str, object] = {
        "candidate_id": clean(row["candidate_id"]),
        "pool_id": clean(row["pool_id"]),
        "dataset": clean(row["dataset"]),
        "shot": int(float(row["shot"])),
        "split": clean(row["split"]),
        "family": clean(row.get("family", "")),
        "candidate": clean(row.get("candidate", "")),
        "config": clean(row["config"]),
        "checkpoint_5ep_path": clean(row["checkpoint_5ep_path"]),
        "scene_count": scene_count,
        "sampled_points": int(total_points),
        "max_val_batches": args.max_val_batches,
        "status": "success",
    }
    if total_points > 0:
        for key, value in sums.items():
            out[key] = value / total_points
        assert prob_sum is not None
        marginal = prob_sum / prob_sum.sum().clamp_min(1e-12)
        out["marginal_prediction_diversity_5e"] = entropy(marginal.unsqueeze(0)).item()
        out["infomax_score_raw_5e"] = -float(out["conditional_entropy_5e"]) + float(out["marginal_prediction_diversity_5e"])
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.input_csv, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        rows_in = [row for row in csv.DictReader(handle) if clean(row.get("candidate_id"))]
    rows_in = sorted(rows_in, key=lambda row: (clean(row.get("pool_id")), clean(row.get("candidate_id"))))
    if args.num_shards > 1:
        rows_in = [row for i, row in enumerate(rows_in) if i % args.num_shards == args.shard_index]
    if args.limit > 0:
        rows_in = rows_in[: args.limit]

    rows: list[dict[str, object]] = []
    for row in rows_in:
        cid = clean(row["candidate_id"])
        json_path = out_dir / f"{cid}.json"
        if args.skip_existing and json_path.is_file():
            try:
                rows.append(json.loads(json_path.read_text(encoding="utf-8")))
                continue
            except Exception:
                pass
        try:
            payload = candidate_stats(args, row)
        except Exception as exc:  # keep the long batch moving, but record the failure.
            payload = {
                "candidate_id": cid,
                "pool_id": clean(row.get("pool_id", "")),
                "dataset": clean(row.get("dataset", "")),
                "shot": clean(row.get("shot", "")),
                "split": clean(row.get("split", "")),
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(limit=6),
            }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(payload)
        print(json.dumps({"candidate_id": cid, "status": payload.get("status")}, ensure_ascii=False), flush=True)

    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
