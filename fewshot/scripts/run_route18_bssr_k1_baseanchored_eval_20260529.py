#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PY = Path("/duqifei/duqifei/.conda/envs/pointcept/bin/python")
SOURCE_DIAG_DIR = ROOT / "logs" / "route14_lfer_k1_full5" / "label_free_diag_k1_even_b12"
TRAIN_TAG = "route14_k1_baseline_guard_serial_gpu67_20260528_run1"
TAG = "route18_bssr_k1_baseanchored_gpu67_20260529_run1"
LOG_DIR = ROOT / "logs" / "route18_bssr_k1_baseanchored"
SUMMARY = LOG_DIR / f"summary_{TAG}.txt"
DONE = LOG_DIR / f"done_{TAG}.status"
SUP_LOG = LOG_DIR / f"supervisor_{TAG}.out"
DATASETS = ("scannet200", "scannetpp")
GPU_BY_DATASET = {"scannet200": "6", "scannetpp": "7"}
OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "DefaultCPUAllocator: can't allocate memory",
)
METRIC_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"
)
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), "
    r"NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
)
FIRST_ACTIONS = (
    {"name": "BaseCW_0p02", "family": "BaseCW", "scale": 0.02, "cap": 0.10, "top_k": 0, "avg_budget": 0.0},
    {"name": "BaseCW_0p05", "family": "BaseCW", "scale": 0.05, "cap": 0.15, "top_k": 0, "avg_budget": 0.0},
    {"name": "BaseCW_0p10", "family": "BaseCW", "scale": 0.10, "cap": 0.20, "top_k": 0, "avg_budget": 0.0},
    {"name": "BaseBudgetCW_top1_b002", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.15, "top_k": 1, "avg_budget": 0.02},
    {"name": "BaseBudgetCW_top1_b004", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.15, "top_k": 1, "avg_budget": 0.04},
    {"name": "BaseBudgetCW_top2_b002", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.15, "top_k": 2, "avg_budget": 0.02},
    {"name": "BaseBudgetCW_top2_b004", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.15, "top_k": 2, "avg_budget": 0.04},
)
SECOND_ACTIONS = (
    {"name": "BaseBudgetCW_top1_b006", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.20, "top_k": 1, "avg_budget": 0.06},
    {"name": "BaseBudgetCW_top2_b006", "family": "BaseBudgetCW", "scale": 0.05, "cap": 0.20, "top_k": 2, "avg_budget": 0.06},
    {"name": "BaseCW_0p15", "family": "BaseCW", "scale": 0.15, "cap": 0.25, "top_k": 0, "avg_budget": 0.0},
    {"name": "BaseCW_0p20", "family": "BaseCW", "scale": 0.20, "cap": 0.30, "top_k": 0, "avg_budget": 0.0},
)
STRESS_ACTIONS = (
    {"name": "BaseCW_0p30", "family": "BaseCW", "scale": 0.30, "cap": 0.40, "top_k": 0, "avg_budget": 0.0},
    {"name": "BaseCW_0p50", "family": "BaseCW", "scale": 0.50, "cap": 0.60, "top_k": 0, "avg_budget": 0.0},
)
STRESS_BEST_ACTIONS = (
    {"name": "BaseCW_0p50", "family": "BaseCW", "scale": 0.50, "cap": 0.60, "top_k": 0, "avg_budget": 0.0},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route18 P1 regis1-first baseline-anchored eval-only actions.")
    parser.add_argument("--splits", default="regis1", help="comma-separated splits; default regis1")
    parser.add_argument("--datasets", default="scannet200,scannetpp")
    parser.add_argument("--num-worker", default="4")
    parser.add_argument(
        "--action-set",
        choices=("first", "second", "stress", "stress_best", "all"),
        default="first",
        help="first route18 grid, second diagnostic grid, or both; default first",
    )
    return parser.parse_args()


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    with SUP_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def metric_from_log(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
    matches = METRIC_RE.findall(text)
    if matches:
        m = matches[-1]
        return {
            "mIoU": float(m[0]),
            "Base": float(m[1]),
            "Novel": float(m[2]),
            "HM": float(m[3]),
            "mAcc": float(m[4]),
            "allAcc": float(m[5]),
        }
    finals = FINAL_RE.findall(text)
    if finals:
        m = finals[-1]
        return {
            "mIoU": float(m[0]),
            "Base": float(m[1]),
            "Novel": float(m[2]),
            "HM": float(m[3]),
            "mAcc": float("nan"),
            "allAcc": float("nan"),
        }
    raise RuntimeError(f"no metric found in {path}")


def exp_name(dataset: str, split: str) -> str:
    return f"{dataset}_k1_baseline_original_{split}_{TRAIN_TAG}_bs12"


def baseline_paths(dataset: str, split: str) -> tuple[Path, Path, Path]:
    run_root = REPO / "exp" / dataset / exp_name(dataset, split)
    return run_root / "config.py", run_root / "model" / f"{split}_model_last.pth", run_root / "test.log"


def diag_path(dataset: str, split: str) -> Path:
    return SOURCE_DIAG_DIR / f"{dataset}_{split}_route14_lfer_k1_full5_gpu67_20260528_run1.label_free_diag.json"


def make_bias(diag: dict, action: dict[str, object]) -> tuple[list[float], dict[str, float]]:
    rows = diag["class_rows"]
    scale = float(action["scale"])
    cap = float(action["cap"])
    top_k = int(action["top_k"])
    avg_budget = float(action["avg_budget"])
    margin_near_boundary = 0.25
    base_win_floor = 0.58
    base_win_ratio = float(diag["val_logit_summary"]["base_win_ratio"])

    raw = []
    for idx, row in enumerate(rows):
        margin = row.get("support_true_minus_base_margin")
        margin = 0.0 if margin is None else float(margin)
        value = 0.0 if margin > margin_near_boundary else max(0.0, -margin) * scale
        raw.append((value, idx, margin))

    if base_win_ratio < base_win_floor:
        bias = [0.0 for _ in raw]
    elif top_k > 0:
        keep = {idx for value, idx, _ in sorted(raw, reverse=True)[:top_k] if value > 0}
        bias = [min(value, cap) if idx in keep else 0.0 for value, idx, _ in raw]
        total_budget = avg_budget * max(len(bias), 1)
        current = sum(bias)
        if current > total_budget > 0:
            shrink = total_budget / current
            bias = [x * shrink for x in bias]
    else:
        bias = [min(value, cap) for value, _, _ in raw]

    stats = {
        "bias_sum": sum(bias),
        "bias_nonzero_count": sum(1 for value in bias if value > 0),
        "base_win_ratio": base_win_ratio,
        "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
        "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
    }
    return bias, stats


def run(cmd: list[str], env: dict[str, str], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", errors="ignore") as handle:
        proc = subprocess.run(
            cmd,
            cwd=REPO,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    text = out_path.read_text(encoding="utf-8", errors="ignore")
    if any(pattern in text for pattern in OOM_PATTERNS):
        raise RuntimeError(f"OOM detected in {out_path}")
    return int(proc.returncode)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["family"]))].append(row)
    out = []
    for (dataset, family), group in sorted(groups.items()):
        best = max(group, key=lambda row: float(row["HM"]))
        out.append(
            {
                "dataset": dataset,
                "family": family,
                "n": len(group),
                "best_action": best["action"],
                "best_HM": best["HM"],
                "mean_HM": mean(float(row["HM"]) for row in group),
                "mean_delta_HM": mean(float(row["delta_HM"]) for row in group),
                "best_delta_HM": float(best["delta_HM"]),
                "mean_delta_Base": mean(float(row["delta_Base"]) for row in group),
                "mean_delta_Novel": mean(float(row["delta_Novel"]) for row in group),
            }
        )
    return out


def main() -> int:
    args = parse_args()
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    if args.action_set == "first":
        actions = FIRST_ACTIONS
        action_suffix = "regis1_" if splits == ["regis1"] else ""
    elif args.action_set == "second":
        actions = SECOND_ACTIONS
        action_suffix = "regis1_second_" if splits == ["regis1"] else "second_"
    elif args.action_set == "stress":
        actions = STRESS_ACTIONS
        action_suffix = "regis1_stress_" if splits == ["regis1"] else "stress_"
    elif args.action_set == "stress_best":
        actions = STRESS_BEST_ACTIONS
        action_suffix = "regis1_stress_best_" if splits == ["regis1"] else "stress_best_"
    else:
        actions = FIRST_ACTIONS + SECOND_ACTIONS + STRESS_ACTIONS
        action_suffix = "regis1_allgrid_" if splits == ["regis1"] else "allgrid_"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (DONE, SUMMARY):
        if path.exists():
            path.unlink()
    all_rows: list[dict[str, object]] = []
    try:
        for dataset in datasets:
            gpu = GPU_BY_DATASET.get(dataset, "6")
            for split in splits:
                config, weight, baseline_log = baseline_paths(dataset, split)
                if not config.is_file() or not weight.is_file() or not baseline_log.is_file():
                    raise RuntimeError(f"missing baseline artifacts: {dataset} {split}")
                diag_file = diag_path(dataset, split)
                if not diag_file.is_file():
                    raise RuntimeError(f"missing label-free diag: {diag_file}")
                diag = json.loads(diag_file.read_text(encoding="utf-8"))
                baseline = metric_from_log(baseline_log)
                for action in actions:
                    bias, stats = make_bias(diag, action)
                    action_name = str(action["name"])
                    save_path = REPO / "exp" / dataset / f"{dataset}_k1_{action_name}_{split}_{TAG}_bs12"
                    test_log = save_path / "test.log"
                    if not test_log.is_file():
                        bias_file = LOG_DIR / "bias" / f"{dataset}_{split}_{action_name}_{TAG}.bias.json"
                        bias_file.parent.mkdir(parents=True, exist_ok=True)
                        bias_file.write_text(json.dumps(bias, ensure_ascii=False), encoding="utf-8")
                        out_log = LOG_DIR / f"{dataset}_{split}_gpu{gpu}_{action_name}_{TAG}.eval.out"
                        env = os.environ.copy()
                        env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
                        env["CUDA_VISIBLE_DEVICES"] = gpu
                        cmd = [
                            str(PY),
                            "tools/test.py",
                            "--config-file",
                            str(config),
                            "--num-gpus",
                            "1",
                            "--options",
                            f"save_path={save_path}",
                            f"weight={weight}",
                            f"eval_novel_logit_bias_file={bias_file}",
                            "test_pred_on_cpu=True",
                            "batch_size_test=1",
                        ]
                        log(f"eval launch dataset={dataset} split={split} action={action_name} gpu={gpu}")
                        rc = run(cmd, env, out_log)
                        log(f"eval finish dataset={dataset} split={split} action={action_name} gpu={gpu} rc={rc}")
                        if rc != 0:
                            raise RuntimeError(f"eval failed rc={rc}: {out_log}")
                    metric = metric_from_log(test_log)
                    all_rows.append(
                        {
                            "dataset": dataset,
                            "split": split,
                            "action": action_name,
                            "family": action["family"],
                            "mIoU": metric["mIoU"],
                            "Base": metric["Base"],
                            "Novel": metric["Novel"],
                            "HM": metric["HM"],
                            "baseline_Base": baseline["Base"],
                            "baseline_Novel": baseline["Novel"],
                            "baseline_HM": baseline["HM"],
                            "delta_Base": metric["Base"] - baseline["Base"],
                            "delta_Novel": metric["Novel"] - baseline["Novel"],
                            "delta_HM": metric["HM"] - baseline["HM"],
                            "base_win_ratio": stats["base_win_ratio"],
                            "support_margin_mean": stats["support_margin_mean"],
                            "support_negative_count": stats["support_negative_count"],
                            "scale": action["scale"],
                            "cap": action["cap"],
                            "top_k": action["top_k"],
                            "avg_budget": action["avg_budget"],
                            "bias_sum": stats["bias_sum"],
                            "bias_nonzero_count": stats["bias_nonzero_count"],
                        }
                    )
        write_csv(LOG_DIR / f"route18_bssr_k1_baseanchored_{action_suffix}all_actions.csv", all_rows)
        family_means = summarize(all_rows)
        write_csv(LOG_DIR / f"route18_bssr_k1_baseanchored_{action_suffix}family_means.csv", family_means)
        manifest = {
            "tag": TAG,
            "splits": splits,
            "datasets": datasets,
            "action_set": args.action_set,
            "actions": actions,
            "uses_dataset_identity": False,
            "uses_split_identity": False,
            "uses_metric_feedback_for_action_generation": False,
            "source_diag_dir": str(SOURCE_DIAG_DIR),
            "checkpoint_source": "k1 baseline_original",
        }
        (LOG_DIR / f"route18_bssr_k1_baseanchored_{action_suffix}manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = [TAG, f"splits={','.join(splits)}", ""]
        for row in family_means:
            lines.append(
                f"{row['dataset']} {row['family']} n={row['n']} best={row['best_action']} "
                f"bestHM={float(row['best_HM']):.4f} bestDelta={float(row['best_delta_HM']):+.4f} "
                f"meanDelta={float(row['mean_delta_HM']):+.4f}"
            )
        for row in all_rows:
            lines.append(
                f"{row['dataset']} {row['split']} {row['action']} HM={float(row['HM']):.4f} "
                f"dHM={float(row['delta_HM']):+.4f} dBase={float(row['delta_Base']):+.4f} "
                f"dNovel={float(row['delta_Novel']):+.4f} bias_sum={float(row['bias_sum']):.4f} "
                f"nonzero={row['bias_nonzero_count']}"
            )
        SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(SUMMARY.read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"FAILED: {exc}")
        DONE.write_text("1\n", encoding="utf-8")
        raise
    DONE.write_text("0\n", encoding="utf-8")
    log(f"done marker written rc=0 path={DONE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
