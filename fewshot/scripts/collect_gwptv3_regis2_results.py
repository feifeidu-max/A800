import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

OUT = Path("/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627")
ROOT = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200")
SPLIT = "regis2"
RUN_DATE = "20260628"
H_VALUES = [100, 150, 180, 250, 400]
H_TAG = {
    h: f"gwptv3_scannet200_k5_{SPLIT}_H{h}_full_{RUN_DATE}_run1"
    for h in H_VALUES
}
GPU_BY_H = {100: 4, 150: 5, 180: 6, 250: 7, 400: 4}


def parse_run(exp: Path):
    text = (exp / "train.log").read_text(encoding="utf-8", errors="ignore")
    metric = None
    stamps = []
    for line in text.splitlines():
        m = re.match(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", line)
        if m:
            stamps.append(m.group(1))
        m = re.search(
            r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), "
            r"NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)",
            line,
        )
        if m:
            metric = tuple(float(x) for x in m.groups())
    elapsed = ""
    if stamps:
        elapsed = (
            datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
            - datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")
        ).total_seconds()
    return metric, elapsed


def read_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: List[str], rows: List[Dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


rows = []
for h, tag in H_TAG.items():
    exp = ROOT / tag
    metric, elapsed = parse_run(exp)
    if metric is None:
        raise SystemExit(f"Metric missing for H{h}: {exp}")
    all_miou, base, novel, hm = metric
    rows.append(
        {
            "method": "GW-PTv3 adapted baseline",
            "benchmark": "GFS-VL/PTv3 ScanNet200",
            "dataset": "ScanNet200",
            "shot": "5",
            "split": SPLIT,
            "candidate": f"H{h}",
            "H": str(h),
            "all_miou": all_miou,
            "base_miou": base,
            "novel_miou": novel,
            "hm": hm,
            "elapsed_sec": elapsed,
            "gpu": str(GPU_BY_H[h]),
            "checkpoint": str(exp / "model" / f"{SPLIT}_model_last.pth"),
            "train_log": str(exp / "train.log"),
            "test_log": "embedded evaluator in train.log",
            "status": "completed",
            "note": "GW-PTv3 exhaustive H-search regis2",
        }
    )

metric_fields = [
    "method",
    "benchmark",
    "dataset",
    "shot",
    "split",
    "candidate",
    "H",
    "all_miou",
    "base_miou",
    "novel_miou",
    "hm",
    "checkpoint",
    "train_log",
    "test_log",
    "status",
    "note",
]
metrics_path = OUT / "metrics_per_candidate.csv"
old = read_csv(metrics_path)
old = [
    r for r in old
    if not (
        r.get("method") == "GW-PTv3 adapted baseline"
        and r.get("split") == SPLIT
        and str(r.get("H")) in {str(h) for h in H_VALUES}
    )
]
old.extend({k: r[k] for k in metric_fields} for r in rows)
write_csv(metrics_path, metric_fields, old)

run_fields = [
    "method",
    "benchmark",
    "dataset",
    "shot",
    "split",
    "candidate",
    "command_file",
    "pid_file",
    "gpu",
    "elapsed_sec",
    "gpu_hours",
    "checkpoint_dir",
    "log",
    "status",
    "exit_code",
    "reused_or_new",
    "deployable_or_analysis",
    "note",
]
run_path = OUT / "run_manifest.csv"
run_rows = read_csv(run_path)
run_rows = [
    r for r in run_rows
    if not (
        r.get("method") == "GW-PTv3 adapted baseline"
        and r.get("deployable_or_analysis") == "gw_ptv3_hsearch_regis2"
    )
]
for r in rows:
    h = int(r["H"])
    tag = H_TAG[h]
    gpu_hours = float(r["elapsed_sec"]) / 3600 if r["elapsed_sec"] != "" else ""
    run_rows.append(
        {
            "method": "GW-PTv3 adapted baseline",
            "benchmark": r["benchmark"],
            "dataset": r["dataset"],
            "shot": r["shot"],
            "split": r["split"],
            "candidate": r["candidate"],
            "command_file": str(OUT / "logs" / f"{tag}.cmd"),
            "pid_file": str(OUT / "logs" / f"{tag}.pid"),
            "gpu": r["gpu"],
            "elapsed_sec": r["elapsed_sec"],
            "gpu_hours": gpu_hours,
            "checkpoint_dir": str(Path(r["checkpoint"]).parent),
            "log": r["train_log"],
            "status": "completed",
            "exit_code": "0",
            "reused_or_new": "new",
            "deployable_or_analysis": "gw_ptv3_hsearch_regis2",
            "note": r["note"],
        }
    )
write_csv(run_path, run_fields, run_rows)

gpu_fields = [
    "method",
    "scope",
    "dataset",
    "shot",
    "split",
    "candidate",
    "H",
    "elapsed_sec",
    "gpu_count",
    "gpu_hours",
    "note",
]
gpu_path = OUT / "gpu_hours.csv"
gpu_rows = read_csv(gpu_path)
gpu_rows = [
    r for r in gpu_rows
    if not (
        r.get("method") == "GW-PTv3 adapted baseline"
        and r.get("scope") == "candidate-selection-stage"
        and r.get("split") == SPLIT
    )
]
for r in rows:
    gpu_rows.append(
        {
            "method": "GW-PTv3 adapted baseline",
            "scope": "candidate-selection-stage",
            "dataset": r["dataset"],
            "shot": r["shot"],
            "split": r["split"],
            "candidate": r["candidate"],
            "H": r["H"],
            "elapsed_sec": r["elapsed_sec"],
            "gpu_count": 1,
            "gpu_hours": float(r["elapsed_sec"]) / 3600,
            "note": r["note"],
        }
    )
write_csv(gpu_path, gpu_fields, gpu_rows)

best = max(rows, key=lambda r: r["hm"])
default = next(r for r in rows if r["H"] == "180")
split_fields = [
    "method",
    "benchmark",
    "dataset",
    "shot",
    "split",
    "default_H",
    "default_hm",
    "best_H",
    "best_hm",
    "best_minus_default_hm",
    "status",
    "note",
]
split_path = OUT / "metrics_per_split.csv"
split_rows = read_csv(split_path)
split_rows = [
    r for r in split_rows
    if not (r.get("method") == "GW-PTv3 adapted baseline" and r.get("split") == SPLIT)
]
split_rows.append(
    {
        "method": "GW-PTv3 adapted baseline",
        "benchmark": "GFS-VL/PTv3 ScanNet200",
        "dataset": "ScanNet200",
        "shot": 5,
        "split": SPLIT,
        "default_H": 180,
        "default_hm": default["hm"],
        "best_H": best["H"],
        "best_hm": best["hm"],
        "best_minus_default_hm": best["hm"] - default["hm"],
        "status": "regis2_hsearch_completed",
        "note": "H-grid effect should be interpreted per split; GW-PTv3 adapted baseline only",
    }
)
write_csv(split_path, split_fields, split_rows)

summary_fields = [
    "comparison",
    "split",
    "gw_ptv3_exhaustive_gpu_hours",
    "gw_ptv3_default_gpu_hours",
    "best_H",
    "best_hm",
    "default_H",
    "default_hm",
    "hm_gain_best_vs_default",
    "status",
    "note",
]
summary_path = OUT / "comparison_summary_by_split.csv"
summary_rows = read_csv(summary_path)
summary_rows = [r for r in summary_rows if r.get("split") != SPLIT]
summary_rows.append(
    {
        "comparison": "GW-PTv3 H-search",
        "split": SPLIT,
        "gw_ptv3_exhaustive_gpu_hours": sum(float(r["elapsed_sec"]) / 3600 for r in rows),
        "gw_ptv3_default_gpu_hours": float(default["elapsed_sec"]) / 3600,
        "best_H": best["H"],
        "best_hm": best["hm"],
        "default_H": 180,
        "default_hm": default["hm"],
        "hm_gain_best_vs_default": best["hm"] - default["hm"],
        "status": "completed",
        "note": "Formal same-benchmark GW-PTv3 regis2 H-search",
    }
)
write_csv(summary_path, summary_fields, summary_rows)

print({
    "split": SPLIT,
    "best_H": best["H"],
    "best_hm": best["hm"],
    "default_hm": default["hm"],
    "exhaustive_gpu_hours": sum(float(r["elapsed_sec"]) / 3600 for r in rows),
})
