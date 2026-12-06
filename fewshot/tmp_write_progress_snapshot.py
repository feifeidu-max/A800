#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
OUT = ROOT / "results" / "gw_ptv3_libra_compare_20260627"
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)
TRAIN_RE = re.compile(r"Train: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?Remain ([0-9:]+).*?loss: ([0-9.]+)")


def tail(path: Path, limit: int = 1_000_000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[-limit:]
    except OSError:
        return ""


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, text=True, capture_output=True, check=False).stdout.strip()


def gpu_rows() -> str:
    return run(
        [
            "nvidia-smi",
            "--id=4,5,6,7",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )


def gw_item(dataset: str, shot: int, h: int, run_date: str) -> dict[str, object]:
    tag = f"gwptv3_{dataset}_k{shot}_regis1_H{h}_full_{run_date}_run1"
    log = REPO / "exp" / dataset / tag / "train.log"
    text = tail(log)
    trains = TRAIN_RE.findall(text)
    finals = FINAL_RE.findall(text)
    return {
        "tag": tag,
        "H": h,
        "log_exists": log.is_file(),
        "last_train": trains[-1] if trains else None,
        "final": finals[-1] if finals else None,
        "errors": [
            p
            for p in ["cuda out of memory", "outofmemoryerror", "traceback", "runtimeerror"]
            if p in text.lower()
        ],
        "mtime": time.strftime("%F %T", time.localtime(log.stat().st_mtime)) if log.is_file() else "",
    }


def main() -> int:
    k5 = [gw_item("scannetpp", 5, h, "20260630") for h in [100, 150, 180, 250, 400]]
    k1 = [gw_item("scannetpp", 1, h, "20260630") for h in [100, 150, 180, 250, 400]]
    missing = []
    if not all(item["final"] for item in k5):
        missing.append("ScanNet++ 5-shot GW H-grid complete")
    if not (OUT / "libra_frozen_scannetpp_k1_regis1" / "final_metrics.csv").is_file():
        missing.append("ScanNet++ 1-shot LiBRA final")
    if not all(item["final"] for item in k1):
        missing.append("ScanNet++ 1-shot GW H-grid complete")
    snapshot = {
        "checked_at": time.strftime("%F %T"),
        "gpu": gpu_rows(),
        "gw_scannetpp_k5": k5,
        "gw_scannetpp_k1": k1,
        "remaining_for_goal": missing,
        "notes": [
            "ScanNet200 5-shot retrospective row exists in scannet200_5shot_regis_selection_audit.csv.",
            "ScanNet200 1-shot LiBRA final exists under libra_frozen_scannet200_k1_regis1.",
            "ScanNet++ 5-shot LiBRA final exists under libra_frozen_scannetpp_k5_regis1.",
            "Goal is incomplete until all remaining_for_goal entries are cleared and final_validation_report.md is regenerated without missing items.",
        ],
    }
    (OUT / "progress_snapshot_20260630.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# GW/LiBRA progress snapshot",
        "",
        f"Checked at: {snapshot['checked_at']}",
        "",
        "## Remaining",
    ]
    lines.extend(f"- {item}" for item in missing)
    lines.extend(["", "## ScanNet++ 5-shot GW"])
    for item in k5:
        lines.append(f"- H{item['H']}: train={item['last_train']} final={item['final']} errors={item['errors']}")
    lines.extend(["", "## ScanNet++ 1-shot GW"])
    for item in k1:
        lines.append(f"- H{item['H']}: train={item['last_train']} final={item['final']} errors={item['errors']}")
    (OUT / "progress_snapshot_20260630.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"snapshot": str(OUT / "progress_snapshot_20260630.md"), "missing": missing}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
