#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "HOP3D"
OUT = ROOT / "results" / "hop3d_libra_compare_20260626"
LOGS = OUT / "logs"
SNAP = OUT / "configs_snapshot"


def replace_assignment(text: str, name: str, value: str) -> str:
    pattern = re.compile(rf"^{name}\s*=.*$", flags=re.MULTILINE)
    if not pattern.search(text):
        raise RuntimeError(f"assignment {name} not found")
    return pattern.sub(f"{name} = {value}", text, count=1)


def replace_regis(text: str, split: str) -> str:
    pattern = re.compile(r"^regis_train_list\s*=.*$", flags=re.MULTILINE)
    if not pattern.search(text):
        raise RuntimeError("regis_train_list not found")
    return pattern.sub(f'regis_train_list = ["{split}"]', text, count=1)


def ensure_csv(path: Path, header: list[str]) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).isoformat()
    base_cfg = REPO / "configs" / "scannet200" / "phase2_entropy_256_k5_5.py"
    base_text = base_cfg.read_text(encoding="utf-8")
    candidates = [0, 0.1, 0.5, 2, 10]
    split = "regis1"
    shot = 5
    dataset = "scannet200"

    generated = []
    for w in candidates:
        wid = str(w).replace(".", "p")
        cfg_name = f"codex_formal_phase2_{dataset}_k{shot}_{split}_worth{wid}"
        cfg_path = REPO / "configs" / dataset / f"{cfg_name}.py"
        text = base_text
        text = replace_assignment(text, "w_orth", repr(float(w)))
        text = replace_assignment(text, "epoch", "80")
        text = replace_assignment(text, "eval_epoch", "80")
        text = replace_regis(text, split)
        cfg_path.write_text(text, encoding="utf-8")
        shutil.copy2(cfg_path, SNAP / cfg_path.name)
        generated.append(
            {
                "candidate_id": f"w_orth_{wid}",
                "changed_parameter": "w_orth",
                "w_orth": float(w),
                "config": str(cfg_path),
                "config_name": cfg_name,
                "is_official_default": abs(float(w) - 0.1) < 1e-12,
            }
        )

    manifest = {
        "created_at_utc": now,
        "method": "HOP3D",
        "comparison_mode": "exhaustive_configuration_search",
        "stage": "ScanNet200 5-shot regis1",
        "dataset": dataset,
        "shot": shot,
        "split": split,
        "candidate_pool_frozen": True,
        "candidate_selection_rule": "train all candidates to the official Phase-2 endpoint, test all, select best by final HM",
        "official_default_single_run": "w_orth_0p1",
        "shared": {
            "source_config": str(base_cfg),
            "phase1_checkpoint": str(REPO / "exp/scannet200/codex_smoke_phase1_ogd_256_regis1_rerun3_gpu6/model/model_best.pth"),
            "gradient_basis": str(REPO / "exp/scannet200/codex_smoke_phase1_ogd_256_regis1_rerun3_gpu6/model/gradient_basis.pth"),
            "epoch": 80,
            "eval_epoch": 80,
            "batch_size_total": 16,
            "num_gpus": 2,
            "cuda_visible_devices": "6,7",
            "forward_memory_patch": "chunked over point dimension; math-preserving for logits/loss, no candidate/schedule change",
        },
        "candidates": generated,
        "notes": [
            "The grid changes only w_orth, which is present in official HOP3D configs.",
            "ScanNet200 official config default is w_orth=0.1.",
            "The five-candidate total cost is HOP3D exhaustive search cost, not default HOP3D single-run cost.",
        ],
    }
    (OUT / "candidate_manifest_hop3d.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ensure_csv(
        OUT / "run_manifest.csv",
        [
            "run_id",
            "method",
            "dataset",
            "shot",
            "split",
            "candidate",
            "phase",
            "command",
            "pid",
            "gpu",
            "start_time_utc",
            "end_time_utc",
            "elapsed_seconds",
            "exit_code",
            "status",
            "checkpoint",
            "log",
            "reused_or_new",
            "deployable_or_analysis",
            "notes",
        ],
    )
    ensure_csv(
        OUT / "gpu_hours.csv",
        ["run_id", "method", "dataset", "shot", "split", "candidate", "phase", "gpu_count", "elapsed_seconds", "gpu_hours", "source"],
    )
    ensure_csv(
        OUT / "metrics_per_candidate.csv",
        ["run_id", "method", "dataset", "shot", "split", "candidate", "mIoU", "base_mIoU", "novel_mIoU", "HM", "metric_source", "deployable_or_analysis"],
    )
    ensure_csv(
        OUT / "metrics_per_split.csv",
        ["method", "dataset", "shot", "split", "selection", "candidate", "mIoU", "base_mIoU", "novel_mIoU", "HM", "source"],
    )
    ensure_csv(
        OUT / "libra_reuse_audit.csv",
        [
            "dataset",
            "shot",
            "split",
            "candidate_pool_match",
            "short5_available",
            "continue5to20_available",
            "diagnostics_available",
            "test_metrics_available",
            "gpu_time_available",
            "reusable",
            "source",
            "notes",
        ],
    )
    ensure_csv(
        OUT / "routing_diagnostics.csv",
        ["method", "dataset", "shot", "split", "candidate", "diagnostic", "value", "source"],
    )
    ensure_csv(
        OUT / "comparison_summary.csv",
        ["dataset", "shot", "split_scope", "comparison", "libra_HM", "hop3d_HM", "delta_HM", "libra_gpu_hours", "hop3d_gpu_hours", "saving_ratio", "notes"],
    )
    print(json.dumps({"status": "ok", "manifest": str(OUT / "candidate_manifest_hop3d.json"), "configs": generated}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
