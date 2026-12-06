#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
EXP = REPO / "exp"
LOG_DIR = ROOT / "logs" / "route56_frozen_archive_replay"
TAG = "route56_frozen_archive_diag_p1_20260604_run3"

DATASETS = ("scannet200", "scannetpp")
SPLITS = ("regis1", "regis2", "regis3", "regis4", "regis5")
MAX_PER_SPLIT = 4

RULE = {
    "delta_novel_mass": "0 > value >= -0.10",
    "delta_entropy": "0 > value >= -0.20",
    "delta_abs_margin": "value > 0",
    "base_to_novel_ratio": "value < 0.08",
    "high_conf_base_flip_ratio": "value < 0.05",
}


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def model_for(exp_dir: Path, split: str) -> Path | None:
    direct = exp_dir / "model" / f"{split}_model_last.pth"
    if direct.is_file():
        return direct
    matches = sorted(exp_dir.glob(f"model/*{split}*model_last.pth"))
    return matches[-1] if matches else None


def find_reference(dataset: str, split: str) -> tuple[Path, Path]:
    patterns = [
        f"{dataset}_k1_upr_ai095_nbmix_fgtight_{split}_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12",
        f"{dataset}_k1_upr_ai095_nbmix_fgtight_{split}_route21_p2a_nbmix_k1_regis1_gpu67_20260530_run1_bs12",
    ]
    base = EXP / dataset
    for name in patterns:
        exp_dir = base / name
        cfg = exp_dir / "config.py"
        weight = model_for(exp_dir, split)
        if cfg.is_file() and weight is not None:
            return cfg, weight
    raise FileNotFoundError(f"missing reference for {dataset} {split}")


def family_for(name: str) -> tuple[str, int] | None:
    if "upr_ai095_nbmix_fgtight_expand125_bgcap2" in name:
        return "novel_expansion_background_cap", 10
    if "upr_ai095_nbmix_fgtight_expand1375_bgcap2" in name:
        return "novel_expansion_background_cap", 11
    if "upr_ai095_nbmix_fgtight_expand125_bgcap1" in name:
        return "novel_expansion_background_cap", 12
    if "upr_ai095_nbmix_fgtight_expand125_bgcap15" in name:
        return "novel_expansion_background_cap", 13
    if "upr_ai095_nbmix_fgtight_expand15_bgcap15" in name:
        return "novel_expansion_background_cap", 14
    if "upr_ai095_nbmix_fgtight_halo_bgcap2" in name:
        return "halo_background_cap", 20
    if "upr_ai095_sbal_fgtight" in name:
        return "support_balanced_expansion_background_cap", 30
    if "upr_ai095_nbmix_fgtight_bgcap1" in name:
        return "background_cap_only", 40
    if "upr_ai095_nbmix_fgtight_blks1" in name:
        return "ablation_only_block_probe", 70
    if "upr_ai095_nbmix_fgtight_blks2" in name:
        return "ablation_only_block_probe", 71
    if "upr_aioff_nbmix_fgtight" in name:
        return "ablation_only_disabled_ai", 80
    if "upr_ai095_nbmix_fgtight_" in name and "route55_short15" in name:
        return "reference_like_short_run", 90
    return None


def candidate_name_from_exp(name: str, split: str) -> str:
    m = re.match(r"^(scannet200|scannetpp)_k1_(.+?)_" + re.escape(split) + r"_", name)
    return m.group(2) if m else name


def train_config_name(candidate: str) -> str:
    if candidate == "baseline_original":
        return "semseg-pt-v3m1-0-gfsregistrain_k1"
    return f"semseg-pt-v3m1-0-gfsregistrain_k1_{candidate}"


def collect_candidates(dataset: str, split: str) -> list[dict[str, object]]:
    base = EXP / dataset
    rows = []
    for exp_dir in sorted(base.glob(f"{dataset}_k1_*_{split}_*")):
        if not exp_dir.is_dir():
            continue
        fam = family_for(exp_dir.name)
        if fam is None:
            continue
        cfg = exp_dir / "config.py"
        weight = model_for(exp_dir, split)
        if not cfg.is_file() or weight is None:
            continue
        candidate = candidate_name_from_exp(exp_dir.name, split)
        rows.append(
            {
                "priority": fam[1],
                "candidate": candidate,
                "family": fam[0],
                "candidate_config": cfg,
                "candidate_weight": weight,
                "checkpoint_provenance": exp_dir.name,
                "train_config_name": train_config_name(candidate),
                "init_checkpoint": str(weight),
                "seed": 26060400 + len(rows),
            }
        )
    # Deterministic, family-balanced enough for a replay: keep the earliest
    # public-family representative first, then path name to avoid metric sorting.
    selected = []
    seen_family_counts: dict[str, int] = {}
    for row in sorted(rows, key=lambda item: (item["priority"], item["checkpoint_provenance"])):
        family = str(row["family"])
        if seen_family_counts.get(family, 0) >= 2:
            continue
        selected.append(row)
        seen_family_counts[family] = seen_family_counts.get(family, 0) + 1
        if len(selected) >= MAX_PER_SPLIT:
            break
    return selected


def main() -> int:
    tasks = []
    pool_idx = 0
    for dataset in DATASETS:
        for split in SPLITS:
            ref_cfg, ref_weight = find_reference(dataset, split)
            candidates = collect_candidates(dataset, split)
            pool_idx += 1
            blind_pool_id = f"route56_pool_{pool_idx:02d}"
            for cand_idx, cand in enumerate(candidates, start=1):
                gpu = 6 if dataset == "scannet200" else 7
                tasks.append(
                    {
                        "candidate_id": f"{dataset}_{split}_c{cand_idx:02d}",
                        "blind_pool_id": blind_pool_id,
                        "blind_candidate_id": f"blind_candidate_{pool_idx:02d}_{cand_idx:02d}",
                        "dataset": dataset,
                        "split": split,
                        "family": cand["family"],
                        "candidate": cand["candidate"],
                        "reference_name": "upr_ai095_nbmix_fgtight",
                        "reference_config": rel(ref_cfg),
                        "reference_weight": rel(ref_weight),
                        "candidate_config": rel(cand["candidate_config"]),
                        "candidate_weight": rel(cand["candidate_weight"]),
                        "train_config_name": cand["train_config_name"],
                        "init_checkpoint": cand["init_checkpoint"],
                        "seed": cand["seed"],
                        "gpu": gpu,
                        "checkpoint_provenance": cand["checkpoint_provenance"],
                        "checkpoint_archive_replay": True,
                    }
                )
    manifest = {
        "tag": TAG,
        "method": "LiBRA-3D Route56 frozen-rule checkpoint-archive replay",
        "candidate_pool_protocol": (
            "Manifest generated after the frozen rule using deterministic public-family "
            "checkpoint-archive availability; checkpoint provenance is recorded and no "
            "HM/IoU values are used for manifest generation or screening."
        ),
        "prospective_limit": (
            "This is a frozen archive replay, not a claim that all candidates were newly "
            "trained after screening. It is used to stress candidate-pool transparency."
        ),
        "rule": RULE,
        "score": "-delta_novel_mass - delta_entropy + delta_abs_margin - base_to_novel_ratio - high_conf_base_flip_ratio - 0.25*disagreement_ratio",
        "forbidden_inputs": ["HM", "IoU", "query labels", "test labels", "dataset id", "split id"],
        "gpu_ids": [6, 7],
        "batch_size": 12,
        "max_val_batches": 12,
        "decision_locked_before_audit": True,
        "log_dir": str(LOG_DIR),
        "tasks": tasks,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"manifest_{TAG}.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(out), "tasks": len(tasks)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
