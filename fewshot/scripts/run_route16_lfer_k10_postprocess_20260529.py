#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PY = Path("/duqifei/duqifei/.conda/envs/pointcept/bin/python")
DIAG = ROOT / "scripts" / "diagnose_router_label_free.py"
TRAIN_TAG = os.environ.get("TRAIN_TAG", "route16_k10_baseline_guard_mixed_gpu67_20260529_run1")
TAG = os.environ.get("TAG", "route16_lfer_k10_full5_gpu67_20260529_run1")
LOG_DIR = Path(os.environ.get("LOG_DIR", str(ROOT / "logs" / "route16_lfer_k10_full5")))
DIAG_DIR = LOG_DIR / "label_free_diag_k10_even_b12"
SUMMARY = LOG_DIR / f"summary_{TAG}.txt"
DONE = LOG_DIR / f"done_{TAG}.status"
SUP_LOG = LOG_DIR / f"supervisor_{TAG}.out"
TRAIN_LOG_DIR = Path(
    os.environ.get(
        "TRAIN_LOG_DIR",
        str(ROOT / "logs" / "route16_k10_baseline_guard_mixed"),
    )
)
TRAIN_DONE = TRAIN_LOG_DIR / f"done_{TRAIN_TAG}.status"

DATASETS = ("scannet200", "scannetpp")
SPLITS = tuple(f"regis{i}" for i in range(1, 6))
METRIC_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"
)
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), "
    r"NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
)


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    with SUP_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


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
    return int(proc.returncode)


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
            "mAcc": math.nan,
            "allAcc": math.nan,
        }
    raise RuntimeError(f"no metric found in {path}")


def exp_name(dataset: str, method_slug: str, split: str) -> str:
    return f"{dataset}_k10_{method_slug}_{split}_{TRAIN_TAG}_bs12"


def guard_paths(dataset: str, split: str) -> tuple[Path, Path]:
    root = REPO / "exp" / dataset / exp_name(dataset, "rccs_guard", split)
    return root / "config.py", root / "model" / f"{split}_model_last.pth"


def wait_for_training() -> None:
    log(f"waiting for candidate training done marker: {TRAIN_DONE}")
    while True:
        if TRAIN_DONE.is_file():
            value = TRAIN_DONE.read_text(encoding="utf-8", errors="ignore").strip()
            log(f"candidate training done marker found rc={value}")
            if value != "0":
                raise RuntimeError(f"candidate training failed rc={value}")
            return
        subprocess.run(
            [
                "python3",
                str(ROOT / "scripts" / "watch_progress.py"),
                "--tag",
                TRAIN_TAG,
                "--once",
            ],
            cwd=ROOT,
            check=False,
        )
        time.sleep(60)


def ensure_candidate_outputs() -> dict[tuple[str, str, str], dict[str, float]]:
    metrics: dict[tuple[str, str, str], dict[str, float]] = {}
    missing = []
    for dataset in DATASETS:
        for split in SPLITS:
            for method, slug in (("baseline", "baseline_original"), ("v3U", "rccs_guard")):
                run_root = REPO / "exp" / dataset / exp_name(dataset, slug, split)
                test_log = run_root / "test.log"
                ckpt = run_root / "model" / f"{split}_model_last.pth"
                if not test_log.is_file() or not ckpt.is_file():
                    missing.append(str(run_root))
                    continue
                metrics[(dataset, split, method)] = metric_from_log(test_log)
    if missing:
        raise RuntimeError("missing candidate outputs: " + "; ".join(missing[:20]))
    return metrics


def make_bias(diag_path: Path, action: str, out_path: Path) -> None:
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    rows = diag["class_rows"]
    if action.startswith("CW_"):
        scale = float(action.split("_", 1)[1])
        bias = []
        for row in rows:
            margin = row.get("support_true_minus_base_margin")
            margin = 0.0 if margin is None else float(margin)
            bias.append(min(max(0.0, -margin) * scale, 2.0))
    elif action.startswith("BudgetCW_top"):
        top_k = int(action.rsplit("top", 1)[1])
        scale, cap, avg_budget = 0.50, 0.80, 0.08
        raw = []
        for idx, row in enumerate(rows):
            margin = row.get("support_true_minus_base_margin")
            margin = 0.0 if margin is None else float(margin)
            raw.append((max(0.0, -margin) * scale, idx))
        keep = {idx for _, idx in sorted(raw, reverse=True)[:top_k]}
        bias = []
        for value, idx in raw:
            bias.append(min(value, cap) if idx in keep else 0.0)
        total_budget = avg_budget * max(len(bias), 1)
        current = sum(bias)
        if current > total_budget > 0:
            shrink = total_budget / current
            bias = [x * shrink for x in bias]
    else:
        raise ValueError(action)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bias, ensure_ascii=False), encoding="utf-8")


def run_diagnostics() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [(d, s) for d in DATASETS for s in SPLITS]
    for idx, (dataset, split) in enumerate(pairs):
        gpu = "6" if idx % 2 == 0 else "7"
        config, weight = guard_paths(dataset, split)
        out_json = DIAG_DIR / f"{dataset}_{split}_{TAG}.label_free_diag.json"
        out_log = DIAG_DIR / f"{dataset}_{split}_gpu{gpu}_{TAG}.label_free_diag.out"
        if out_json.is_file():
            log(f"diag exists dataset={dataset} split={split}")
            continue
        if not config.is_file() or not weight.is_file():
            raise RuntimeError(f"missing guard config/weight for diag: {config} {weight}")
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
        env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = [
            str(PY),
            str(DIAG),
            "--config-file",
            str(config),
            "--weight",
            str(weight),
            "--output",
            str(out_json),
            "--regis-key",
            split,
            "--max-val-batches",
            "12",
            "--val-sample-mode",
            "even",
            "--num-worker",
            "4",
            "--device",
            "cuda",
            "--seed",
            "20260529",
        ]
        log(f"diag launch dataset={dataset} split={split} gpu={gpu}")
        rc = run(cmd, env, out_log)
        log(f"diag finish dataset={dataset} split={split} gpu={gpu} rc={rc}")
        if rc != 0:
            raise RuntimeError(f"diag failed: {out_log}")


def run_eval_only(metrics: dict[tuple[str, str, str], dict[str, float]]) -> None:
    actions = ("CW_0.10", "CW_0.50", "BudgetCW_top2", "BudgetCW_top3")
    for idx, (dataset, split) in enumerate((d, s) for d in DATASETS for s in SPLITS):
        gpu = "6" if idx % 2 == 0 else "7"
        config, weight = guard_paths(dataset, split)
        diag_path = DIAG_DIR / f"{dataset}_{split}_{TAG}.label_free_diag.json"
        if not diag_path.is_file():
            raise RuntimeError(f"missing diag for eval: {diag_path}")
        for action in actions:
            action_tag = action.replace(".", "p")
            save_path = REPO / "exp" / dataset / f"{dataset}_k10_lfer_{action_tag}_{split}_{TAG}_direct_bs12"
            test_log = save_path / "test.log"
            if test_log.is_file():
                metrics[(dataset, split, action)] = metric_from_log(test_log)
                log(f"eval exists dataset={dataset} split={split} action={action}")
                continue
            bias_file = LOG_DIR / "bias" / f"{dataset}_{split}_{action_tag}_{TAG}.bias.json"
            make_bias(diag_path, action, bias_file)
            out_log = LOG_DIR / f"{dataset}_{split}_gpu{gpu}_{action_tag}_{TAG}.eval.out"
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
            log(f"eval launch dataset={dataset} split={split} action={action} gpu={gpu}")
            rc = run(cmd, env, out_log)
            log(f"eval finish dataset={dataset} split={split} action={action} gpu={gpu} rc={rc}")
            if rc != 0:
                raise RuntimeError(f"eval failed: {out_log}")
            metrics[(dataset, split, action)] = metric_from_log(test_log)


def load_features(dataset: str, split: str) -> dict[str, float]:
    path = DIAG_DIR / f"{dataset}_{split}_{TAG}.label_free_diag.json"
    diag = json.loads(path.read_text(encoding="utf-8"))
    if not diag.get("label_free"):
        raise RuntimeError(f"not label-free: {path}")
    for row in diag.get("class_rows", []):
        if any("iou" in str(key).lower() or str(key).lower() == "hm" for key in row):
            raise RuntimeError(f"IoU/HM field found in clean diag class_rows: {path}")
    return {
        "base_win_ratio": float(diag["val_logit_summary"]["base_win_ratio"]),
        "support_margin_mean": float(diag["support_summary"]["support_margin_mean"]),
        "support_negative_count": float(diag["support_summary"]["support_negative_count"]),
        "sampled_batches": float(diag["val_logit_summary"]["sampled_batches"]),
        "sampled_points": float(diag["val_logit_summary"]["sampled_points"]),
    }


def choose(feat: dict[str, float]) -> str:
    base = feat["base_win_ratio"]
    supp = feat["support_margin_mean"]
    neg = feat["support_negative_count"]
    if base < 0.685:
        return "v3U"
    if supp < 1.90:
        return "BudgetCW_top2"
    if base > 0.780:
        return "CW_0.50"
    if supp > 3.25:
        return "CW_0.10"
    if supp < 2.50:
        return "v3U"
    if neg >= 5:
        return "BudgetCW_top3"
    return "CW_0.50"


def family(method: str) -> str:
    if method.startswith("BudgetCW"):
        return "BudgetCW"
    if method.startswith("CW_"):
        return "CW"
    return method


def family_rep(method: str) -> str:
    fam = family(method)
    if fam == "CW":
        return "CW_0.50"
    if fam == "BudgetCW":
        return "BudgetCW_top2"
    return method


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def replay(metrics: dict[tuple[str, str, str], dict[str, float]]) -> None:
    actions = ("baseline", "v3U", "CW_0.10", "CW_0.50", "BudgetCW_top2", "BudgetCW_top3")
    rows = []
    family_rows = []
    for dataset in DATASETS:
        for split in SPLITS:
            feat = load_features(dataset, split)
            selected = choose(feat)
            selected_family = family_rep(selected)
            available = [a for a in actions if (dataset, split, a) in metrics]
            oracle = max(available, key=lambda a: metrics[(dataset, split, a)]["HM"])
            for table_rows, method, mode in (
                (rows, selected, "exact"),
                (family_rows, selected_family, "family"),
            ):
                metric = metrics[(dataset, split, method)]
                best_metric = metrics[(dataset, split, oracle)]
                table_rows.append(
                    {
                        "mode": mode,
                        "dataset": dataset,
                        "split": split,
                        "selected_method": method,
                        "frozen5_raw_choice": selected,
                        "oracle": oracle,
                        "exact_match": method == oracle,
                        "family_match": family(method) == family(oracle),
                        "base_win_ratio": feat["base_win_ratio"],
                        "support_margin_mean": feat["support_margin_mean"],
                        "support_negative_count": feat["support_negative_count"],
                        "sampled_batches": feat["sampled_batches"],
                        "sampled_points": feat["sampled_points"],
                        "mIoU": metric["mIoU"],
                        "Base": metric["Base"],
                        "Novel": metric["Novel"],
                        "HM": metric["HM"],
                        "oracle_HM": best_metric["HM"],
                        "gap": metric["HM"] - best_metric["HM"],
                    }
                )

    def means(table_rows: list[dict]) -> dict[str, dict[str, float]]:
        out = {}
        for dataset in DATASETS:
            ds = [row for row in table_rows if row["dataset"] == dataset]
            out[dataset] = {
                "mIoU": mean(ds, "mIoU"),
                "Base": mean(ds, "Base"),
                "Novel": mean(ds, "Novel"),
                "HM": mean(ds, "HM"),
                "oracle_HM": mean(ds, "oracle_HM"),
                "gap": mean(ds, "gap"),
            }
        return out

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for name, table_rows in (("exact", rows), ("family", family_rows)):
        csv_path = LOG_DIR / f"{TAG}_{name}_table.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
            writer.writeheader()
            writer.writerows(table_rows)

    exact_means = means(rows)
    family_means = means(family_rows)
    manifest = {
        "tag": TAG,
        "train_tag": TRAIN_TAG,
        "shot": 10,
        "rule_mode": "frozen5",
        "diag_dir": str(DIAG_DIR),
        "diag_tag": TAG,
        "uses_dataset_identity": False,
        "uses_split_identity": False,
        "uses_validation_or_test_labels": False,
        "uses_iou_or_hm_for_routing": False,
        "features": [
            "base_win_ratio from unlabeled query logits",
            "support_margin_mean from standard 10-shot support labels",
            "support_negative_count from standard 10-shot support labels",
        ],
        "exact_means": exact_means,
        "family_means": family_means,
        "exact_rows": rows,
        "family_rows": family_rows,
    }
    (LOG_DIR / f"{TAG}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [TAG, "rule_mode=frozen5 shot=10", ""]
    for mode_name, table_rows, mean_table in (
        ("exact", rows, exact_means),
        ("family", family_rows, family_means),
    ):
        lines.append(f"[{mode_name}]")
        lines.append(
            f"matches exact={sum(1 for r in table_rows if r['exact_match'])}/10 "
            f"family={sum(1 for r in table_rows if r['family_match'])}/10"
        )
        for dataset in DATASETS:
            m = mean_table[dataset]
            lines.append(
                f"{dataset} mIoU={m['mIoU']:.4f} Base={m['Base']:.4f} "
                f"Novel={m['Novel']:.4f} HM={m['HM']:.4f} "
                f"oracleHM={m['oracle_HM']:.4f} gap={m['gap']:+.4f}"
            )
        for row in table_rows:
            lines.append(
                f"{row['dataset']} {row['split']} choose={row['selected_method']} "
                f"raw={row['frozen5_raw_choice']} HM={row['HM']:.4f} "
                f"oracle={row['oracle']} gap={row['gap']:+.4f} "
                f"base_win={row['base_win_ratio']:.4f} "
                f"support_margin={row['support_margin_mean']:.4f} "
                f"support_neg={int(row['support_negative_count'])}"
            )
        lines.append("")
    lines.append(f"WROTE {LOG_DIR / (TAG + '_exact_table.csv')}")
    lines.append(f"WROTE {LOG_DIR / (TAG + '_family_table.csv')}")
    lines.append(f"WROTE {LOG_DIR / (TAG + '_manifest.json')}")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(SUMMARY.read_text(encoding="utf-8"))


def write_shot_curve_placeholder() -> None:
    # Filled after replay with the k10 means; 1/5-shot values are current audited summaries.
    path = LOG_DIR / f"{TAG}_shot_curve_context.json"
    context = {
        "note": "1-shot and 5-shot values are current audited summaries; k10 values are in manifest after replay.",
        "shot_1": {
            "scannet200": {"baseline_HM": 0.4011, "lfer_HM": 0.3435},
            "scannetpp": {"baseline_HM": 0.2726, "lfer_HM": 0.2526},
        },
        "shot_5": {
            "scannet200": {"lfer_exact_HM": 0.4472, "lfer_family_HM": 0.4469},
            "scannetpp": {"lfer_exact_HM": 0.3274, "lfer_family_HM": 0.3274},
        },
    }
    path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if SUP_LOG.exists():
        SUP_LOG.unlink()
    if DONE.exists():
        DONE.unlink()
    try:
        wait_for_training()
        metrics = ensure_candidate_outputs()
        run_diagnostics()
        run_eval_only(metrics)
        replay(metrics)
        write_shot_curve_placeholder()
    except Exception as exc:
        log(f"FAILED: {exc}")
        DONE.write_text("1\n", encoding="utf-8")
        raise
    DONE.write_text("0\n", encoding="utf-8")
    log(f"done marker written rc=0 path={DONE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
