#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
OUT = ROOT / "results" / "gw_ptv3_libra_compare_20260627"
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)
H_GRID = [100, 150, 180, 250, 400]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tail(path: Path, limit: int = 2_000_000) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    return data[-limit:]


def parse_gw(dataset: str, shot: int, run_date: str) -> tuple[list[dict[str, object]], dict[str, object] | None, float | None]:
    rows: list[dict[str, object]] = []
    total_gpu_hours = 0.0
    for h in H_GRID:
        tag = f"gwptv3_{dataset}_k{shot}_regis1_H{h}_full_{run_date}_run1"
        log = REPO / "exp" / dataset / tag / "train.log"
        text = tail(log)
        matches = FINAL_RE.findall(text)
        stamps = []
        for line in text.splitlines():
            m = re.match(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", line)
            if m:
                stamps.append(m.group(1))
        elapsed_sec = ""
        gpu_hours = ""
        if stamps:
            elapsed_sec = (
                datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
                - datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")
            ).total_seconds()
            gpu_hours = float(elapsed_sec) / 3600.0
            total_gpu_hours += gpu_hours
        row: dict[str, object] = {
            "method": "GW-PTv3 adapted baseline",
            "dataset": dataset,
            "shot": shot,
            "split": "regis1",
            "candidate": f"H{h}",
            "H": h,
            "tag": tag,
            "train_log": str(log),
            "elapsed_sec": elapsed_sec,
            "gpu_hours": gpu_hours,
            "status": "completed" if matches else ("running_or_missing" if log.is_file() else "missing"),
        }
        if matches:
            m_iou, base, novel, hm = [float(x) for x in matches[-1]]
            row.update({"mIoU": m_iou, "Base": base, "Novel": novel, "HM": hm})
        rows.append(row)
    completed = [r for r in rows if r["status"] == "completed"]
    if len(completed) != len(H_GRID):
        return rows, None, None
    best = max(completed, key=lambda r: float(r["HM"]))
    return rows, best, total_gpu_hours


def libra_final(result_dir: str) -> dict[str, str] | None:
    rows = read_csv(OUT / result_dir / "final_metrics.csv")
    return rows[0] if rows else None


def libra_cost(result_dir: str) -> dict[str, str] | None:
    rows = read_csv(OUT / result_dir / "cost_accounting.csv")
    for row in rows:
        if row.get("scope") == "summary":
            return row
    return None


def gw_scannet200_k1() -> tuple[list[dict[str, object]], dict[str, object] | None, float | None]:
    # Historical ScanNet200 k1 used 20260629 tags from the completed formal run.
    return parse_gw("scannet200", 1, "20260629")


def main() -> int:
    gw_rows_all: list[dict[str, object]] = []
    missing: list[str] = []

    audit_rows = read_csv(OUT / "scannet200_5shot_regis_selection_audit.csv")
    selected_200_k5 = next((r for r in audit_rows if r.get("selection_status") == "selected_best_observed"), None)
    if not selected_200_k5:
        missing.append("ScanNet200 5-shot selection audit selected row")

    libra_200_k1 = libra_final("libra_frozen_scannet200_k1_regis1")
    cost_200_k1 = libra_cost("libra_frozen_scannet200_k1_regis1")
    if not libra_200_k1:
        missing.append("ScanNet200 1-shot LiBRA final")
    gw_200_k1_rows, gw_200_k1_best, gw_200_k1_hours = gw_scannet200_k1()
    gw_rows_all.extend(gw_200_k1_rows)
    if not gw_200_k1_best:
        missing.append("ScanNet200 1-shot GW H-grid complete")

    libra_pp_k5 = libra_final("libra_frozen_scannetpp_k5_regis1")
    cost_pp_k5 = libra_cost("libra_frozen_scannetpp_k5_regis1")
    if not libra_pp_k5:
        missing.append("ScanNet++ 5-shot LiBRA final")
    gw_pp_k5_rows, gw_pp_k5_best, gw_pp_k5_hours = parse_gw("scannetpp", 5, "20260630")
    gw_rows_all.extend(gw_pp_k5_rows)
    if not gw_pp_k5_best:
        missing.append("ScanNet++ 5-shot GW H-grid complete")

    libra_pp_k1 = libra_final("libra_frozen_scannetpp_k1_regis1")
    cost_pp_k1 = libra_cost("libra_frozen_scannetpp_k1_regis1")
    if not libra_pp_k1:
        missing.append("ScanNet++ 1-shot LiBRA final")
    gw_pp_k1_rows, gw_pp_k1_best, gw_pp_k1_hours = parse_gw("scannetpp", 1, "20260630")
    gw_rows_all.extend(gw_pp_k1_rows)
    if not gw_pp_k1_best:
        missing.append("ScanNet++ 1-shot GW H-grid complete")

    write_csv(OUT / "gw_metrics_per_candidate_formal_single_split.csv", gw_rows_all)

    setting_rows: list[dict[str, object]] = []
    if selected_200_k5:
        setting_rows.append(
            {
                "dataset": "ScanNet200",
                "shot": 5,
                "selected_regis": selected_200_k5["regis"],
                "regis_selection_policy": "best observed among already completed splits",
                "result_role": selected_200_k5["result_role"],
                "LiBRA_HM": selected_200_k5["LiBRA frozen HM"],
                "LiBRA_Base": selected_200_k5["LiBRA frozen Base"],
                "LiBRA_Novel": selected_200_k5["LiBRA frozen Novel"],
                "LiBRA_mIoU": selected_200_k5["LiBRA frozen mIoU"],
                "LiBRA_GPU_hours": selected_200_k5["LiBRA GPU-hours"],
                "GW_default_HM": selected_200_k5["GW default HM"],
                "GW_exhaustive_best_HM": selected_200_k5["GW exhaustive best HM"],
                "GW_best_H": selected_200_k5["GW best H"],
                "GW_exhaustive_GPU_hours": selected_200_k5["GW exhaustive GPU-hours"],
                "HM_gap_LiBRA_minus_GW_best": f"{float(selected_200_k5['LiBRA frozen HM']) - float(selected_200_k5['GW exhaustive best HM']):.4f}",
                "GPU_hour_saving": f"{1 - float(selected_200_k5['LiBRA GPU-hours']) / float(selected_200_k5['GW exhaustive GPU-hours']):.4f}",
            }
        )

    def add_formal(dataset_label: str, shot: int, libra: dict[str, str] | None, cost: dict[str, str] | None, gw_best, gw_hours):
        if not libra or not cost or not gw_best or gw_hours is None:
            return
        libra_hours = float(cost.get("C_deploy_gpu_hours") or 0.0)
        setting_rows.append(
            {
                "dataset": dataset_label,
                "shot": shot,
                "selected_regis": "regis1",
                "regis_selection_policy": "prospectively fixed regis1",
                "result_role": "formal_frozen_single_split",
                "LiBRA_HM": libra["HM"],
                "LiBRA_Base": libra["Base"],
                "LiBRA_Novel": libra["Novel"],
                "LiBRA_mIoU": libra["mIoU"],
                "LiBRA_GPU_hours": f"{libra_hours:.6f}",
                "GW_default_HM": "",
                "GW_exhaustive_best_HM": f"{float(gw_best['HM']):.4f}",
                "GW_best_H": gw_best["H"],
                "GW_exhaustive_GPU_hours": f"{float(gw_hours):.6f}",
                "HM_gap_LiBRA_minus_GW_best": f"{float(libra['HM']) - float(gw_best['HM']):.4f}",
                "GPU_hour_saving": f"{1 - libra_hours / float(gw_hours):.4f}" if gw_hours else "",
                "deployed_candidate_id": libra["deployed_candidate_id"],
                "deployed_action": libra["deployed_action"],
                "deployed_source": libra["deployed_source"],
            }
        )

    add_formal("ScanNet200", 1, libra_200_k1, cost_200_k1, gw_200_k1_best, gw_200_k1_hours)
    add_formal("ScanNet++", 5, libra_pp_k5, cost_pp_k5, gw_pp_k5_best, gw_pp_k5_hours)
    add_formal("ScanNet++", 1, libra_pp_k1, cost_pp_k1, gw_pp_k1_best, gw_pp_k1_hours)

    write_csv(OUT / "four_setting_summary.csv", setting_rows)
    write_csv(OUT / "gw_comparison_per_setting.csv", setting_rows)
    write_csv(OUT / "formal_single_split_results.csv", [r for r in setting_rows if r["result_role"] == "formal_frozen_single_split"])
    write_csv(OUT / "retrospective_results.csv", [r for r in setting_rows if r["result_role"] != "formal_frozen_single_split"])

    report = [
        "# frozen LiBRA-3D vs GW-PTv3 单 split 验证报告",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 完成状态",
    ]
    if missing:
        report.append("")
        report.append("当前仍未完成，缺少以下证据：")
        for item in missing:
            report.append(f"- {item}")
        report.append("")
        report.append("注意：本文件当前只是进度快照，不可作为最终实验报告引用。待上述缺失项全部清零后，需要重新运行汇总器生成最终版。")
    else:
        report.append("")
        report.append("四个 setting 的 LiBRA 与 GW-PTv3 对照均已完成。")
    report.extend(
        [
            "",
            "## 主表",
            "",
            "| Dataset | Shot | Role | LiBRA HM | GW best HM | Gap | LiBRA GPU-h | GW GPU-h | Saving |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in setting_rows:
        report.append(
            f"| {r['dataset']} | {r['shot']} | {r['result_role']} | {r['LiBRA_HM']} | "
            f"{r['GW_exhaustive_best_HM']} | {r['HM_gap_LiBRA_minus_GW_best']} | "
            f"{r['LiBRA_GPU_hours']} | {r['GW_exhaustive_GPU_hours']} | {r['GPU_hour_saving']} |"
        )
    report.extend(
        [
            "",
            "## 解释边界",
            "",
            "本实验采用每个 dataset/shot 设置一个 registration split。ScanNet200 5-shot 是已完成 splits 中的 retrospective best-case；其余三个设置为预先固定 regis1 的 formal frozen single split。该验证用于比较 setting-level 精度与候选选择成本，不证明跨 registration split 稳定性或 full5 泛化。",
            "",
            "LiBRA-3D 结果均使用 frozen protocol，Novel-Contraction Veto 关闭；任何 posthoc/veto 结果不进入主表。",
        ]
    )
    (OUT / "final_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    status = {"missing": missing, "rows": len(setting_rows), "report": str(OUT / "final_validation_report.md")}
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
