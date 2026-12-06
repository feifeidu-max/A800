#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path


FORMAL = Path("/duqifei/duqifei/fewshot/results/hop3d_formal_repair_20260701")
LIBRA_REVISED = Path("/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626/revised_20260630")
GW_DIR = Path("/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def f4(value: float) -> str:
    return f"{value:.4f}"


def f6(value: float) -> str:
    return f"{value:.6f}"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def pp(value: float) -> str:
    return f"{value * 100:.2f}pp"


def mean_std(rows: list[dict[str, str]], key: str) -> tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    return statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0


def main() -> None:
    metrics = read_csv(FORMAL / "metrics_hop3d_per_split.csv")
    costs = read_csv(FORMAL / "gpu_hours_hop3d_formal.csv")

    official = [
        r
        for r in metrics
        if r["dataset"] == "ScanNet200"
        and r["shot"] == "5"
        and r["w_orth"] == "0.1"
        and r["status"].startswith("completed")
    ]
    official = sorted(official, key=lambda r: r["split"])
    probe_w0 = next(r for r in metrics if r["split"] == "regis1" and r["w_orth"] == "0.0")
    official_regis1 = next(r for r in official if r["split"] == "regis1")

    means = {k: mean_std(official, k) for k in ["miou", "base_iou", "novel_iou", "hm_iou"]}

    phase1_cost = sum(
        float(r["gpu_hours"]) for r in costs if r["phase"] == "phase1" and r["status"] == "completed"
    )
    official_phase2_rows = [
        r
        for r in costs
        if r["phase"] == "phase2" and r["w_orth"] == "0.1" and r["status"].startswith("completed")
    ]
    official_phase2_full5_cost = sum(float(r["gpu_hours"]) for r in official_phase2_rows)
    official_phase2_mean_cost = official_phase2_full5_cost / len(official_phase2_rows)
    regis1_w01_cost = float(
        next(r for r in costs if r["phase"] == "phase2" and r["split"] == "regis1" and r["w_orth"] == "0.1" and r["status"].startswith("completed"))["gpu_hours"]
    )
    regis1_w0_cost = float(
        next(r for r in costs if r["phase"] == "phase2" and r["split"] == "regis1" and r["w_orth"] == "0.0" and r["status"].startswith("completed"))["gpu_hours"]
    )
    regis1_mean_two_probe_cost = (regis1_w01_cost + regis1_w0_cost) / 2
    regis1_est_5config = 5 * regis1_mean_two_probe_cost
    full5_est_5config = 5 * official_phase2_full5_cost
    end_to_end_default_full5 = phase1_cost + official_phase2_full5_cost
    end_to_end_est_5config_full5 = phase1_cost + full5_est_5config
    relative_time_diff = abs(regis1_w01_cost - regis1_w0_cost) / regis1_mean_two_probe_cost

    libra_hm = 0.4280
    libra_base = 0.6648
    libra_novel = 0.3156
    libra_miou = 0.3891
    libra_cost = 6.697500
    libra_c05_hm = 0.4313
    libra_c05_note = "diagnostic only; short-route selected c05 but final frozen gate fell back to reference"

    if LIBRA_REVISED.exists():
        revised_metrics = read_csv(LIBRA_REVISED / "metrics_per_split_revised.csv")
        fallback = next((r for r in revised_metrics if r.get("角色") == "冻结部署"), None)
        selected = next((r for r in revised_metrics if "短路由选中" in r.get("角色", "")), None)
        if fallback:
            libra_miou = float(fallback["mIoU"])
            libra_base = float(fallback["Base"])
            libra_novel = float(fallback["Novel"])
            libra_hm = float(fallback["HM"])
        if selected:
            libra_c05_hm = float(selected["HM"])
        revised_costs = read_csv(LIBRA_REVISED / "gpu_hours_revised.csv")
        short = sum(float(r["GPU小时"]) for r in revised_costs if r.get("成本类型") == "实测_短训")
        cont = sum(float(r["GPU小时"]) for r in revised_costs if r.get("成本类型") == "实测_续训")
        if short and cont:
            libra_cost = short + cont

    route32_hm = 0.4242
    paper_hm = 0.4312
    hop3d_full5_hm = means["hm_iou"][0]

    cost_rows = [
        {
            "item": "phase1_formal_cost",
            "value": f6(phase1_cost),
            "unit": "GPU-hours",
            "formula_or_source": "formal Phase-1 elapsed * 4 GPUs",
            "status": "measured",
        },
        {
            "item": "phase2_regis1_worth0p1_cost",
            "value": f6(regis1_w01_cost),
            "unit": "GPU-hours",
            "formula_or_source": "official default w_orth=0.1 regis1 measured",
            "status": "measured_bs8_fallback",
        },
        {
            "item": "phase2_regis1_worth0_cost",
            "value": f6(regis1_w0_cost),
            "unit": "GPU-hours",
            "formula_or_source": "w_orth=0 regis1 time probe measured",
            "status": "measured_bs8_fallback_probe",
        },
        {
            "item": "phase2_regis1_mean_single_config_cost",
            "value": f6(regis1_mean_two_probe_cost),
            "unit": "GPU-hours",
            "formula_or_source": "(regis1 w_orth=0.1 + regis1 w_orth=0) / 2",
            "status": "estimated_from_two_measured_regis1_runs",
        },
        {
            "item": "phase2_regis1_estimated_5_config_sweep_cost",
            "value": f6(regis1_est_5config),
            "unit": "GPU-hours",
            "formula_or_source": "5 * phase2_regis1_mean_single_config_cost",
            "status": "estimated_conventional_sweep_regis1",
        },
        {
            "item": "phase2_official_default_full5_cost",
            "value": f6(official_phase2_full5_cost),
            "unit": "GPU-hours",
            "formula_or_source": "sum measured w_orth=0.1 phase2 cost over regis1-regis5",
            "status": "measured_bs8_fallback",
        },
        {
            "item": "phase2_official_default_mean_per_split_cost",
            "value": f6(official_phase2_mean_cost),
            "unit": "GPU-hours",
            "formula_or_source": "phase2_official_default_full5_cost / 5",
            "status": "measured_bs8_fallback",
        },
        {
            "item": "phase2_full5_estimated_5_config_sweep_cost",
            "value": f6(full5_est_5config),
            "unit": "GPU-hours",
            "formula_or_source": "5 * phase2_official_default_full5_cost",
            "status": "estimated_conventional_sweep_full5",
        },
        {
            "item": "end_to_end_official_default_full5_cost",
            "value": f6(end_to_end_default_full5),
            "unit": "GPU-hours",
            "formula_or_source": "phase1_formal_cost + phase2_official_default_full5_cost",
            "status": "measured_bs8_fallback",
        },
        {
            "item": "end_to_end_estimated_5_config_full5_cost",
            "value": f6(end_to_end_est_5config_full5),
            "unit": "GPU-hours",
            "formula_or_source": "phase1_formal_cost + phase2_full5_estimated_5_config_sweep_cost",
            "status": "estimated_conventional_sweep_full5",
        },
        {
            "item": "relative_time_difference_w0p1_vs_w0_regis1",
            "value": f6(relative_time_diff),
            "unit": "ratio",
            "formula_or_source": "abs(cost_w0p1 - cost_w0) / mean_cost",
            "status": "diagnostic",
        },
    ]
    write_csv(
        FORMAL / "hop3d_cost_estimation.csv",
        cost_rows,
        ["item", "value", "unit", "formula_or_source", "status"],
    )

    comparison_rows = [
        {
            "scope": "ScanNet200 5-shot full5",
            "comparison": "HOP3D official default vs Route32 local GFS-VL baseline",
            "method_A": "HOP3D official default w_orth=0.1 bs8 fallback",
            "A_HM": f4(hop3d_full5_hm),
            "A_GPU_hours": f6(end_to_end_default_full5),
            "method_B": "Route32 local GFS-VL baseline bs12",
            "B_HM": f4(route32_hm),
            "B_GPU_hours": "",
            "HM_delta_A_minus_B": f6(hop3d_full5_hm - route32_hm),
            "saving_ratio_A_vs_B": "",
            "result_role": "formal_full5_precision",
            "notes": "Route32 is the valid local baseline; old baseline_original records are invalid.",
        },
        {
            "scope": "ScanNet200 5-shot full5",
            "comparison": "HOP3D official default vs paper GFS-VL reference",
            "method_A": "HOP3D official default w_orth=0.1 bs8 fallback",
            "A_HM": f4(hop3d_full5_hm),
            "A_GPU_hours": f6(end_to_end_default_full5),
            "method_B": "GFS-VL paper reference",
            "B_HM": f4(paper_hm),
            "B_GPU_hours": "",
            "HM_delta_A_minus_B": f6(hop3d_full5_hm - paper_hm),
            "saving_ratio_A_vs_B": "",
            "result_role": "external_reference",
            "notes": "Paper value is background reference, not the local baseline.",
        },
        {
            "scope": "ScanNet200 5-shot regis1",
            "comparison": "LiBRA frozen deployment vs HOP3D official default single config",
            "method_A": "LiBRA frozen deployment/reference fallback",
            "A_HM": f4(libra_hm),
            "A_GPU_hours": f6(libra_cost),
            "method_B": "HOP3D official default w_orth=0.1 bs8 fallback",
            "B_HM": f4(float(official_regis1["hm_iou"])),
            "B_GPU_hours": f6(regis1_w01_cost),
            "HM_delta_A_minus_B": f6(libra_hm - float(official_regis1["hm_iou"])),
            "saving_ratio_A_vs_B": f6(1 - libra_cost / regis1_w01_cost),
            "result_role": "same_split_deployable_cost_comparison",
            "notes": "LiBRA cost is deployable candidate-selection cost; shared reference/upstream costs are reported separately.",
        },
        {
            "scope": "ScanNet200 5-shot regis1",
            "comparison": "LiBRA frozen deployment vs estimated HOP3D five-config sweep",
            "method_A": "LiBRA frozen deployment/reference fallback",
            "A_HM": f4(libra_hm),
            "A_GPU_hours": f6(libra_cost),
            "method_B": "HOP3D conventional five-config sweep estimate",
            "B_HM": f4(float(official_regis1["hm_iou"])),
            "B_GPU_hours": f6(regis1_est_5config),
            "HM_delta_A_minus_B": f6(libra_hm - float(official_regis1["hm_iou"])),
            "saving_ratio_A_vs_B": f6(1 - libra_cost / regis1_est_5config),
            "result_role": "same_split_candidate_selection_efficiency",
            "notes": "HOP3D sweep cost is estimated from measured w_orth=0.1 and w_orth=0 regis1 runs; not an exhaustive-best precision claim.",
        },
        {
            "scope": "ScanNet200 5-shot regis1",
            "comparison": "LiBRA short-route selected c05 diagnostic vs HOP3D official default",
            "method_A": "LiBRA c05 selected diagnostic",
            "A_HM": f4(libra_c05_hm),
            "A_GPU_hours": "",
            "method_B": "HOP3D official default w_orth=0.1 bs8 fallback",
            "B_HM": f4(float(official_regis1["hm_iou"])),
            "B_GPU_hours": f6(regis1_w01_cost),
            "HM_delta_A_minus_B": f6(libra_c05_hm - float(official_regis1["hm_iou"])),
            "saving_ratio_A_vs_B": "",
            "result_role": "diagnostic_only",
            "notes": libra_c05_note,
        },
    ]

    gw_note = ""
    if (GW_DIR / "four_setting_summary.csv").exists():
        gw_rows = read_csv(GW_DIR / "four_setting_summary.csv")
        gw_s200_k5 = next((r for r in gw_rows if r["dataset"] == "ScanNet200" and r["shot"] == "5"), None)
        if gw_s200_k5:
            comparison_rows.append(
                {
                    "scope": "ScanNet200 5-shot regis1",
                    "comparison": "LiBRA frozen deployment vs GW-PTv3 H-search",
                    "method_A": "LiBRA frozen deployment/reference fallback",
                    "A_HM": gw_s200_k5["LiBRA_HM"],
                    "A_GPU_hours": gw_s200_k5["LiBRA_GPU_hours"],
                    "method_B": "GW-PTv3 exhaustive H-search",
                    "B_HM": gw_s200_k5["GW_exhaustive_best_HM"],
                    "B_GPU_hours": gw_s200_k5["GW_exhaustive_GPU_hours"],
                    "HM_delta_A_minus_B": gw_s200_k5["HM_gap_LiBRA_minus_GW_best"],
                    "saving_ratio_A_vs_B": gw_s200_k5["GPU_hour_saving"],
                    "result_role": "gw_supplementary_regis1_only",
                    "notes": "GW result is not full5; it supports only a regis1 stage comparison.",
                }
            )
            gw_note = (
                f"GW-PTv3 的同目录补充结果显示 ScanNet200 5-shot regis1 上 LiBRA HM={gw_s200_k5['LiBRA_HM']}，"
                f"GW H-search best HM={gw_s200_k5['GW_exhaustive_best_HM']}，节省 GPU-hour={gw_s200_k5['GPU_hour_saving']}。"
            )

    write_csv(
        FORMAL / "comparison_summary.csv",
        comparison_rows,
        [
            "scope",
            "comparison",
            "method_A",
            "A_HM",
            "A_GPU_hours",
            "method_B",
            "B_HM",
            "B_GPU_hours",
            "HM_delta_A_minus_B",
            "saving_ratio_A_vs_B",
            "result_role",
            "notes",
        ],
    )

    manifest = json.loads((FORMAL / "candidate_manifest_hop3d_formal.json").read_text(encoding="utf-8"))
    manifest["updated_at"] = "2026-07-04"
    manifest["formal_result_status"] = "completed"
    manifest["official_default"] = {
        "w_orth": 0.1,
        "precision": "measured over ScanNet200 5-shot regis1-regis5",
        "batch_size_note": "official bs16 failed with CUDA OOM; precision uses bs8 fallback",
        "full5_hm_mean": f6(hop3d_full5_hm),
        "full5_phase2_gpu_hours": f6(official_phase2_full5_cost),
    }
    manifest["measured_plan"] = [
        {
            "w_orth": 0.1,
            "status": "measured_official_default_regis1_to_regis5",
            "role": "main precision and cost",
        },
        {
            "w_orth": 0,
            "status": "measured_probe_regis1_only",
            "role": "cost stability probe; not official precision",
        },
        {"w_orth": 0.5, "status": "not_run_cost_estimated_only"},
        {"w_orth": 2, "status": "not_run_cost_estimated_only"},
        {"w_orth": 10, "status": "not_run_cost_estimated_only"},
    ]
    (FORMAL / "candidate_manifest_hop3d_formal.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    split_table = "\n".join(
        [
            "| split | mIoU | Base | Novel | HM | cost role |",
            "|---|---:|---:|---:|---:|---|",
            *[
                f"| {r['split']} | {float(r['miou']):.4f} | {float(r['base_iou']):.4f} | {float(r['novel_iou']):.4f} | {float(r['hm_iou']):.4f} | official w_orth=0.1 |"
                for r in official
            ],
            f"| mean | {means['miou'][0]:.4f} | {means['base_iou'][0]:.4f} | {means['novel_iou'][0]:.4f} | {means['hm_iou'][0]:.4f} | full5 mean |",
            f"| std | {means['miou'][1]:.4f} | {means['base_iou'][1]:.4f} | {means['novel_iou'][1]:.4f} | {means['hm_iou'][1]:.4f} | sample std |",
        ]
    )

    cost_table = "\n".join(
        [
            "| item | GPU-hours | status |",
            "|---|---:|---|",
            f"| Formal Phase-1 | {phase1_cost:.4f} | measured |",
            f"| Phase-2 regis1 official w_orth=0.1 | {regis1_w01_cost:.4f} | measured bs8 fallback |",
            f"| Phase-2 regis1 probe w_orth=0 | {regis1_w0_cost:.4f} | measured probe |",
            f"| Phase-2 regis1 estimated five-config sweep | {regis1_est_5config:.4f} | estimated |",
            f"| Phase-2 official default full5 | {official_phase2_full5_cost:.4f} | measured |",
            f"| Phase-2 full5 estimated five-config sweep | {full5_est_5config:.4f} | estimated |",
            f"| End-to-end official default full5 | {end_to_end_default_full5:.4f} | measured Phase-1 + measured default full5 |",
            f"| End-to-end estimated five-config full5 | {end_to_end_est_5config_full5:.4f} | measured Phase-1 + estimated sweep |",
        ]
    )

    final_hop3d = f"""# HOP3D formal repair report

生成时间：2026-07-04

## 结论

本轮已经完成 HOP3D formal repair 的 ScanNet200 5-shot full5 正式修复实验。正式 Phase-1、gradient basis、Phase-2 regis1-regis5 均来自新训练，不再使用 smoke Phase-1 checkpoint。官方默认 `w_orth=0.1` 在本机四卡上 `bs16` OOM，因此正式精度采用 `bs8 fallback`；这一点会影响与论文官方数值的绝对可比性，必须在论文或报告中主动说明。

HOP3D official default full5 平均结果为：

- mIoU={means['miou'][0]:.4f} ± {means['miou'][1]:.4f}
- Base={means['base_iou'][0]:.4f} ± {means['base_iou'][1]:.4f}
- Novel={means['novel_iou'][0]:.4f} ± {means['novel_iou'][1]:.4f}
- HM={means['hm_iou'][0]:.4f} ± {means['hm_iou'][1]:.4f}

相对当前有效本地 GFS-VL Route32 baseline HM={route32_hm:.4f}，HOP3D full5 HM 提升 {pp(hop3d_full5_hm - route32_hm)}。相对 GFS-VL paper reference HM={paper_hm:.4f}，提升 {pp(hop3d_full5_hm - paper_hm)}。旧的 `baseline_original full5` 仍应标记为错误 batch size 下的 invalid 数据，不得用于对比。

## Full5 metrics

{split_table}

`w_orth=0` 只作为 regis1 时间探针：regis1 mIoU={float(probe_w0['miou']):.4f}, Base={float(probe_w0['base_iou']):.4f}, Novel={float(probe_w0['novel_iou']):.4f}, HM={float(probe_w0['hm_iou']):.4f}。它不能被写成 HOP3D exhaustive best，也不能作为主精度。

## Cost accounting

{cost_table}

regis1 的 `w_orth=0.1` 与 `w_orth=0` 两次完整 Phase-2 训练耗时差异为 {pct(relative_time_diff)}，支持“只改变 `w_orth` 时训练成本近似固定”的估算假设。五配置成本仍是估算，不是实际完成 exhaustive search。

## Provenance

- Formal result dir: `{FORMAL}`
- Metrics: `metrics_hop3d_per_split.csv`
- Costs: `gpu_hours_hop3d_formal.csv`
- Provenance: `result_provenance_hop3d.csv`
- Manifest: `candidate_manifest_hop3d_formal.json`
- Logs: `logs_formal/`

所有完成的正式任务均有 `.exit=0` 和 `.end` 标记；`bs16` 探针有 `.exit=1`，原因是 CUDA OOM，已单独保留为可审计失败记录。
"""

    (FORMAL / "final_report_hop3d_formal.md").write_text(final_hop3d, encoding="utf-8")

    comparison_table = "\n".join(
        [
            "| scope | A | A HM | A GPU-h | B | B HM | B GPU-h | delta | saving | role |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
            *[
                f"| {r['scope']} | {r['method_A']} | {r['A_HM']} | {r['A_GPU_hours']} | {r['method_B']} | {r['B_HM']} | {r['B_GPU_hours']} | {r['HM_delta_A_minus_B']} | {r['saving_ratio_A_vs_B']} | {r['result_role']} |"
                for r in comparison_rows
            ],
        ]
    )

    final_compare = f"""# HOP3D / LiBRA / GW comparison update

生成时间：2026-07-04

## 阻塞等待诊断

训练已经结束但旧阻塞没有及时返回，主要不是远程训练仍在运行，而是等待策略和日志协议不完全匹配：

1. 旧等待命令使用了很长的 `--interval 3600`，任务结束后最多还会睡接近一小时。
2. HOP3D launcher 写的是 `{{tag}}.exit` 和 `{{tag}}.end`，而早期等待逻辑主要按 GFS-VL 的 `done_{{tag}}.status`、summary 和 test final 判断。
3. 如果没有显式传入 `--repo /duqifei/duqifei/fewshot/HOP3D`，等待脚本会默认去 `gfs-vl-rcpl-incremental-exp` 找 `train.log`，可能误以为没有训练进度。
4. 全目录 OOM 扫描会扫到旧 bs16 OOM 日志，因此正式 HOP3D 等待应加 `--no-oom-scan-all-log-dir`，只看当前 tag。

已用正确参数复测：`--repo /duqifei/duqifei/fewshot/HOP3D --log-dir {FORMAL}/logs_formal --gpu-ids 4,5,6,7 --no-oom-scan-all-log-dir` 可以立即识别 `state=completed` 并退出。

后续推荐等待命令保持 10 分钟级长等待，而不是 1 小时级睡眠：

```bash
python scripts/wait_remote_experiment.py --host 800 --tag <tag> \\
  --root /duqifei/duqifei/fewshot \\
  --repo /duqifei/duqifei/fewshot/HOP3D \\
  --log-dir {FORMAL}/logs_formal \\
  --gpu-ids 4,5,6,7 --interval 600 \\
  --require-seen-gpu-active --require-all-gpus-active \\
  --require-train-log-progress --no-oom-scan-all-log-dir
```

## Main comparison

{comparison_table}

## Interpretation

正式 HOP3D full5 精度很强：ScanNet200 5-shot HM={hop3d_full5_hm:.4f}，比本地 Route32 GFS-VL baseline 高 {pp(hop3d_full5_hm - route32_hm)}。但 HOP3D 在候选配置选择上成本很高：regis1 单个官方配置 Phase-2 已经是 {regis1_w01_cost:.2f} GPU-hours，五配置搜索估算为 {regis1_est_5config:.2f} GPU-hours。

LiBRA 在同一 ScanNet200 5-shot regis1 的可部署 frozen setting 下，HM={libra_hm:.4f}，比正式 HOP3D regis1 HM={float(official_regis1['hm_iou']):.4f} 低 {pp(float(official_regis1['hm_iou']) - libra_hm)}；但候选选择成本为 {libra_cost:.2f} GPU-hours，相对 HOP3D 单配置节省 {pct(1 - libra_cost / regis1_w01_cost)}，相对传统五配置搜索节省 {pct(1 - libra_cost / regis1_est_5config)}。因此当前最稳妥的表述是：LiBRA 的优势是预算路由效率，精度接近但不超过正式 HOP3D official default。

LiBRA short-route selected c05 的 HM={libra_c05_hm:.4f} 只能作为 diagnostic evidence；它不是 frozen deployment 主结果，因为最终 gate 回退到 reference fallback。

{gw_note}

## What should not be claimed

- 不要再使用 smoke Phase-1 的 HOP3D 数值作为正式精度。
- 不要把 `w_orth=0` regis1 探针写成 HOP3D exhaustive best。
- 不要把估算五配置成本写成实测 exhaustive search。
- 不要把 LiBRA c05 diagnostic 当成正式 frozen deployment。
- 不要使用旧 `baseline_original full5` 作为 GFS-VL baseline。
"""

    (FORMAL / "final_report_comparison_updated.md").write_text(final_compare, encoding="utf-8")
    (FORMAL / "wait_blocking_diagnosis_20260704.md").write_text(
        final_compare.split("## Main comparison")[0].rstrip() + "\n", encoding="utf-8"
    )

    print("updated", FORMAL / "hop3d_cost_estimation.csv")
    print("updated", FORMAL / "comparison_summary.csv")
    print("updated", FORMAL / "candidate_manifest_hop3d_formal.json")
    print("updated", FORMAL / "final_report_hop3d_formal.md")
    print("updated", FORMAL / "final_report_comparison_updated.md")
    print("updated", FORMAL / "wait_blocking_diagnosis_20260704.md")


if __name__ == "__main__":
    main()
