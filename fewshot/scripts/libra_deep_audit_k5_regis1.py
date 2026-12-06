#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
OUT = ROOT / "results" / "hop3d_libra_compare_20260626"
META = ROOT / "outputs" / "meta_router" / "active_5ep20ep"
EXP = ROOT / "gfs-vl-rcpl-incremental-exp" / "exp" / "scannet200"


def rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return {}


def find_metrics_in_text(text: str) -> dict[str, str]:
    pats = [
        r"Final mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)",
        r"Val result: mIoU/Base_IoU/Novel_IoU/HM_IoU\s+([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)",
    ]
    for pat in pats:
        ms = re.findall(pat, text)
        if ms:
            miou, base, novel, hm = ms[-1]
            return {"mIoU": miou, "Base": base, "Novel": novel, "HM": hm}
    return {}


def find_metric_file(d: Path) -> tuple[dict[str, str], str]:
    candidates = []
    if d.exists():
        candidates += list(d.rglob("test.log"))
        candidates += list(d.rglob("train.log"))
        candidates += list(d.rglob("*.out"))
    for p in candidates:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = find_metrics_in_text(txt)
        if m:
            return m, str(p)
    return {}, ""


def main() -> int:
    queue = rows(META / "active_5ep20ep_queue.csv")
    usable = rows(META / "all_usable_96.csv") + rows(META / "meta_candidates_augmented.csv")
    by_id: dict[str, dict[str, str]] = {}
    for r in usable:
        cid = r.get("candidate_id", "")
        if cid.startswith("k5_scannet200_regis1_"):
            by_id.setdefault(cid, {}).update({k: v for k, v in r.items() if v})

    candidate_ids = set(by_id)
    for r in queue:
        cid = r.get("candidate_id", "")
        if cid.startswith("k5_scannet200_regis1_"):
            candidate_ids.add(cid)
            by_id.setdefault(cid, {}).update({f"queue_{k}": v for k, v in r.items() if v})

    for art in (META / "artifacts").glob("k5_scannet200_regis1_*"):
        cid = art.name
        candidate_ids.add(cid)
        rec = by_id.setdefault(cid, {})
        rec["artifact_dir"] = str(art)
        for name in ["latest_record.json", "latest_status.json", "meta_row.json", "queue_row.json"]:
            data = read_json(art / name)
            for k, v in data.items():
                if isinstance(v, (str, int, float, bool)) and v not in ("", None):
                    rec[f"{name[:-5]}_{k}"] = str(v)

    for d in EXP.glob("*k5_scannet200_regis1*"):
        m = re.search(r"k5_scannet200_regis1_(c\d+|ref)", d.name)
        cid = f"k5_scannet200_regis1_{m.group(1)}" if m and m.group(1) != "ref" else "k5_scannet200_regis1_ref"
        candidate_ids.add(cid)
        rec = by_id.setdefault(cid, {})
        key_prefix = "short5" if "short5" in d.name or "ep5" in d.name else "full20" if "full20" in d.name or "ep20" in d.name else "exp"
        rec[f"{key_prefix}_dir"] = str(d)
        ckpts = list(d.rglob("*model_last.pth"))
        if ckpts:
            rec[f"{key_prefix}_checkpoint"] = str(ckpts[-1])
        state = read_json(d / "supervisor_state.json")
        for k, v in state.items():
            if isinstance(v, (str, int, float, bool)) and v not in ("", None):
                rec[f"{key_prefix}_state_{k}"] = str(v)
        met, src = find_metric_file(d)
        if met:
            for k, v in met.items():
                rec[f"{key_prefix}_{k}"] = v
            rec[f"{key_prefix}_metric_source"] = src

    out_rows = []
    for cid in sorted(candidate_ids):
        r = by_id.get(cid, {})
        short_ok = bool(r.get("candidate_checkpoint") or r.get("short5_checkpoint"))
        full_ok = bool(r.get("checkpoint_20ep_path") or r.get("full20_checkpoint"))
        diag_ok = r.get("diag_available") == "True" or bool(r.get("ref_base_win_ratio"))
        metrics_ok = bool(r.get("candidate_HM_20ep") or r.get("candidate_HM") or r.get("full20_HM") or r.get("exp_HM"))
        gpu_ok = bool(r.get("short_candidate_gpu_hours") or r.get("full_candidate_gpu_hours"))
        no_metric_feedback = r.get("uses_metric_feedback_for_route") in ("False", "false", "")
        forbidden_ok = ("final HM" in r.get("forbidden_inputs_excluded", "")) or no_metric_feedback
        out_rows.append({
            "candidate_id": cid,
            "family": r.get("family") or r.get("queue_family"),
            "candidate": r.get("candidate") or r.get("queue_candidate"),
            "config": r.get("config") or r.get("queue_config"),
            "fixed_gate_decision": r.get("fixed_gate_decision") or r.get("queue_fixed_gate_decision"),
            "final_deployed_candidate_id": r.get("final_deployed_candidate_id"),
            "route_locked_before_final_metrics": r.get("route_locked_before_final_metrics"),
            "short5_available": short_ok,
            "continue5to20_available": full_ok,
            "diagnostics_available": diag_ok,
            "test_metrics_available": metrics_ok,
            "gpu_time_available": gpu_ok,
            "candidate_HM_20ep": r.get("candidate_HM_20ep") or r.get("full20_HM") or r.get("exp_HM"),
            "candidate_Base_20ep": r.get("candidate_Base_20ep") or r.get("full20_Base") or r.get("exp_Base"),
            "candidate_Novel_20ep": r.get("candidate_Novel_20ep") or r.get("full20_Novel") or r.get("exp_Novel"),
            "candidate_mIoU_20ep": r.get("candidate_mIoU_20ep") or r.get("full20_mIoU") or r.get("exp_mIoU"),
            "short_candidate_gpu_hours": r.get("short_candidate_gpu_hours"),
            "full_candidate_gpu_hours": r.get("full_candidate_gpu_hours"),
            "checkpoint_5ep_path": r.get("candidate_checkpoint") or r.get("short5_checkpoint"),
            "checkpoint_20ep_path": r.get("checkpoint_20ep_path") or r.get("full20_checkpoint"),
            "log_path": r.get("log_path") or r.get("full20_metric_source") or r.get("exp_metric_source"),
            "reusable": all([short_ok, full_ok, diag_ok, metrics_ok, gpu_ok, no_metric_feedback, forbidden_ok]),
            "notes": "reused_existing" if all([short_ok, full_ok, diag_ok, metrics_ok, gpu_ok, no_metric_feedback, forbidden_ok]) else "partial_or_audit_only",
        })

    fields = [
        "candidate_id", "family", "candidate", "config", "fixed_gate_decision",
        "final_deployed_candidate_id", "route_locked_before_final_metrics",
        "short5_available", "continue5to20_available", "diagnostics_available",
        "test_metrics_available", "gpu_time_available", "candidate_HM_20ep",
        "candidate_Base_20ep", "candidate_Novel_20ep", "candidate_mIoU_20ep",
        "short_candidate_gpu_hours", "full_candidate_gpu_hours",
        "checkpoint_5ep_path", "checkpoint_20ep_path", "log_path", "reusable", "notes",
    ]
    with (OUT / "libra_reuse_audit_deep_k5_scannet200_regis1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(json.dumps({
        "candidates": len(out_rows),
        "reusable": sum(1 for r in out_rows if r["reusable"]),
        "path": str(OUT / "libra_reuse_audit_deep_k5_scannet200_regis1.csv"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
