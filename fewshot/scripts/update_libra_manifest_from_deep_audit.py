#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


OUT = Path("/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626")


def main() -> int:
    audit = OUT / "libra_reuse_audit_deep_k5_scannet200_regis1.csv"
    with audit.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hms = []
    for r in rows:
        try:
            hms.append((float(r.get("candidate_HM_20ep") or "nan"), r))
        except ValueError:
            pass
    hms = [(hm, r) for hm, r in hms if hm == hm]
    best = max(hms, key=lambda x: x[0])[1] if hms else None
    manifest = {
        "method": "LiBRA-3D",
        "dataset": "scannet200",
        "shot": 5,
        "split": "regis1",
        "candidate_count_found": len(rows),
        "deployable_reuse_count": sum(1 for r in rows if r.get("reusable") == "True"),
        "audit_only_upper_envelope": {
            "available": bool(best),
            "candidate_id": best.get("candidate_id") if best else "",
            "HM": best.get("candidate_HM_20ep") if best else "",
            "Base": best.get("candidate_Base_20ep") if best else "",
            "Novel": best.get("candidate_Novel_20ep") if best else "",
            "mIoU": best.get("candidate_mIoU_20ep") if best else "",
        },
        "strict_reuse_conclusion": (
            "No deployable LiBRA reuse for k5 ScanNet200 regis1 because route-time "
            "diagnostics are missing and fixed_gate_decision is NO_DIAGNOSTIC, even "
            "though short5/full20 checkpoints, metrics, and GPU-hour proxies exist."
        ),
        "candidates": rows,
        "source": str(audit),
    }
    (OUT / "candidate_manifest_libra.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest["audit_only_upper_envelope"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
