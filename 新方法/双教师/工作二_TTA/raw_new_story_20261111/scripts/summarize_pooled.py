"""Pool D12 and C24 confusion matrices per (key, RNG) and compare the gate to controls.

D12 and C24 are disjoint scene sets of the same registration, so their pooled C x C
matrices are a valid larger evaluation. Reports per-RNG values so sign consistency
is visible instead of hidden behind the two-RNG average.
"""
import json
import sys
from pathlib import Path

import numpy as np

KEYS = (("sc200", "sc200_k5_r1", 39), ("scpp", "scpp_k5_r1", 36))
SEEDS = (20261106, 20261107)
SCOPES = ("d12", "c24")


def summarize(cm, num_base=12):
    cm = np.asarray(cm)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0, dtype=np.float64) + cm.sum(axis=1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:num_base].mean() * 100), float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    total = float(cm.sum(dtype=np.float64))
    return dict(base=base, novel=novel, hm=hm,
                accuracy=float(tp.sum() / total * 100) if total else 0.0,
                miou=float(iou.mean() * 100))


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        raise SystemExit("REFUSE existing: %s" % output)
    report = {"note": "D12 and C24 pooled per RNG; both scopes were historically evaluated",
              "datasets": {}}
    for name, key, expected in KEYS:
        per_rng = {}
        for seed in SEEDS:
            total, branches = None, None
            for scope in SCOPES:
                folder = root / "runs" / ("%s_%s_evaluate3_s%d_a1" % (key, scope, seed))
                with np.load(str(folder / "confusion.npz"), allow_pickle=False) as z:
                    matrices = np.asarray(z["matrices"])
                    names = [str(x) for x in np.asarray(z["branches"])]
                if total is None:
                    total, branches = matrices.astype(np.int64), names
                else:
                    if names != branches:
                        raise SystemExit("branch mismatch across scopes")
                    total = total + matrices.astype(np.int64)
            per_rng[str(seed)] = dict(
                branches=branches, scenes=expected,
                results={nm: summarize(total[i], 12) for i, nm in enumerate(branches)})
        rows = {}
        for branch in per_rng[str(SEEDS[0])]["branches"]:
            values = [per_rng[str(s)]["results"][branch]["hm"] for s in SEEDS]
            rows[branch] = dict(
                hm=float(np.mean(values)),
                base=float(np.mean([per_rng[str(s)]["results"][branch]["base"] for s in SEEDS])),
                novel=float(np.mean([per_rng[str(s)]["results"][branch]["novel"] for s in SEEDS])),
                accuracy=float(np.mean([per_rng[str(s)]["results"][branch]["accuracy"] for s in SEEDS])),
                per_rng=values)
        raw22 = rows["raw22"]["hm"]
        const = rows["const_parent"]["hm"]
        for branch, row in rows.items():
            row["delta_raw22"] = row["hm"] - raw22
            row["delta_const"] = row["hm"] - const
        report["datasets"][name] = dict(
            key=key, scenes=expected, rows=rows,
            per_rng_levels={s: {b: per_rng[str(s)]["results"][b]["hm"]
                                for b in ("source", "raw22", "gate_parent", "gate_point",
                                          "gate_pseudo", "const_parent", "ensemble_parent")}
                            for s in SEEDS})
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    for name, _, scenes in KEYS:
        block = report["datasets"][name]
        print("== %s  pooled %d scenes, 2 RNG equal weight" % (name, scenes))
        print("%-20s %8s %8s %8s %10s %10s   per-RNG" % (
            "branch", "B", "N", "HM", "d(raw22)", "d(const)"))
        for branch in block["rows"]:
            row = block["rows"][branch]
            print("%-20s %8.3f %8.3f %8.3f %10.3f %10.3f   %s" % (
                branch, row["base"], row["novel"], row["hm"], row["delta_raw22"],
                row["delta_const"], " / ".join("%.3f" % v for v in row["per_rng"])))
        print()


if __name__ == "__main__":
    main()
