"""Summarize stage-2 (gate vs controls) into a two-RNG equal-weight table."""
import json
import sys
from pathlib import Path

KEYS = (("sc200", "sc200_k5_r1"), ("scpp", "scpp_k5_r1"))
SEEDS = (20261106, 20261107)


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        raise SystemExit("REFUSE existing: %s" % output)
    report = {"scope": "d12", "rngs": list(SEEDS), "datasets": {}}
    for name, key in KEYS:
        per_seed = []
        for seed in SEEDS:
            folder = root / "runs" / ("%s_d12_evaluate3_s%d_a1" % (key, seed))
            metrics = read(folder / "metrics.json")
            seal = read(folder / "seal.json")
            per_seed.append(dict(seed=seed, metrics=metrics, seal=seal))
        branches = per_seed[0]["metrics"]["branches"]
        for other in per_seed[1:]:
            if other["metrics"]["branches"] != branches:
                raise SystemExit("branch list differs between RNGs for " + key)
        rows = {}
        for branch in branches:
            agg = {}
            for field in ("base_iou", "novel_iou", "hm", "miou", "accuracy"):
                agg[field] = sum(s["metrics"]["results"][branch][field] for s in per_seed) / len(per_seed)
            for field in ("changed", "fixed", "broken", "net"):
                agg[field] = sum(s["metrics"]["deltas_vs_source"][branch][field] for s in per_seed)
            rows[branch] = agg
        raw22 = rows["raw22"]["hm"]
        for branch, row in rows.items():
            row["delta_raw22"] = row["hm"] - raw22
        comparisons = {}
        for mode in ("parent", "point", "pseudo"):
            gate = "gate_" + mode
            if gate not in rows:
                continue
            comparisons[mode] = {
                control: dict(control_hm=rows["%s_%s" % (control, mode)]["hm"],
                              control_delta_raw22=rows["%s_%s" % (control, mode)]["delta_raw22"],
                              gate_minus_control=rows[gate]["hm"] - rows["%s_%s" % (control, mode)]["hm"])
                for control in ("ensemble", "half", "const", "src")
                if "%s_%s" % (control, mode) in rows}
        stability = {}
        for seed in SEEDS:
            folder = root / "runs" / ("%s_d12_predict3_s%d_a1" % (key, seed))
            table = read(folder / "branches.json")
            per_mode = {}
            for scene, modes in table["stability_by_scene"].items():
                for mode, stats in modes.items():
                    agg = per_mode.setdefault(mode, dict(conflict=0, zero=0, one=0))
                    agg["conflict"] += stats["conflict"]
                    agg["zero"] += stats["ratio_zero"]
                    agg["one"] += stats["ratio_one"]
            stability[str(seed)] = per_mode
        report["datasets"][name] = dict(key=key, branches=branches, rows=rows,
                                        gate_vs_controls=comparisons, stability=stability,
                                        gate_parameters=per_seed[0]["metrics"]["gate_parameters"],
                                        evaluated_scenes=len(per_seed[0]["metrics"]["gt_identity"]),
                                        num_base=per_seed[0]["metrics"]["policy"]["num_base"])
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    for name, _ in KEYS:
        block = report["datasets"][name]
        print("== %s  T=%.4f alpha=%.2f alpha_const=%.4f" % (
            name, block["gate_parameters"]["temperature"], block["gate_parameters"]["alpha"],
            block["gate_parameters"]["alpha_const"]))
        print("%-20s %8s %8s %8s %10s %9s %8s %9s" % (
            "branch", "B", "N", "HM", "d(raw22)", "changed", "net", "acc"))
        for branch in block["branches"]:
            row = block["rows"][branch]
            print("%-20s %8.3f %8.3f %8.3f %10.3f %9d %8d %9.3f" % (
                branch, row["base_iou"], row["novel_iou"], row["hm"], row["delta_raw22"],
                row["changed"], row["net"], row["accuracy"]))
        for mode, table in block["gate_vs_controls"].items():
            print("  gate vs controls [%s]" % mode)
            for control, row in table.items():
                print("    %-9s HM=%8.3f d(raw22)=%+7.3f  gate-control=%+7.3f" % (
                    control, row["control_hm"], row["control_delta_raw22"], row["gate_minus_control"]))
        print()


if __name__ == "__main__":
    main()
