"""Summarize stage-1 D12 evaluation into a two-RNG equal-weight table.

Reads only sealed metrics.json files. Verification that each file came from a
sealed directory is done by the caller (cost.json/seal.json presence), and the
prediction seal SHA recorded in metrics.json is reported for traceability.
"""
import json
import sys
from pathlib import Path

KEYS = ("sc200_k5_r1", "scpp_k5_r1")
SEEDS = (20261106, 20261107)
NAMES = ("sc200", "scpp")


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        raise SystemExit("REFUSE existing: %s" % output)
    report = {"scope": "d12", "rngs": list(SEEDS), "datasets": {}}
    for key, name in zip(KEYS, NAMES):
        per_seed = []
        for seed in SEEDS:
            folder = root / "runs" / ("%s_d12_evaluate2_s%d_a1" % (key, seed))
            metrics = read(folder / "metrics.json")
            seal = read(folder / "seal.json")
            per_seed.append(dict(seed=seed, metrics=metrics, seal=seal))
        branches = per_seed[0]["metrics"]["branches"]
        for other in per_seed[1:]:
            if other["metrics"]["branches"] != branches:
                raise SystemExit("branch list differs between RNGs for " + key)
        rows = {}
        for branch in branches:
            base = sum(s["metrics"]["results"][branch]["base_iou"] for s in per_seed) / len(per_seed)
            novel = sum(s["metrics"]["results"][branch]["novel_iou"] for s in per_seed) / len(per_seed)
            hm = sum(s["metrics"]["results"][branch]["hm"] for s in per_seed) / len(per_seed)
            miou = sum(s["metrics"]["results"][branch]["miou"] for s in per_seed) / len(per_seed)
            acc = sum(s["metrics"]["results"][branch]["accuracy"] for s in per_seed) / len(per_seed)
            rows[branch] = dict(base=base, novel=novel, hm=hm, miou=miou, accuracy=acc)
        source_hm = rows["source"]["hm"]
        raw22 = rows.get("raw22", rows["source"])["hm"]
        uniform = rows.get("uniform22", rows["source"])["hm"]
        for branch, row in rows.items():
            row["delta_source"] = row["hm"] - source_hm
            row["delta_raw22"] = row["hm"] - raw22
            row["delta_uniform22"] = row["hm"] - uniform
        gates = {}
        for fit in ("uniform", "class_room"):
            off = rows.get(fit + "22")
            on = rows.get(fit + "22_gate")
            if off and on:
                gates[fit] = dict(off=off["hm"], on=on["hm"], delta=on["hm"] - off["hm"])
        interaction = None
        if "uniform" in gates and "class_room" in gates:
            interaction = gates["class_room"]["delta"] - gates["uniform"]["delta"]
        selections = {}
        for s in per_seed:
            fit = read(root / "runs" / ("%s_d12_fit2_s%d_a1" % (key, s["seed"])) / "variants.json")
            selections[str(s["seed"])] = {
                branch: {"lambda_rel": entry["selection"].get("lambda_rel"),
                         "temperature": entry["selection"].get("temperature"),
                         "alpha": entry["selection"].get("alpha"),
                         "selected_nll": entry["selection"].get("selected_nll"),
                         "baseline_nll": entry["selection"].get("baseline_nll"),
                         "final": {k: v for k, v in entry["final"].items()
                                   if k in ("kind", "weight", "tau", "delta", "temperature_override")}}
                for branch, entry in fit["results"].items()}
        report["datasets"][name] = dict(
            key=key, branches=branches, rows=rows, gates=gates, interaction=interaction,
            selection=selections,
            prediction_seal={s["seed"]: s["metrics"]["prediction_seal_sha256"] for s in per_seed},
            evaluated_scenes=len(per_seed[0]["metrics"]["per_scene_hm"]),
            num_base=per_seed[0]["metrics"]["policy"]["num_base"],
        )
    best = {}
    for name, block in report["datasets"].items():
        ranked = sorted((row["hm"], branch) for branch, row in block["rows"].items())
        best[name] = dict(worst=list(ranked[0]), best=list(ranked[-1]))
    report["best_per_dataset"] = best
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")

    for name in NAMES:
        block = report["datasets"][name]
        print("== %s (%d scenes, 2 RNG equal weight)" % (name, block["evaluated_scenes"]))
        print("%-18s %8s %8s %8s %8s %10s %10s" % ("branch", "B", "N", "HM", "mIoU", "d(source)", "d(raw22)"))
        for branch in block["branches"]:
            row = block["rows"][branch]
            print("%-18s %8.3f %8.3f %8.3f %8.3f %10.3f %10.3f" % (
                branch, row["base"], row["novel"], row["hm"], row["miou"],
                row["delta_source"], row["delta_raw22"]))
        print()
    print(json.dumps({k: v for k, v in report["best_per_dataset"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
