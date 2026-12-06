"""Read-only schema inspector for anchor/evidence npz files.

Usage:
    python -I -B inspect_npz_schema.py --dir <dir> [--limit 3] [--json-out <path>]
    python -I -B inspect_npz_schema.py --npz <file> [--json-out <path>]

Prints per-key shape/dtype/min/max/nunique for a few sample files.
Never writes into the inspected directory.
"""
import argparse
import json
import os
import sys

import numpy as np


def summarize_value(v):
    out = {"dtype": str(v.dtype), "shape": list(v.shape)}
    if v.dtype.kind in "iu":
        out["min"] = int(v.min()) if v.size else None
        out["max"] = int(v.max()) if v.size else None
        uniq = np.unique(v)
        out["nunique"] = int(uniq.size)
        if uniq.size <= 20:
            out["unique"] = [int(x) for x in uniq]
    elif v.dtype.kind == "f":
        finite = np.isfinite(v)
        out["finite_ratio"] = float(finite.mean()) if v.size else None
        if finite.any():
            out["min"] = float(v[finite].min())
            out["max"] = float(v[finite].max())
            out["mean"] = float(v[finite].mean())
        out["nunique_head"] = int(np.unique(v[: min(v.size, 20000)]).size)
    elif v.dtype.kind == "b":
        out["true_ratio"] = float(v.mean()) if v.size else None
    else:
        head = np.asarray(v).ravel()[:3]
        out["head"] = [str(x)[:60] for x in head]
    return out


def inspect_file(path):
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.files)
        return {"path": path, "size_bytes": os.path.getsize(path),
                "keys": {k: summarize_value(z[k]) for k in keys}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--npz")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--prefix")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    targets = []
    if args.npz:
        targets = [args.npz]
    elif args.dir:
        names = sorted(n for n in os.listdir(args.dir) if n.endswith(".npz"))
        if args.prefix:
            names = [n for n in names if n.startswith(args.prefix)]
        targets = [os.path.join(args.dir, n) for n in names[: args.limit]]
        print(f"dir={args.dir} npz_total={sum(1 for n in os.listdir(args.dir) if n.endswith('.npz'))} "
              f"inspected={len(targets)}")
    else:
        print("need --dir or --npz", file=sys.stderr)
        return 2

    if not targets:
        print("no npz found", file=sys.stderr)
        return 1

    reports = [inspect_file(t) for t in targets]
    for rep in reports:
        print("=" * 70)
        print(rep["path"], rep["size_bytes"], "bytes")
        for k, v in rep["keys"].items():
            print(f"  {k}: dtype={v['dtype']} shape={v['shape']} "
                  + " ".join(f"{kk}={vv}" for kk, vv in v.items()
                             if kk not in ("dtype", "shape")))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)
        print("wrote", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
