"""Summarize anchor label/confidence/teacher semantics across a package.

Read-only. Samples a bounded number of files, never writes into the package.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--dataset", required=True, choices=("sc200", "scpp"))
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    names = sorted(n for n in os.listdir(args.dir) if n.endswith(".npz"))
    if not names:
        raise SystemExit("no npz in " + args.dir)
    step = max(1, len(names) // args.limit)
    sample = names[::step][: args.limit]

    classes = 57 if args.dataset == "sc200" else 30
    base = 12
    keys = Counter()
    label_hist = Counter()
    teacher_hist = Counter()
    conf_stats = []
    fields = None
    n_points = 0
    novel_only = True
    max_label = -1
    for name in sample:
        with np.load(os.path.join(args.dir, name), allow_pickle=False) as z:
            if fields is None:
                fields = sorted(z.files)
            keys.update(z.files)
            a = z["anchor"]
            n_points += int(a.size)
            present = a[a >= 0]
            if present.size:
                max_label = max(max_label, int(present.max()))
                if present.min() < base:
                    novel_only = False
                for v, c in zip(*np.unique(present, return_counts=True)):
                    label_hist[int(v)] += int(c)
            if "anchor_teacher" in z.files:
                for v, c in zip(*np.unique(z["anchor_teacher"], return_counts=True)):
                    teacher_hist[int(v)] += int(c)
            if "anchor_conf" in z.files:
                conf = z["anchor_conf"]
                sel = conf[a >= 0]
                if sel.size:
                    conf_stats.append(dict(mean=float(sel.mean()), max=float(sel.max()),
                                           p50=float(np.median(sel)),
                                           zero_frac=float((sel == 0).mean())))

    report = dict(
        package=args.dir, dataset=args.dataset, files_total=len(names), files_sampled=len(sample),
        fields_per_file=fields, field_presence={k: v for k, v in keys.items()},
        sampled_points=n_points, max_label=max_label, classes=classes, num_base=base,
        novel_only=novel_only, distinct_labels=len(label_hist),
        label_counts_top=sorted(label_hist.items(), key=lambda kv: -kv[1])[:10],
        teacher_counts=dict(teacher_hist),
        conf=dict(n=len(conf_stats),
                  mean_of_means=float(np.mean([c["mean"] for c in conf_stats])) if conf_stats else None,
                  max_observed=max((c["max"] for c in conf_stats), default=None),
                  median_of_p50=float(np.median([c["p50"] for c in conf_stats])) if conf_stats else None,
                  mean_zero_frac=float(np.mean([c["zero_frac"] for c in conf_stats])) if conf_stats else None),
    )
    print(json.dumps(report, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
