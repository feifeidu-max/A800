#!/usr/bin/env python3
"""Generate 10-shot registration lists with the original GFS-VL rule.

This script intentionally mirrors the dataset classes used by the original
1-shot / 5-shot configs:

1. use the same novel-class order from CLASS_LABELS_BASE_NOVEL - CLASS_LABELS_BASE;
2. use the same seeds: 10, 20, 30, 40, 50;
3. use np.random.choice(..., replace=False) with the same per-seed RNG state;
4. avoid reusing a scan across novel classes within one registration split.

Before writing k=10 files, it verifies that the same logic exactly reproduces
the existing k=1 and k=5 files. That makes the 10-shot lists a strict extension
of the published construction rather than a new sampling policy.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import (
    CLASS_LABELS_200,
    CLASS_LABELS_BASE as SC200_BASE,
    CLASS_LABELS_BASE_NOVEL as SC200_BASE_NOVEL,
)
from pointcept.datasets.preprocessing.scannetpp.metadata.semantic_benchmark.top100 import (
    CLASS_LABELS_100,
    CLASS_LABELS_BASE as SCPP_BASE,
    CLASS_LABELS_BASE_NOVEL as SCPP_BASE_NOVEL,
)


SEEDS = (10, 20, 30, 40, 50)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root: Path
    prefix: str
    class2scans_name: str
    labels: tuple[str, ...] | list[str]
    base_labels: tuple[str, ...] | list[str]
    base_novel_labels: tuple[str, ...] | list[str]


def build_lines(spec: DatasetSpec, seed: int, k_shot: int) -> list[str]:
    class2scans_path = spec.root / spec.class2scans_name
    with class2scans_path.open("rb") as handle:
        class2scans = pickle.load(handle)

    novel_names = [
        label for label in spec.base_novel_labels if label not in spec.base_labels
    ]
    name2orgid = {name.strip(): idx for idx, name in enumerate(spec.labels)}
    test_classes = [name2orgid[name] for name in novel_names]

    np.random.seed(seed)
    random.seed(seed)

    used_scans: list[str] = []
    lines: list[str] = []
    for novel_class in test_classes:
        available_scans = [
            scan for scan in class2scans[novel_class] if scan not in used_scans
        ]
        if len(available_scans) < k_shot:
            raise RuntimeError(
                f"{spec.name} seed={seed} class={novel_class} has only "
                f"{len(available_scans)} available scans, fewer than k={k_shot}."
            )
        selected_scans = np.random.choice(available_scans, k_shot, replace=False)
        used_scans.extend(selected_scans.tolist())
        lines.extend(f"{novel_class}\t{rel_scan}" for rel_scan in selected_scans)
    return lines


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def verify_existing(spec: DatasetSpec) -> None:
    for k_shot in (1, 5):
        for seed in SEEDS:
            path = spec.root / f"{spec.prefix}_regis_{k_shot}_{seed}.txt"
            expected = build_lines(spec, seed=seed, k_shot=k_shot)
            actual = read_lines(path)
            if actual != expected:
                raise RuntimeError(
                    f"{path} does not match the original sampling rule."
                )
            print(
                f"[verify] {spec.name} k={k_shot} seed={seed}: "
                f"OK ({len(actual)} lines)"
            )


def write_k10(spec: DatasetSpec, *, overwrite: bool) -> None:
    for seed in SEEDS:
        path = spec.root / f"{spec.prefix}_regis_10_{seed}.txt"
        lines = build_lines(spec, seed=seed, k_shot=10)
        payload = "\n".join(lines) + "\n"
        if path.exists() and not overwrite:
            existing = path.read_text(encoding="utf-8")
            if existing != payload:
                raise RuntimeError(
                    f"{path} already exists but differs from regenerated k=10 list."
                )
            print(f"[keep] {path}: already matches ({len(lines)} lines)")
            continue
        path.write_text(payload, encoding="utf-8")
        print(f"[write] {path}: {len(lines)} lines")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scannet200-root",
        default="/datasets/public/ScanNet200",
        help="Public ScanNet200 root used by data/ScanNet200 symlink.",
    )
    parser.add_argument(
        "--scannetpp-root",
        default="/datasets/public/ScanNetpp",
        help="Public ScanNet++ root used by data/ScanNetpp symlink.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite k=10 files even if they already exist and match.",
    )
    args = parser.parse_args()

    specs = [
        DatasetSpec(
            name="ScanNet200",
            root=Path(args.scannet200_root),
            prefix="sc200",
            class2scans_name="sc200_class2trainscans.pkl",
            labels=CLASS_LABELS_200,
            base_labels=SC200_BASE,
            base_novel_labels=SC200_BASE_NOVEL,
        ),
        DatasetSpec(
            name="ScanNet++",
            root=Path(args.scannetpp_root),
            prefix="scpp",
            class2scans_name="scpp_class2trainscans.pkl",
            labels=CLASS_LABELS_100,
            base_labels=SCPP_BASE,
            base_novel_labels=SCPP_BASE_NOVEL,
        ),
    ]

    for spec in specs:
        if not spec.root.is_dir():
            raise FileNotFoundError(spec.root)
        if not (spec.root / spec.class2scans_name).is_file():
            raise FileNotFoundError(spec.root / spec.class2scans_name)
        verify_existing(spec)
        write_k10(spec, overwrite=args.overwrite)

    print("[done] k=10 registration lists follow the same rule as k=1/k=5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
