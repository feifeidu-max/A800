#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fail-fast verifier for an F2 target package before occupying GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


SCHEMA = "dualteach_f2_anchor_target_v1"


def digest(scenes):
    return hashlib.sha256("\n".join(sorted(scenes)).encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-root", required=True)
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    try:
        root = Path(args.scene_root).resolve()
        target_dir = Path(args.target_dir).resolve()
        manifest_path = Path(args.manifest).resolve()
        scenes = sorted(p.name for p in root.iterdir() if p.is_dir())
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA or payload.get("target_mode") != "f2_anchor":
            raise RuntimeError("wrong target package schema/mode")
        if payload.get("split") != "train":
            raise RuntimeError("target package split is not train")
        provenance = payload.get("label_provenance", {})
        if provenance.get("validation_gt_used") is not False or provenance.get("novel_full_train_gt_used") is not False:
            raise RuntimeError("target package lacks no-leak provenance attestation")
        if payload.get("n_scenes") != len(scenes) or payload.get("scene_set_sha256") != digest(scenes):
            raise RuntimeError("manifest scene set does not exactly match train root")
        rows = payload.get("scenes", [])
        if {row.get("scene") for row in rows} != set(scenes):
            raise RuntimeError("manifest scene rows do not exactly match train root")
        by_scene = {row["scene"]: row for row in rows}
        for scene in scenes:
            path = target_dir / f"{scene}.npz"
            with np.load(path, allow_pickle=False) as data:
                anchor = np.asarray(data["anchor"], dtype=np.int16).reshape(-1)
                if str(data["schema"].item()) != SCHEMA:
                    raise RuntimeError(f"{scene}: target schema mismatch")
            if anchor.size != int(by_scene[scene]["n_points"]):
                raise RuntimeError(f"{scene}: point count differs from manifest")
            values = set(np.unique(anchor).tolist())
            if not values.issubset({-1, *range(12, 57)}):
                raise RuntimeError(f"{scene}: target has Base/out-of-range labels")
        print(f"READY scenes={len(scenes)} anchors={payload.get('anchor_points')} manifest={manifest_path}")
    except Exception as exc:  # deliberately one concise preflight error for shell launchers
        print(f"NOT READY: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
