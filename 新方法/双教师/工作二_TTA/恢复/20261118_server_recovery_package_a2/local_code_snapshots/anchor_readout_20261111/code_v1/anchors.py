"""Deterministic anchor selection from a retained consensus-anchor package.

Selection rules (fixed before any query result is read):
  * only Novel classes present in the package are eligible;
  * every validation parent scene and every support parent scene is excluded;
  * per class at most K parent scenes, chosen by a salted hash order;
  * per (class, scene) at most P points, chosen by a salted hash order;
  * total selected scenes capped so anchor extraction cost stays bounded.

The package stores a full-length int16 array aligned to the raw training rows of
its scene/chunk; no coordinate matching is needed, but the caller must verify the
length against the extracted point axis.
"""
import hashlib
import os
import re

import numpy as np

SALT = "work2-anchor-plan-20261111-v1"


def hkey(*parts):
    return hashlib.sha256(("|".join([SALT] + [str(p) for p in parts])).encode()).hexdigest()


def scene_files(pkg_dir):
    names = [n for n in os.listdir(pkg_dir) if n.endswith(".npz")]
    if not names:
        raise ValueError("anchor package is empty: " + pkg_dir)
    return {n[:-4]: os.path.join(pkg_dir, n) for n in names}


def parent_of(dataset, scene):
    if dataset == "scpp":
        return scene.rsplit("_", 1)[0]
    if re.fullmatch(r"scene\d{4}_\d{2}", scene):
        return scene[:9]
    raise ValueError("unexpected ScanNet200 scene id: " + scene)


def class_slots(classes_needed, scene_cap, hard_cap=8):
    """How many parent scenes each class may take under a global scene budget."""
    if classes_needed <= 0:
        return 0
    return max(2, min(hard_cap, max(1, scene_cap // classes_needed)))


def select(anchor_dir, dataset, num_classes, num_base, excluded_parents,
           scene_cap, points_per_class_scene=512, hard_cap=8, log=None):
    """Return selected scene list and per-scene per-class point-index choices.

    Pass A reads every eligible anchor array once to learn which classes actually
    have anchors and how they spread over parent scenes; the per-class parent
    budget is then fixed from that real coverage, not from a single scene.
    """
    files = scene_files(anchor_dir)
    valid_classes = list(range(num_base, num_classes))
    order = sorted(files, key=lambda s: (hkey(dataset, s), s))

    presence = {}
    for scene in order:
        parent = parent_of(dataset, scene)
        if parent in excluded_parents:
            continue
        with np.load(files[scene], allow_pickle=False) as z:
            anchor = z["anchor"]
        present = anchor[anchor >= num_base]
        if present.size == 0:
            continue
        counts = np.bincount(present.astype(np.int64), minlength=num_classes)
        row = {int(c): int(counts[c]) for c in valid_classes if counts[c] > 0}
        if row:
            presence[scene] = (parent, row)

    covered = sorted({c for _, row in presence.values() for c in row})
    slots = class_slots(len(covered), scene_cap, hard_cap) if covered else 0
    remaining = {c: slots for c in covered}
    selected = []
    for scene in order:
        if scene not in presence:
            continue
        parent, row = presence[scene]
        useful = [c for c in row if remaining.get(c, 0) > 0]
        if not useful:
            continue
        selected.append((scene, parent, useful))
        for c in useful:
            remaining[c] -= 1
        if (not any(v > 0 for v in remaining.values())) or len(selected) >= scene_cap:
            break

    plan = []
    for scene, parent, useful in selected:
        picks = {}
        with np.load(files[scene], allow_pickle=False) as z:
            anchor = z["anchor"]
            conf = z["anchor_conf"] if "anchor_conf" in z.files else None
        for cls in useful:
            rows = np.flatnonzero(anchor == cls)
            if rows.size == 0:
                continue
            if rows.size > points_per_class_scene:
                rank = np.array([hkey(scene, cls, int(r)) for r in rows])
                keep = np.argsort(rank, kind="stable")[:points_per_class_scene]
                rows = rows[np.sort(keep)]
            value = np.ones(len(rows), dtype=np.float32) if conf is None else \
                np.asarray(conf[rows], dtype=np.float32)
            picks[cls] = (rows.astype(np.int64), value)
        if picks:
            plan.append(dict(scene=scene, parent=parent, picks=picks,
                             has_conf=conf is not None))

    coverage = {c: 0 for c in valid_classes}
    points = {c: 0 for c in valid_classes}
    for row in plan:
        for cls, (rows, _) in row["picks"].items():
            coverage[cls] += 1
            points[cls] += int(len(rows))
    summary = dict(
        anchor_dir=anchor_dir, dataset=dataset, slots_per_class=slots or 0,
        scene_cap=scene_cap, points_per_class_scene=points_per_class_scene,
        scenes_selected=len(plan), classes_covered_by_package=covered,
        classes_with_two_or_more_scenes=int(sum(1 for c in valid_classes if coverage[c] >= 2)),
        classes_with_any_scene=int(sum(1 for c in valid_classes if coverage[c] > 0)),
        classes_total=len(valid_classes),
        coverage_by_class={int(c): int(coverage[c]) for c in valid_classes},
        points_by_class={int(c): int(points[c]) for c in valid_classes},
        points_total=int(sum(points.values())),
        confidence_available=bool(plan) and all(r["has_conf"] for r in plan),
        hashed_exclusions=sorted({parent_of(dataset, s) for s in files} & set(excluded_parents))[:5],
    )
    if log is not None:
        log(summary)
    return plan, summary
