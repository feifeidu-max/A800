"""Single source of truth for the GFS57 class space (v4 dual-teacher line).

Two coexisting label spaces caused the historical Base-ID bug.  This module
defines both explicitly so that every builder, verifier, dataset extension,
calibration generator and reporter shares one auditable constant set:

* ``gfs57_interleaved`` (short: ``bn``) -- the canonical benchmark order used
  by the static v3 mapping (Open3DIS ``final_class`` -> ScanNet200 -> GFS57),
  by all P0/P1 audits and by every reported per-class number.  Base IDs are
  scattered: {0,1,2,3,4,6,9,12,19,24,28,40}.
* ``basefirst`` (short: ``bf``) -- the HOP3D/GFS-VL *training target* order.
  ``CLASS_LABELS_BASE`` occupies 0..11 and registered Novel patches use 12..56.
  The RegionPLC fork evidence dumps (``gt``/``ps_pred``/``orig_ai``) use this
  order as well.

Rule: comparisons and thresholds happen in ONE declared space; conversions go
through the name-bijective tables below; anything persisted records the space
it uses plus ``CLASS_SPACE_TABLE_SHA256``.
"""

from __future__ import annotations

import hashlib

import numpy as np


# Canonical interleaved GFS57 order (identical to verify_v8_alignment.py /
# server_p1v3_final.py / the benchmark definition).
GFS57_INTERLEAVED = [
    "floor", "wall", "door", "chair", "window", "trash can", "table", "ceiling",
    "doorframe", "cabinet", "object", "shelf", "desk", "sink", "picture",
    "backpack", "couch", "box", "pillow", "bed", "radiator", "mirror",
    "whiteboard", "lamp", "curtain", "toilet", "book", "monitor", "bookshelf",
    "towel", "tv", "clothes", "coffee table", "office chair", "nightstand",
    "bag", "dresser", "toilet paper", "recycling bin", "kitchen cabinet",
    "refrigerator", "bathtub", "telephone", "plant", "stool", "keyboard",
    "shoe", "jacket", "shower curtain", "armchair", "microwave",
    "computer tower", "bathroom vanity", "kitchen counter", "shower wall",
    "paper towel dispenser", "file cabinet",
]

# HOP3D CLASS_LABELS_BASE (training-target order 0..11).
BASE_NAMES = [
    "refrigerator", "desk", "curtain", "bookshelf", "bed", "table", "window",
    "cabinet", "door", "chair", "floor", "wall",
]

assert len(GFS57_INTERLEAVED) == 57 and len(set(GFS57_INTERLEAVED)) == 57
assert len(BASE_NAMES) == 12 and len(set(BASE_NAMES)) == 12
assert set(BASE_NAMES).issubset(set(GFS57_INTERLEAVED))

NOVEL_NAMES = [n for n in GFS57_INTERLEAVED if n not in set(BASE_NAMES)]
assert len(NOVEL_NAMES) == 45

NUM_TOTAL = 57
NUM_BASE = 12

# Interleaved-space sets (the canonical audit space).
BASE_BN = frozenset(sorted(GFS57_INTERLEAVED.index(n) for n in BASE_NAMES))
NOVEL_BN = frozenset(set(range(NUM_TOTAL)) - BASE_BN)

# Name-bijective conversion tables.
BF2BN = np.asarray([GFS57_INTERLEAVED.index(n) for n in (BASE_NAMES + NOVEL_NAMES)], dtype=np.int64)
BN2BF = np.empty(NUM_TOTAL, dtype=np.int64)
BN2BF[BF2BN] = np.arange(NUM_TOTAL, dtype=np.int64)

CLASS_SPACE_TABLE_SHA256 = hashlib.sha256(
    ("\n".join(GFS57_INTERLEAVED) + "##" + ",".join(BASE_NAMES)).encode("utf-8")
).hexdigest()

LABEL_SPACES = ("gfs57_interleaved", "basefirst")


def novel_ids(space: str) -> frozenset:
    """Novel ID set of a declared label space."""
    if space == "gfs57_interleaved":
        return NOVEL_BN
    if space == "basefirst":
        return frozenset(range(NUM_BASE, NUM_TOTAL))
    raise ValueError(f"unknown label space: {space!r}")


def to_interleaved(labels, space: str):
    """Convert an integer label array from ``space`` to interleaved (BN)."""
    arr = np.asarray(labels, dtype=np.int64)
    if space == "gfs57_interleaved":
        return arr.copy()
    if space == "basefirst":
        out = np.full(arr.shape, -1, dtype=np.int64)
        valid = (arr >= 0) & (arr < NUM_TOTAL)
        out[valid] = BF2BN[arr[valid]]
        return out
    raise ValueError(f"unknown label space: {space!r}")


def from_interleaved(labels, space: str):
    """Convert an integer label array from interleaved (BN) to ``space``."""
    arr = np.asarray(labels, dtype=np.int64)
    if space == "gfs57_interleaved":
        return arr.copy()
    if space == "basefirst":
        out = np.full(arr.shape, -1, dtype=np.int64)
        valid = (arr >= 0) & (arr < NUM_TOTAL)
        out[valid] = BN2BF[arr[valid]]
        return out
    raise ValueError(f"unknown label space: {space!r}")
