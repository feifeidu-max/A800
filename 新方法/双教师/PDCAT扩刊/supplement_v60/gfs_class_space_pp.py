"""Reconstructed GFS30 runtime class table for the original PDCAT supplement.

The names come from the audited dataset inventory. The computed table digest
matches the original ScanNet++ bank manifests; this is not an archived copy of
the missing module. Keep it in the supplement, not in the historical source.
"""

import hashlib
import numpy as np

GFS30_INTERLEAVED = [
    "wall", "floor", "door", "ceiling", "table", "window", "box", "ceiling lamp",
    "light switch", "cabinet", "chair", "heater", "monitor", "whiteboard",
    "office chair", "bottle", "doorframe", "keyboard", "window frame", "mouse",
    "paper", "blinds", "trash can", "telephone", "book", "shelf", "sink",
    "windowsill", "bag", "smoke detector",
]
BASE_NAMES = GFS30_INTERLEAVED[:12]
NOVEL_NAMES = GFS30_INTERLEAVED[12:]
NUM_TOTAL = 30
NUM_BASE = 12
BASE_BN = frozenset(range(NUM_BASE))
NOVEL_BN = frozenset(range(NUM_BASE, NUM_TOTAL))
BF2BN = np.asarray([GFS30_INTERLEAVED.index(n) for n in BASE_NAMES + NOVEL_NAMES], dtype=np.int64)
BN2BF = np.empty(NUM_TOTAL, dtype=np.int64)
BN2BF[BF2BN] = np.arange(NUM_TOTAL, dtype=np.int64)
CLASS_SPACE_TABLE_SHA256 = hashlib.sha256(
    ("\n".join(GFS30_INTERLEAVED) + "##" + ",".join(BASE_NAMES)).encode("utf-8")
).hexdigest()
if CLASS_SPACE_TABLE_SHA256 != "bfd16a9bccbb0e652741913ba6e891b3dd5b5daf69e5c1587849015f13b4f4f9":
    raise RuntimeError("reconstructed class table differs from the historical bank identity")
LABEL_SPACES = ("gfs30_interleaved", "basefirst")


def novel_ids(space):
    if space in LABEL_SPACES:
        return NOVEL_BN
    raise ValueError("unknown label space: %r" % space)


def to_interleaved(labels, space):
    arr = np.asarray(labels, dtype=np.int64)
    if space == "gfs30_interleaved":
        return arr.copy()
    if space == "basefirst":
        out = np.full(arr.shape, -1, dtype=np.int64)
        valid = (arr >= 0) & (arr < NUM_TOTAL)
        out[valid] = BF2BN[arr[valid]]
        return out
    raise ValueError("unknown label space: %r" % space)


def from_interleaved(labels, space):
    arr = np.asarray(labels, dtype=np.int64)
    if space == "gfs30_interleaved":
        return arr.copy()
    if space == "basefirst":
        out = np.full(arr.shape, -1, dtype=np.int64)
        valid = (arr >= 0) & (arr < NUM_TOTAL)
        out[valid] = BN2BF[arr[valid]]
        return out
    raise ValueError("unknown label space: %r" % space)
