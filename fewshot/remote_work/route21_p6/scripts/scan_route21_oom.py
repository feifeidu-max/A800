#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
LOG_DIRS = [
    ROOT / "logs" / "route21_upr_k1",
    ROOT / "logs" / "route21_p2a_nbmix_k1",
    ROOT / "logs" / "route21_p4_ai095_fgtight",
]
PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "Tried to allocate",
)


def main() -> int:
    hits = []
    for log_dir in LOG_DIRS:
        for path in log_dir.glob("*"):
            if not path.is_file() or path.suffix not in {".out", ".txt", ".status"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in PATTERNS:
                if pattern in text:
                    hits.append((path, pattern))
                    break
    if hits:
        for path, pattern in hits:
            print(f"OOM_HIT {pattern} {path}")
        return 1
    print("OOM_SCAN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
