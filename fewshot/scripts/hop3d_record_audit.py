#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path


OUT = Path("/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626")
LOGS = OUT / "logs"


RUNS = [
    ("w_orth_0p1_gpu4567_orig2", "official_bs16_4gpu_original_forward", "official_bs16", "original forward"),
    ("w_orth_0p1_gpu4567_headckpt", "official_bs16_4gpu_head_checkpoint_c8", "official_bs16", "head checkpoint, class chunk 8"),
    ("w_orth_0p1_gpu4567_headckpt_c1", "official_bs16_4gpu_head_checkpoint_c1", "official_bs16", "head checkpoint, class chunk 1"),
    ("w_orth_0p1_gpu4567_headckpt_c1_alloc64", "official_bs16_4gpu_head_checkpoint_c1_alloc64", "official_bs16", "head checkpoint, class chunk 1, max_split_size_mb:64"),
    ("w_orth_0p1_gpu4567", "official_bs16_4gpu_streaming_probe", "official_bs16", "full streaming logits probe; stopped due impractical speed"),
    ("w_orth_0p1_bs8feasible", "bs8_2gpu_streaming_probe", "fallback_bs8", "bs8 feasibility probe; stopped when 4GPU permission was granted"),
]


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def last_iter(text: str) -> str:
    matches = re.findall(r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\].*?Batch\s+([0-9.]+)", text)
    return "|".join(matches[-1]) if matches else ""


def status_reason(text: str, notes: str) -> tuple[str, str]:
    if "CUDA out of memory" in text or "torch.cuda.OutOfMemoryError" in text:
        if "backward" in text[-6000:]:
            return "failed_oom_backward", "CUDA OOM during backward"
        return "failed_oom_forward", "CUDA OOM during forward"
    if "INTERNAL ASSERT FAILED" in text:
        return "failed_allocator_assert", "PyTorch CUDA allocator internal assert"
    if "Train:" in text and "stopped" in notes:
        return "stopped_probe", "manual stop after real iteration evidence"
    if "Train:" in text:
        return "running_or_stopped_after_iterations", "real iterations observed"
    return "failed_or_unknown", "no train iteration found"


def main() -> int:
    out = OUT / "hop3d_official_bs16_feasibility_audit.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "candidate",
                "probe_name",
                "setting",
                "status",
                "reason",
                "last_iter_epoch_total_iter_total_batch_seconds",
                "log",
                "notes",
            ]
        )
        for candidate, probe, setting, notes in RUNS:
            log = LOGS / f"hop3d_formal_scannet200_k5_regis1_{candidate}_20260626.train.out"
            text = read(log)
            status, reason = status_reason(text, notes)
            w.writerow([candidate, probe, setting, status, reason, last_iter(text), str(log), notes])
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
