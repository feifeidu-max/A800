#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import torch


def describe_checkpoint(path: str) -> None:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    print(f"--- checkpoint {path}")
    print(f"keys={list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")
    print(f"state_keys={len(state)}")
    for key in [
        "seg_head.weight",
        "seg_head.bias",
        "novel_seg_head.weight",
        "module.seg_head.weight",
        "module.seg_head.bias",
        "module.novel_seg_head.weight",
    ]:
        value = state.get(key)
        print(f"{key}={tuple(value.shape) if hasattr(value, 'shape') else 'missing'}")
    for key in list(state.keys())[:12]:
        value = state[key]
        print(f"sample {key}={tuple(value.shape) if hasattr(value, 'shape') else type(value)}")


def main() -> int:
    for path in [
        "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth",
        "/duqifei/duqifei/fewshot/exp/scannetpp/ptv3_bk/model/model_best.pth",
        "exp/scannet200/scannet200_k1_baseline_original_regis1_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12/model/regis1_model_last.pth",
        "exp/scannetpp/scannetpp_k1_baseline_original_regis1_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12/model/regis1_model_last.pth",
    ]:
        if Path(path).is_file():
            describe_checkpoint(path)
        else:
            print(f"--- missing {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
