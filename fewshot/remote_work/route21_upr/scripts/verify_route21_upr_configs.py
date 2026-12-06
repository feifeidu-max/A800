#!/usr/bin/env python3
from __future__ import annotations

from pointcept.utils.config import Config


PAIRS = [
    ("scannet200", "upr_ai095"),
    ("scannet200", "upr_aioff"),
    ("scannet200", "upr_ps065_ai095"),
    ("scannet200", "upr_ps055_aioff"),
    ("scannetpp", "upr_ai095"),
    ("scannetpp", "upr_aioff"),
    ("scannetpp", "upr_ps065_ai095"),
    ("scannetpp", "upr_ps055_aioff"),
]


def main() -> int:
    for dataset, candidate in PAIRS:
        path = f"configs/{dataset}/semseg-pt-v3m1-0-gfsregistrain_k1_{candidate}.py"
        cfg = Config.fromfile(path)
        print(
            dataset,
            candidate,
            f"k={cfg.k_shot}",
            f"batch_size={cfg.batch_size}",
            f"epoch={cfg.epoch}",
            f"eval_epoch={cfg.eval_epoch}",
            f"ps_thresh={cfg.ps_thresh}",
            f"ai_thresh={cfg.ai_thresh}",
            f"regis_train_list={cfg.regis_train_list}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
