#!/usr/bin/env python3
from __future__ import annotations

from pointcept.utils.config import Config


PAIRS = [
    ("scannet200", "upr_aioff_nbmix_fgtight"),
    ("scannet200", "upr_ai095_nbmix_fgtight"),
    ("scannetpp", "upr_aioff_nbmix_fgtight"),
    ("scannetpp", "upr_ai095_nbmix_fgtight"),
]


def main() -> int:
    for dataset, candidate in PAIRS:
        path = f"configs/{dataset}/semseg-pt-v3m1-0-gfsregistrain_k1_{candidate}.py"
        cfg = Config.fromfile(path)
        train_cfg = cfg.data.train
        print(
            dataset,
            candidate,
            f"k={cfg.k_shot}",
            f"batch_size={cfg.batch_size}",
            f"epoch={cfg.epoch}",
            f"eval_epoch={cfg.eval_epoch}",
            f"ps_thresh={cfg.ps_thresh}",
            f"ai_thresh={cfg.ai_thresh}",
            f"nb_mix_sampling={train_cfg.nb_mix_sampling}",
            f"nb_mix_patch_mode={train_cfg.nb_mix_patch_mode}",
            f"nb_mix_fg_expand_ratio={train_cfg.nb_mix_fg_expand_ratio}",
            f"nb_mix_max_bg_ratio={train_cfg.nb_mix_max_bg_ratio}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
