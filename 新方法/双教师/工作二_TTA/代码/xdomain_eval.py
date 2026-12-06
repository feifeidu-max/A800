#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-shot cross-domain check: ScanNet200 57-class model on ScanNet++ val.

Builds the 57-class model from a ScanNet200 config/checkpoint, swaps in the ScanNet++
val dataset, maps ScanNet++ 30-class GT into the ScanNet200 57-class space by name,
and reports per-class IoU on the shared classes.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset
from pointcept.engines.defaults import create_ddp_model, default_config_parser, default_setup
from pointcept.models import build_model
from pointcept.utils.config import Config
from pointcept.utils.misc import intersection_and_union
import pointcept.datasets.scannet as sn
import pointcept.datasets.scannetpp as pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sn-config", required=True, help="ScanNet200 config (57-class model)")
    ap.add_argument("--pp-config", required=True, help="ScanNet++ config (dataset/val transform)")
    ap.add_argument("--weight", required=True, help="ScanNet200 checkpoint")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.sn_config, {"save_path": "/tmp/xdom", "vis": None, "resume": True})
    cfg = default_setup(cfg)
    ppcfg = Config.fromfile(args.pp_config)
    cfg.data.val = ppcfg.data.val
    cfg.data.test = ppcfg.data.test

    model = create_ddp_model(build_model(cfg.model).cuda(), broadcast_buffers=False)
    ckpt = torch.load(args.weight, map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    dev = torch.device("cuda:0")

    sn_names = list(sn.CLASS_LABELS_BASE) + [c for c in sn.CLASS_LABELS_BASE_NOVEL
                                             if c not in sn.CLASS_LABELS_BASE]
    pp_names = list(pp.CLASS_LABELS_BASE) + [c for c in pp.CLASS_LABELS_BASE_NOVEL
                                             if c not in pp.CLASS_LABELS_BASE]
    map30 = np.array([sn_names.index(n) if n in sn_names else -1 for n in pp_names], dtype=np.int64)
    shared = [i for i, v in enumerate(map30) if v >= 0]
    print("[xdom] sn classes %d, pp classes %d, shared %d" % (len(sn_names), len(pp_names), len(shared)))
    print("[xdom] pp classes without sn match:", [pp_names[i] for i, v in enumerate(map30) if v < 0])

    num_classes = len(sn_names)
    ds = build_dataset(cfg.data.val)
    n = len(ds) if not args.max_scenes else min(len(ds), args.max_scenes)
    inter = np.zeros(num_classes, np.int64)
    union = np.zeros(num_classes, np.int64)
    tgt = np.zeros(num_classes, np.int64)

    for i in range(n):
        d = ds[i]
        seg = d.pop("segment")
        d.pop("name", None)
        for k in list(d.keys()):
            if isinstance(d[k], torch.Tensor):
                d[k] = d[k].to(dev)
        n_pts = int(d["coord"].shape[0])
        logits = torch.zeros((n_pts, num_classes), dtype=torch.float32, device=dev)
        for s in range(0, n_pts, args.chunk):
            e = min(s + args.chunk, n_pts)
            sub = {k: v[s:e] for k, v in d.items() if isinstance(v, torch.Tensor) and v.shape[0] == n_pts}
            sub["offset"] = torch.tensor([e - s], device=dev)
            with torch.no_grad():
                logits[s:e] = model(sub)["seg_logits"]
        pred = logits.argmax(1).cpu().numpy().astype(np.int64)
        gt30 = (seg.cpu().numpy() if torch.is_tensor(seg) else np.asarray(seg)).astype(np.int64)
        gt = np.full(gt30.shape, -1, dtype=np.int64)
        ok = (gt30 >= 0) & (gt30 < len(map30))
        gt[ok] = map30[gt30[ok]]
        a, b, c, _ = intersection_and_union(pred, gt, num_classes, -1)
        inter += a; union += b; tgt += c
        if (i + 1) % 10 == 0:
            print("[xdom] %d/%d" % (i + 1, n), flush=True)

    iou = inter / (union + 1e-10)
    present = tgt > 0
    print("=" * 80)
    print("shared classes with GT: %d / %d" % (int((present & (union > 0)).sum()), len(shared)))
    print("mIoU over shared classes with GT: %.4f" % float(np.mean(iou[present])))
    print("mIoU over shared classes (zeros included): %.4f" % float(np.mean(iou[np.array(shared)])))
    rows = sorted([(sn_names[j], float(iou[j]), int(tgt[j])) for j in shared if tgt[j] > 0],
                  key=lambda x: -x[1])
    print("top classes:", [(a, round(b, 3)) for a, b, _ in rows[:8]])
    print("bottom classes:", [(a, round(b, 3)) for a, b, _ in rows[-8:]])
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(dict(n=n, shared=shared,
                       per_class={sn_names[j]: float(iou[j]) for j in shared},
                       gt_points={sn_names[j]: int(tgt[j]) for j in shared},
                       miou_shared=float(np.mean(iou[present]))), open(args.out, "w"))


if __name__ == "__main__":
    main()
