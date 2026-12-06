#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Decompose the presence-oracle gain: suppression of absent classes vs boosting of missed ones.

Arms:
  baseline
  suppress_oracle      : hard-suppress classes with zero GT points (oracle)
  suppress_mass_*      : hard-suppress classes with predicted mass below threshold
  suppress_conf_*      : hard-suppress classes with max softmax below threshold
  soft_conf_gamma_*    : adj = logp + gamma*log(s_conf) (soft presence prior)
  boost_missed_oracle  : only boost classes present in GT but with tiny predicted mass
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
from pointcept.utils.misc import intersection_and_union


def metrics(inter, union, target, output, num_bases):
    iou = inter / (union + 1e-10)
    base = float(np.mean(iou[:num_bases]))
    novel = float(np.mean(iou[num_bases:]))
    hm = 2 * base * novel / (base + novel + 1e-10)
    return dict(mIoU=float(np.mean(iou)), base=base, novel=novel, hm=hm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--mass-thrs", default="0.001,0.002,0.005")
    ap.add_argument("--conf-thrs", default="0.3,0.5,0.7")
    ap.add_argument("--gammas", default="0.5,1.0,2.0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.config_file, {"save_path": "/tmp/suppress", "vis": None, "resume": True})
    cfg = default_setup(cfg)
    model = create_ddp_model(build_model(cfg.model).cuda(), broadcast_buffers=False)
    ckpt = torch.load(args.weight, map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    dev = torch.device("cuda:0")

    num_classes = int(cfg.data.num_base_novels)
    num_bases = int(cfg.data.num_bases)
    ds = build_dataset(cfg.data.val)
    n = min(args.n, len(ds))
    variants = {}

    def add(name, inter, union, target, output):
        if name not in variants:
            variants[name] = [np.zeros(num_classes, np.int64) for _ in range(4)]
        for k, v in enumerate([inter, union, target, output]):
            variants[name][k] += v

    for i in range(n):
        d = ds[i]
        seg = d.pop("segment")
        d.pop("name", None)
        for k in list(d.keys()):
            if isinstance(d[k], torch.Tensor):
                d[k] = d[k].to(dev)
        n_pts = int(d["coord"].shape[0])
        logits = torch.zeros((n_pts, num_classes), dtype=torch.float32, device=dev)
        s_conf = torch.zeros((num_classes,), device=dev)
        for s in range(0, n_pts, args.chunk):
            e = min(s + args.chunk, n_pts)
            sub = {k: v[s:e] for k, v in d.items() if isinstance(v, torch.Tensor) and v.shape[0] == n_pts}
            sub["offset"] = torch.tensor([e - s], device=dev)
            with torch.no_grad():
                lg = model(sub)["seg_logits"]
                logits[s:e] = lg
                s_conf = torch.maximum(s_conf, F.softmax(lg, dim=-1).max(0).values)
        prob = F.softmax(logits, dim=-1)
        logp = torch.log(prob.clamp_min(1e-12))
        gt = (seg.cpu().numpy() if torch.is_tensor(seg) else np.asarray(seg)).astype(np.int64)
        valid = gt >= 0
        labels = prob.argmax(1).cpu().numpy().astype(np.int64)
        add("baseline", *intersection_and_union(labels, gt, num_classes, -1))

        pi_gt = np.bincount(gt[valid], minlength=num_classes).astype(np.float64)
        pi_gt /= max(pi_gt.sum(), 1)
        pi_pr = np.bincount(labels, minlength=num_classes).astype(np.float64)
        pi_pr /= max(pi_pr.sum(), 1)
        present = pi_gt > 0
        log_pr = torch.log(torch.as_tensor(pi_pr, device=dev, dtype=torch.float32) + 1e-4)

        def emit(name, adj):
            lab = adj.argmax(1).cpu().numpy().astype(np.int64)
            add(name, *intersection_and_union(lab, gt, num_classes, -1))

        # 1) hard suppress absent (oracle)
        keep = torch.as_tensor(present, device=dev, dtype=torch.bool)
        emit("suppress_oracle", logp.masked_fill(~keep[None, :], -1e4))
        # 2) hard suppress low-mass / low-conf
        for t in [float(x) for x in args.mass_thrs.split(",") if x.strip()]:
            keep = torch.as_tensor(pi_pr >= t, device=dev, dtype=torch.bool)
            emit("suppress_mass_%.3f" % t, logp.masked_fill(~keep[None, :], -1e4))
        for t in [float(x) for x in args.conf_thrs.split(",") if x.strip()]:
            keep = s_conf >= t
            emit("suppress_conf_%.2f" % t, logp.masked_fill(~keep[None, :], -1e4))
        # 3) soft presence prior
        for g in [float(x) for x in args.gammas.split(",") if x.strip()]:
            lg = g * torch.log(s_conf.clamp_min(1e-4))
            emit("soft_conf_gamma%.1f" % g, logp + lg[None, :])
        # 4) oracle boost of missed classes only (present but mass < 0.002)
        missed = present & (pi_pr < 0.002)
        if missed.sum() > 0:
            target = pi_pr.copy()
            target[missed] = 0.002
            target /= target.sum()
            lt = torch.log(torch.as_tensor(target, device=dev, dtype=torch.float32) + 1e-4)
            emit("boost_missed_oracle", logp + 0.5 * (lt - log_pr))
        if (i + 1) % 20 == 0:
            print("[suppress] %d/%d" % (i + 1, n), flush=True)

    print("=" * 90)
    for name in sorted(variants):
        m = metrics(*variants[name], num_bases)
        print("%-26s HM %.4f base %.4f novel %.4f" % (name, m["hm"], m["base"], m["novel"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({k: metrics(*v, num_bases) for k, v in variants.items()}, open(args.out, "w"))


if __name__ == "__main__":
    main()
