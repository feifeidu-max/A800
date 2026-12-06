#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit the oracle prior-correction gain.

Checks, on a subset of val scenes:
  1. rank of the GT class in the baseline logits (is the info there but suppressed?)
  2. placebo: replace the scene GT histogram by another scene's GT histogram
  3. presence-only oracle (binary class set, no proportions)
  4. marginal matching + overall accuracy before/after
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
    acc = inter / (target + 1e-10)
    base = float(np.mean(iou[:num_bases]))
    novel = float(np.mean(iou[num_bases:]))
    hm = 2 * base * novel / (base + novel + 1e-10)
    return dict(mIoU=float(np.mean(iou)), base=base, novel=novel, hm=hm,
                allAcc=float(inter.sum() / max(target.sum(), 1)),
                baseAcc=float(np.mean(acc[:num_bases])),
                novelAcc=float(np.mean(acc[num_bases:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.config_file, {"save_path": "/tmp/audit_d1", "vis": None, "resume": True})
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

    rank_hist = np.zeros(60, dtype=np.int64)
    variants = {}
    hists = []
    per_scene = []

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
        for s in range(0, n_pts, args.chunk):
            e = min(s + args.chunk, n_pts)
            sub = {k: v[s:e] for k, v in d.items() if isinstance(v, torch.Tensor) and v.shape[0] == n_pts}
            sub["offset"] = torch.tensor([e - s], device=dev)
            with torch.no_grad():
                logits[s:e] = model(sub)["seg_logits"]
        prob = F.softmax(logits, dim=-1)
        logp = torch.log(prob.clamp_min(1e-12))
        gt = (seg.cpu().numpy() if isinstance(seg, torch.Tensor) else np.asarray(seg)).astype(np.int64)
        valid = gt >= 0

        # rank of GT class
        order = torch.argsort(logits, dim=1, descending=True)
        gt_t = torch.as_tensor(np.clip(gt, 0, num_classes - 1), device=dev)
        rank = (order == gt_t[:, None]).float().argmax(1).cpu().numpy()
        rank = np.clip(rank, 0, 59)
        rank_hist += np.bincount(rank[valid], minlength=60)

        labels = prob.argmax(1).cpu().numpy().astype(np.int64)
        add("baseline", *intersection_and_union(labels, gt, num_classes, -1))

        pi_gt = np.bincount(gt[valid], minlength=num_classes).astype(np.float64)
        pi_gt /= max(pi_gt.sum(), 1)
        pi_pr = np.bincount(labels, minlength=num_classes).astype(np.float64)
        pi_pr /= max(pi_pr.sum(), 1)
        hists.append(pi_gt)
        log_pr = torch.log(torch.as_tensor(pi_pr, device=dev, dtype=torch.float32) + 1e-4)

        def apply(name, pi):
            lg = torch.log(torch.as_tensor(pi, device=dev, dtype=torch.float32) + 1e-4)
            lab = (logp + args.tau * (lg - log_pr)).argmax(1).cpu().numpy().astype(np.int64)
            add(name, *intersection_and_union(lab, gt, num_classes, -1))
            # marginal after correction
            h = np.bincount(lab, minlength=num_classes).astype(np.float64)
            return h / max(h.sum(), 1)

        marg_true = apply("true_hist", pi_gt)
        # placebo: previous scene's gt hist (always a different scene for i>0)
        apply("shuffled_hist", hists[i - 1] if i > 0 else pi_gt)
        # presence-only
        pres = (pi_gt > 0).astype(np.float64)
        pres /= max(pres.sum(), 1)
        apply("presence_only", pres)

        per_scene.append(dict(name=str(i), n=int(seg.numel()) if torch.is_tensor(seg) else int(np.asarray(seg).size),
                              js_pred_gt=float(np.sum(pi_gt * np.log((pi_gt + 1e-12) / (pi_pr + 1e-12)))),
                              js_corr_gt=float(np.sum(pi_gt * np.log((pi_gt + 1e-12) / (marg_true + 1e-12))))))
        if (i + 1) % 10 == 0:
            print("[audit] %d/%d" % (i + 1, n), flush=True)

    print("=" * 90)
    print("GT-class rank distribution over %d scenes (valid points):" % n)
    tot = rank_hist.sum()
    for k in [0, 1, 2, 3, 4, 5, 10, 20, 30]:
        print("  rank<=%2d : %.4f" % (k, rank_hist[: k + 1].sum() / max(tot, 1)))
    print("  rank>30   : %.4f" % (rank_hist[31:].sum() / max(tot, 1)))
    print("=" * 90)
    for name, (inter, union, target, output) in variants.items():
        m = metrics(inter, union, target, output, num_bases)
        print("%-16s mIoU %.4f base %.4f novel %.4f HM %.4f | allAcc %.4f baseAcc %.4f novelAcc %.4f"
              % (name, m["mIoU"], m["base"], m["novel"], m["hm"], m["allAcc"], m["baseAcc"], m["novelAcc"]))
    print("=" * 90)
    js0 = np.mean([s["js_pred_gt"] for s in per_scene])
    js1 = np.mean([s["js_corr_gt"] for s in per_scene])
    print("mean KL(pred||gt) before %.4f after %.4f" % (js0, js1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(dict(rank_hist=rank_hist.tolist(),
                       variants={k: metrics(*v, num_bases) for k, v in variants.items()},
                       per_scene=per_scene), open(args.out, "w"))


if __name__ == "__main__":
    main()
