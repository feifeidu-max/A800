#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Spatial-coherence presence probe.

For each class, compute the largest 6-connected component of its predicted mask on the
0.02 m voxel grid. Spurious classes are expected to be scattered; real classes have a
large component. Then test:
  - presence precision/recall of largest-component thresholds
  - HM of hard-suppressing classes whose largest component is below a threshold
  - combined with predicted mass
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pointcept.datasets import build_dataset
from pointcept.engines.defaults import create_ddp_model, default_config_parser, default_setup
from pointcept.models import build_model
from pointcept.utils.misc import intersection_and_union


def largest_cc(keys, counts):
    """keys: unique int64 voxel keys; counts: points per key. Returns (largest size, n_comp)."""
    if len(keys) == 0:
        return 0, 0
    c = np.stack([(keys // (1 << 42)) & 0x1FFFFF,
                  (keys // (1 << 21)) & 0x1FFFFF,
                  keys & 0x1FFFFF], 1).astype(np.int64)
    rows, cols = [], []
    for off in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        nk = ((c[:, 0] + off[0]) << 42) | ((c[:, 1] + off[1]) << 21) | (c[:, 2] + off[2])
        idx = np.searchsorted(keys, nk)
        idx = np.clip(idx, 0, len(keys) - 1)
        m = keys[idx] == nk
        rows.append(np.nonzero(m)[0])
        cols.append(idx[m])
    r = np.concatenate(rows)
    cc = np.concatenate(cols)
    if len(r) == 0:
        return int(counts.max()), len(keys)
    g = coo_matrix((np.ones(len(r)), (r, cc)), shape=(len(keys), len(keys)))
    ncomp, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab, weights=counts)
    return int(sizes.max()), int(ncomp)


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
    ap.add_argument("--thrs", default="20,50,100,200,500")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.config_file, {"save_path": "/tmp/coh", "vis": None, "resume": True})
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
    LC, MASS, PRES = [], [], []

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
        labels = prob.argmax(1).cpu().numpy().astype(np.int64)
        gt = (seg.cpu().numpy() if torch.is_tensor(seg) else np.asarray(seg)).astype(np.int64)
        valid = gt >= 0
        add("baseline", *intersection_and_union(labels, gt, num_classes, -1))

        pi_gt = np.bincount(gt[valid], minlength=num_classes).astype(np.float64)
        pi_gt /= max(pi_gt.sum(), 1)
        pi_pr = np.bincount(labels, minlength=num_classes).astype(np.float64)
        pi_pr /= max(pi_pr.sum(), 1)
        present = pi_gt > 0

        gc = d["grid_coord"].cpu().numpy().astype(np.int64)
        mn = gc.min(0)
        g = gc - mn
        key_all = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
        lc = np.zeros(num_classes, dtype=np.int64)
        for c in range(num_classes):
            m = labels == c
            if not m.any():
                continue
            u, cnt = np.unique(key_all[m], return_counts=True)
            lc[c], _ = largest_cc(u, cnt)
        LC.append(lc)
        MASS.append(pi_pr)
        PRES.append(present)

        for t in [float(x) for x in args.thrs.split(",") if x.strip()]:
            keep = torch.as_tensor(lc >= t, device=dev, dtype=torch.bool)
            lab = logp.masked_fill(~keep[None, :], -1e4).argmax(1).cpu().numpy().astype(np.int64)
            add("suppress_cc_%d" % t, *intersection_and_union(lab, gt, num_classes, -1))
            # combined: cc OR mass
            keep2 = torch.as_tensor((lc >= t) | (pi_pr >= 0.01), device=dev, dtype=torch.bool)
            lab2 = logp.masked_fill(~keep2[None, :], -1e4).argmax(1).cpu().numpy().astype(np.int64)
            add("suppress_cc%d_or_mass" % t, *intersection_and_union(lab2, gt, num_classes, -1))
        if (i + 1) % 20 == 0:
            print("[coh] %d/%d" % (i + 1, n), flush=True)

    LC = np.stack(LC); MASS = np.stack(MASS); PRES = np.stack(PRES)
    fp = PRES.reshape(-1)
    order = np.argsort(LC.reshape(-1))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    npos = fp.sum(); nneg = len(fp) - npos
    auc = (ranks[fp == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    print("=" * 90)
    print("largest-component presence AUC %.4f | mean #present %.2f" % (auc, PRES.sum(1).mean()))
    for t in [20, 50, 100, 200, 500, 1000]:
        pred = LC >= t
        tp = (pred * PRES).sum(); fpp = (pred * (1 - PRES)).sum(); fn = ((1 - pred) * PRES).sum()
        p = tp / max(tp + fpp, 1e-9); r = tp / max(tp + fn, 1e-9)
        print("  thr %4d: set %.1f  prec %.3f  rec %.3f  F1 %.3f" % (
            t, pred.sum(1).mean(), p, r, 2 * p * r / max(p + r, 1e-9)))
    for name in sorted(variants):
        m = metrics(*variants[name], num_bases)
        print("%-24s HM %.4f base %.4f novel %.4f" % (name, m["hm"], m["base"], m["novel"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out.replace(".json", ".npz"), LC=LC, MASS=MASS, PRES=PRES)
        json.dump(dict(auc=float(auc), variants={k: metrics(*v, num_bases) for k, v in variants.items()}),
                  open(args.out, "w"))


if __name__ == "__main__":
    main()
