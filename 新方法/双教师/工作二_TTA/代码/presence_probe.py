#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label-free scene class-inventory probe (v2, clean).

Per scene, label-free signals per class:
  s_max[c] = max_i cos(feat_i, prototype_c)
  s_top[c] = mean of top-1% cosine similarities
  mass[c]  = predicted point fraction
GT presence (evaluation only) = class has >0 GT points.

Reports:
  - presence-detection AUC for each signal
  - HM of presence-only logit correction with oracle presence
  - HM with s_max/s_top thresholded at fixed values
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


def auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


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
    ap.add_argument("--taus", default="0.25,0.5,1.0")
    ap.add_argument("--smax-thrs", default="0.2,0.3,0.4,0.5")
    ap.add_argument("--stop-thrs", default="0.1,0.2,0.3,0.4")
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--topk", type=float, default=0.01)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.config_file, {"save_path": "/tmp/presence", "vis": None, "resume": True})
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
    proto = F.normalize(torch.cat([model.base_proto.data, model.novel_proto.data], 0).float(), dim=1)

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    smax_thrs = [float(x) for x in args.smax_thrs.split(",") if x.strip()]
    stop_thrs = [float(x) for x in args.stop_thrs.split(",") if x.strip()]

    variants = {}

    def add(name, inter, union, target, output):
        if name not in variants:
            variants[name] = [np.zeros(num_classes, np.int64) for _ in range(4)]
        for k, v in enumerate([inter, union, target, output]):
            variants[name][k] += v

    S_MAX, S_TOP, S_CONF, MASS, PRES = [], [], [], [], []

    for i in range(n):
        d = ds[i]
        seg = d.pop("segment")
        d.pop("name", None)
        for k in list(d.keys()):
            if isinstance(d[k], torch.Tensor):
                d[k] = d[k].to(dev)
        n_pts = int(d["coord"].shape[0])
        logits = torch.zeros((n_pts, num_classes), dtype=torch.float32, device=dev)
        s_max = torch.full((num_classes,), -1.0, device=dev)
        s_top = torch.zeros((num_classes,), device=dev)
        s_conf = torch.zeros((num_classes,), device=dev)
        holder = {}

        def hook(module, inp, out):
            holder["feat"] = out.feat if hasattr(out, "feat") else out

        h = model.backbone.register_forward_hook(hook)
        n_chunks = 0
        try:
            for s in range(0, n_pts, args.chunk):
                e = min(s + args.chunk, n_pts)
                sub = {k: v[s:e] for k, v in d.items() if isinstance(v, torch.Tensor) and v.shape[0] == n_pts}
                sub["offset"] = torch.tensor([e - s], device=dev)
                with torch.no_grad():
                    lg = model(sub)["seg_logits"]
                    logits[s:e] = lg
                    s_conf = torch.maximum(s_conf, F.softmax(lg, dim=-1).max(0).values)
                    f = F.normalize(holder["feat"].float(), dim=1)
                    sim = f @ proto.t()
                    s_max = torch.maximum(s_max, sim.max(0).values)
                    kk = max(1, int(sim.shape[0] * args.topk))
                    s_top += sim.topk(kk, dim=0).values.mean(0)
                n_chunks += 1
        finally:
            h.remove()
        s_top /= max(n_chunks, 1)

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
        log_pr = torch.log(torch.as_tensor(pi_pr, device=dev, dtype=torch.float32) + 1e-4)
        presence = (pi_gt > 0).astype(np.float64)

        S_MAX.append(s_max.cpu().numpy())
        S_TOP.append(s_top.cpu().numpy())
        S_CONF.append(s_conf.cpu().numpy())
        MASS.append(pi_pr)
        PRES.append(presence)

        def apply(name, pres_vec, tau):
            v = np.asarray(pres_vec, dtype=np.float64)
            if v.sum() <= 0:
                return
            v = v / v.sum()
            lg = torch.log(torch.as_tensor(v, device=dev, dtype=torch.float32) + 1e-4)
            lab = (logp + tau * (lg - log_pr)).argmax(1).cpu().numpy().astype(np.int64)
            add(name, *intersection_and_union(lab, gt, num_classes, -1))

        for tau in taus:
            apply("presence_oracle_tau%.2f" % tau, presence, tau)
            apply("smax_tau%.2f" % tau, (s_max.cpu().numpy() >= 0.3), tau)
            apply("stop_tau%.2f" % tau, (s_top.cpu().numpy() >= 0.2), tau)
            apply("sconf_tau%.2f" % tau, (s_conf.cpu().numpy() >= 0.5), tau)
        if (i + 1) % 20 == 0:
            print("[presence] %d/%d" % (i + 1, n), flush=True)

    S_MAX = np.stack(S_MAX); S_TOP = np.stack(S_TOP); S_CONF = np.stack(S_CONF)
    MASS = np.stack(MASS); PRES = np.stack(PRES)
    fp = PRES.reshape(-1)
    print("=" * 90)
    print("presence AUC over %d scenes: s_max %.4f | s_top %.4f | s_conf %.4f | mass %.4f" % (
        n, auc(S_MAX.reshape(-1), fp), auc(S_TOP.reshape(-1), fp),
        auc(S_CONF.reshape(-1), fp), auc(MASS.reshape(-1), fp)))
    print("mean #present %.2f | #predicted %.2f | s_max>=0.3 %.2f" % (
        PRES.sum(1).mean(), (MASS > 0).sum(1).mean(), (S_MAX >= 0.3).sum(1).mean()))
    for name in sorted(variants):
        m = metrics(*variants[name], num_bases)
        print("%-24s HM %.4f base %.4f novel %.4f" % (name, m["hm"], m["base"], m["novel"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out.replace(".json", ".npz"), S_MAX=S_MAX, S_TOP=S_TOP, S_CONF=S_CONF,
                 MASS=MASS, PRES=PRES)
        json.dump(dict(n=n, auc=dict(smax=auc(S_MAX.reshape(-1), fp), stop=auc(S_TOP.reshape(-1), fp),
                                     sconf=auc(S_CONF.reshape(-1), fp), mass=auc(MASS.reshape(-1), fp)),
                       variants={k: metrics(*v, num_bases) for k, v in variants.items()}), open(args.out, "w"))


if __name__ == "__main__":
    main()
