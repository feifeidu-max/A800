#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Multi-crop consistency as a label-free class-inventory signal (official test protocol).

For every crop f and class c compute the expected class mass m_fc = mean_i p_c(i).
Signals:
  frac_hits   : fraction of crops with m_fc >= 1e-4
  frac_hits_b : fraction of crops with m_fc >= 1e-3
  mean_mass   : mean_f m_fc
  med_mass    : median_f m_fc
GT presence (evaluation only) = class has >0 GT points.

Arms: hard-suppress classes below a consistency threshold; soft prior from consistency.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset, collate_fn
from pointcept.engines.defaults import create_ddp_model, default_config_parser, default_setup
from pointcept.engines.test import GFSSemSegTester
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.misc import intersection_and_union


def head_logits(model, feat, bp, np_):
    ob, on, og = model.orthogonal_decompose(feat, bp, np_)
    n, c = feat.shape
    pb = model.classifier(ob.reshape(n * model.num_base, c)).view(n, model.num_base)
    fn = torch.cat([og, on], dim=1)
    pn = model.classifier_n(fn.reshape(n * (1 + model.num_novel), c)).view(n, 1 + model.num_novel)
    return torch.cat([pb, pn[:, 1:]], dim=1)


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
    ap.add_argument("--frag-stride", type=int, default=1)
    ap.add_argument("--frac-thrs", default="0.2,0.3,0.5,0.7,0.9")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = default_config_parser(args.config_file, {"save_path": "/tmp/cropcoh", "vis": None, "resume": True})
    cfg = default_setup(cfg)
    model = build_model(cfg.model).cuda()
    ckpt = torch.load(args.weight, map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    dev = torch.device("cuda:0")

    num_classes = int(cfg.data.num_base_novels)
    num_bases = int(cfg.data.num_bases)
    ds = build_dataset(cfg.data.test)
    n = min(args.n, len(ds))
    print("[crop] test dataset", len(ds), "using", n, flush=True)

    variants = {}
    FRAC, FRACB, MEANM, MEDM, PRES = [], [], [], [], []

    def add(name, inter, union, target, output):
        if name not in variants:
            variants[name] = [np.zeros(num_classes, np.int64) for _ in range(4)]
        for k, v in enumerate([inter, union, target, output]):
            variants[name][k] += v

    for i in range(n):
        d = ds[i]
        frags = d["fragment_list"][:: args.frag_stride]
        seg = d["segment"]
        if "origin_segment" in d:
            inv = torch.as_tensor(d["inverse"], device=dev, dtype=torch.long)
        else:
            inv = None
        n_vox = int(seg.size)
        prob = torch.zeros((n_vox, num_classes), dtype=torch.float32, device=dev)
        masses = []
        for frag in frags:
            inp = collate_fn([frag])
            for k in list(inp.keys()):
                if isinstance(inp[k], torch.Tensor):
                    inp[k] = inp[k].to(dev)
            idx = inp["index"]
            with torch.no_grad():
                point = model.backbone(Point(dict(inp)))
                feat = point.feat if hasattr(point, "feat") else point
                lg = head_logits(model, feat, model.base_proto.data, model.novel_proto.data)
                pp = F.softmax(lg, dim=-1)
                prob[idx] += pp
            masses.append(pp.mean(0))
        masses = torch.stack(masses)  # [F, 57]

        if inv is not None:
            prob_eval = prob[inv]
            seg_eval = d["origin_segment"]
        else:
            prob_eval = prob
            seg_eval = seg
        gt = (seg_eval.cpu().numpy() if torch.is_tensor(seg_eval) else np.asarray(seg_eval)).astype(np.int64)
        valid = gt >= 0
        logp = torch.log(prob_eval.clamp_min(1e-12) / prob_eval.sum(1, keepdim=True).clamp_min(1e-12))
        labels = prob_eval.argmax(1).cpu().numpy().astype(np.int64)
        add("baseline", *intersection_and_union(labels, gt, num_classes, -1))

        pi_gt = np.bincount(gt[valid], minlength=num_classes).astype(np.float64)
        pi_gt /= max(pi_gt.sum(), 1)
        present = pi_gt > 0
        frac_hits = (masses >= 1e-4).float().mean(0)
        frac_hits_b = (masses >= 1e-3).float().mean(0)
        mean_mass = masses.mean(0)
        med_mass = masses.median(0).values
        FRAC.append(frac_hits.cpu().numpy()); FRACB.append(frac_hits_b.cpu().numpy())
        MEANM.append(mean_mass.cpu().numpy()); MEDM.append(med_mass.cpu().numpy())
        PRES.append(present)

        for t in [float(x) for x in args.frac_thrs.split(",") if x.strip()]:
            keep = frac_hits >= t
            lab = logp.masked_fill(~keep[None, :], -1e4).argmax(1).cpu().numpy().astype(np.int64)
            add("suppress_frac%.1f" % t, *intersection_and_union(lab, gt, num_classes, -1))
            # soft version: pi_target ∝ frac_hits (kept classes only)
            pi_t = (frac_hits * keep).cpu().numpy().astype(np.float64)
            if pi_t.sum() > 0:
                pi_t /= pi_t.sum()
                lg = torch.log(torch.as_tensor(pi_t, device=dev, dtype=torch.float32) + 1e-4)
                pi_pr = np.bincount(labels, minlength=num_classes).astype(np.float64)
                pi_pr /= max(pi_pr.sum(), 1)
                lp = torch.log(torch.as_tensor(pi_pr, device=dev, dtype=torch.float32) + 1e-4)
                lab2 = (logp + 0.5 * (lg - lp)).argmax(1).cpu().numpy().astype(np.int64)
                add("soft_frac%.1f" % t, *intersection_and_union(lab2, gt, num_classes, -1))
        if (i + 1) % 20 == 0:
            print("[crop] %d/%d" % (i + 1, n), flush=True)

    FRAC = np.stack(FRAC); FRACB = np.stack(FRACB); MEANM = np.stack(MEANM); MEDM = np.stack(MEDM)
    PRES = np.stack(PRES)
    fp = PRES.reshape(-1)

    def auc_of(S):
        s = S.reshape(-1)
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        npos = fp.sum(); nneg = len(fp) - npos
        return float((ranks[fp == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))

    print("=" * 90)
    print("crop-consistency presence AUC: frac_hits %.4f | frac_hits_b %.4f | mean_mass %.4f | med_mass %.4f" % (
        auc_of(FRAC), auc_of(FRACB), auc_of(MEANM), auc_of(MEDM)))
    print("mean #present %.2f | mean #frac>=0.5 %.2f" % (PRES.sum(1).mean(), (FRAC >= 0.5).sum(1).mean()))
    for t in [0.2, 0.3, 0.5, 0.7, 0.9]:
        pred = FRAC >= t
        tp = (pred * PRES).sum(); fpp = (pred * (1 - PRES)).sum(); fn = ((1 - pred) * PRES).sum()
        p = tp / max(tp + fpp, 1e-9); r = tp / max(tp + fn, 1e-9)
        print("  frac>=%.1f: set %.1f  prec %.3f  rec %.3f  F1 %.3f" % (
            t, pred.sum(1).mean(), p, r, 2 * p * r / max(p + r, 1e-9)))
    for name in sorted(variants):
        m = metrics(*variants[name], num_bases)
        print("%-22s HM %.4f base %.4f novel %.4f" % (name, m["hm"], m["base"], m["novel"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out.replace(".json", ".npz"), FRAC=FRAC, FRACB=FRACB, MEANM=MEANM, MEDM=MEDM, PRES=PRES)
        json.dump(dict(auc=dict(frac=auc_of(FRAC), fracb=auc_of(FRACB), mean=auc_of(MEANM), med=auc_of(MEDM)),
                       variants={k: metrics(*v, num_bases) for k, v in variants.items()}), open(args.out, "w"))


if __name__ == "__main__":
    main()
