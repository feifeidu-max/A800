#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Work-2 kill-or-go diagnostics for GFS-PCS (one fold, val split).

D1: class-prior correction arms (oracle uses GT labels -> upper bound only)
    - match : logp + tau*log(pi_gt)                 (absolute prior matching, oracle)
    - ratio : logp + tau*(log pi_gt - log pi_pred)  (correct scene-level bias, oracle)
    - boost : logp - tau*log(pi_pred)               (M3 as written in the plan, label-free)
D2: label-free transductive prototype refinement (M1 candidate)
    backbone runs once per fragment; the head is re-run per alpha (head is cheap).
    alpha=0 is a built-in sanity arm that must reproduce the baseline exactly.
D3: scene-level predicted / GT class priors (saved for offline JS analysis)

The baseline path mirrors GFSSemSegTester.one_regis_test.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets import collate_fn
from pointcept.engines.defaults import default_config_parser, default_setup
from pointcept.engines.test import GFSSemSegTester
from pointcept.models.utils.structure import Point
from pointcept.utils.misc import intersection_and_union


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-file", required=True)
    p.add_argument("--weight", default=None)
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--taus", default="0.25,0.5,1.0")
    p.add_argument("--alphas", default="0,0.1,0.25,0.5")
    p.add_argument("--conf-q", type=float, default=0.2)
    p.add_argument("--min-points", type=int, default=100)
    p.add_argument("--refine", choices=["novel", "all"], default="novel")
    p.add_argument("--prior-eps", type=float, default=1e-4)
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--sanity", action="store_true")
    return p.parse_args()


def scene_metrics(inter, union, target, output, num_bases):
    iou = inter / (union + 1e-10)
    base = float(np.mean(iou[:num_bases]))
    novel = float(np.mean(iou[num_bases:]))
    hm = 2.0 * base * novel / (base + novel + 1e-10)
    return dict(
        mIoU=float(np.mean(iou)),
        base=base,
        novel=novel,
        hm=hm,
        iou_class=[float(x) for x in iou],
    )


def head_logits(model, feat, base_proto, novel_proto):
    """Replicates RegisTrainSegmentor.forward after the backbone."""
    out_fg_b, out_fg_n, out_bg = model.orthogonal_decompose(
        feat, base_proto, novel_proto
    )
    n, c = feat.shape
    pb = model.classifier(out_fg_b.reshape(n * model.num_base, c)).view(
        n, model.num_base
    )
    fn = torch.cat([out_bg, out_fg_n], dim=1)
    pn = model.classifier_n(fn.reshape(n * (1 + model.num_novel), c)).view(
        n, 1 + model.num_novel
    )
    return torch.cat([pb, pn[:, 1:]], dim=1)


def to_orig(prob_vox, data_dict, segment, device):
    if "origin_segment" in data_dict.keys():
        inv = data_dict["inverse"]
        if isinstance(inv, torch.Tensor):
            inv_t = inv.to(device).long()
        else:
            inv_t = torch.as_tensor(inv, device=device, dtype=torch.long)
        return prob_vox[inv_t], data_dict["origin_segment"]
    return prob_vox, segment


def main():
    args = parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    options = {"save_path": args.workdir, "vis": None, "resume": True}
    if args.weight:
        options["weight"] = args.weight
    cfg = default_config_parser(args.config_file, options)
    cfg = default_setup(cfg)

    tester = GFSSemSegTester(cfg, verbose=True)
    model = tester.model
    model.eval()
    dataset = tester.test_loader.dataset
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=tester.collate_fn,
    )
    device = torch.device("cuda:0")

    num_classes = int(cfg.data.num_base_novels)
    num_bases = int(cfg.data.num_bases)
    ignore_index = int(cfg.data.ignore_index)
    assert hasattr(model, "novel_proto"), "expect RegisTrainSegmentor"
    print(
        "[diag] classes=%d base=%d novel=%d weight=%s workers=%d"
        % (num_classes, num_bases, num_classes - num_bases, cfg.weight, args.num_workers),
        flush=True,
    )

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    prior_arms = []
    for t in taus:
        prior_arms.append(("match_tau%.2f" % t, "match", t))
        prior_arms.append(("ratio_tau%.2f" % t, "ratio", t))
        prior_arms.append(("boost_tau%.2f" % t, "boost", t))

    meters = {}
    per_scene = []
    n_refined_stat = {a: [] for a in alphas}
    sanity_done = False

    def add(name, inter, union, target, output):
        if name not in meters:
            meters[name] = [np.zeros(num_classes, np.int64) for _ in range(4)]
        for k, v in enumerate([inter, union, target, output]):
            meters[name][k] += v

    t_start = time.time()
    for idx, data_dict in enumerate(loader):
        if args.max_scenes and idx >= args.max_scenes:
            break
        t0 = time.time()
        data_dict = data_dict[0]
        fragment_list = data_dict.pop("fragment_list")
        segment = data_dict.pop("segment")
        data_name = data_dict.pop("name")
        n_vox = int(segment.size)

        # ---- pass A: backbone once per fragment, store feats + index/offset ----
        pred_vox = torch.zeros(
            (n_vox, num_classes), dtype=torch.float32, device=device
        )
        feat_acc = None
        cnt = torch.zeros((n_vox, 1), dtype=torch.float32, device=device)
        frag_feats, frag_idx, frag_off = [], [], []
        for i in range(len(fragment_list)):
            input_dict = collate_fn([fragment_list[i]])
            for k in list(input_dict.keys()):
                if isinstance(input_dict[k], torch.Tensor):
                    input_dict[k] = input_dict[k].to(device, non_blocking=True)
            idx_part = input_dict["index"]
            off = [int(be) for be in input_dict["offset"]]
            with torch.no_grad():
                point = model.backbone(Point(dict(input_dict)))
                feat = point.feat if hasattr(point, "feat") else point
                logits = head_logits(
                    model, feat, model.base_proto.data, model.novel_proto.data
                )
                if args.sanity and not sanity_done:
                    ref = model(dict(input_dict))["seg_logits"]
                    print(
                        "[sanity] max|head-ref| = %.3e"
                        % float((logits - ref).abs().max()),
                        flush=True,
                    )
                    sanity_done = True
                prob = F.softmax(logits, dim=-1)
                if feat_acc is None:
                    feat_acc = torch.zeros(
                        (n_vox, feat.shape[1]), dtype=torch.float32, device=device
                    )
                bs = 0
                for be in off:
                    pred_vox[idx_part[bs:be]] += prob[bs:be]
                    feat_acc[idx_part[bs:be]] += feat[bs:be].float()
                    cnt[idx_part[bs:be]] += 1.0
                    bs = be
            frag_feats.append(feat.detach())
            frag_idx.append(idx_part)
            frag_off.append(off)
        feat_mean = feat_acc / cnt.clamp_min(1.0)

        prob_orig, seg_eval = to_orig(pred_vox, data_dict, segment, device)
        seg_np = (
            seg_eval.cpu().numpy() if isinstance(seg_eval, torch.Tensor) else np.asarray(seg_eval)
        ).astype(np.int64)

        # ---- baseline ----
        labels = prob_orig.argmax(1).cpu().numpy().astype(np.int64)
        add(
            "baseline",
            *intersection_and_union(labels, seg_np, num_classes, ignore_index)
        )

        # ---- D3: priors ----
        valid = seg_np >= 0
        gt_hist = np.bincount(seg_np[valid], minlength=num_classes).astype(np.float64)
        gt_hist /= max(gt_hist.sum(), 1.0)
        pr_hist = np.bincount(labels, minlength=num_classes).astype(np.float64)
        pr_hist /= max(pr_hist.sum(), 1.0)

        # ---- D1: prior arms ----
        p = prob_orig / prob_orig.sum(1, keepdim=True).clamp_min(1e-12)
        logp = torch.log(p.clamp_min(1e-12))
        eps = args.prior_eps
        log_gt = torch.log(
            torch.as_tensor(gt_hist, device=device, dtype=torch.float32) + eps
        )
        log_pr = torch.log(
            torch.as_tensor(pr_hist, device=device, dtype=torch.float32) + eps
        )
        for name, mode, tau in prior_arms:
            if mode == "match":
                adj = logp + tau * log_gt
            elif mode == "ratio":
                adj = logp + tau * (log_gt - log_pr)
            else:
                adj = logp - tau * log_pr
            lab_t = adj.argmax(1).cpu().numpy().astype(np.int64)
            add(
                "d1_" + name,
                *intersection_and_union(lab_t, seg_np, num_classes, ignore_index)
            )

        # ---- D2: label-free prototype refinement (M1) ----
        pv = pred_vox / pred_vox.sum(1, keepdim=True).clamp_min(1e-12)
        conf, plab = pv.max(1)
        classes = (
            list(range(num_bases, num_classes))
            if args.refine == "novel"
            else list(range(num_classes))
        )
        base_p0 = model.base_proto.data.clone()
        novel_p0 = model.novel_proto.data.clone()
        protos = {}
        for c in classes:
            m = plab == c
            if int(m.sum()) < args.min_points:
                continue
            if args.conf_q > 0:
                thr = torch.quantile(conf[m], 1.0 - args.conf_q)
                sel = m & (conf >= thr)
            else:
                sel = m
            if int(sel.sum()) < max(10, args.min_points // 4):
                continue
            w = conf[sel]
            mu = F.normalize(
                (w[:, None] * feat_mean[sel]).sum(0) / w.sum().clamp_min(1e-12),
                dim=0,
            )
            protos[c] = mu
        for alpha in alphas:
            bp = base_p0.clone()
            np_ = novel_p0.clone()
            n_ref = 0
            for c, mu in protos.items():
                if c >= num_bases:
                    j = c - num_bases
                    p0 = F.normalize(novel_p0[j], dim=0)
                    np_[j] = F.normalize((1.0 - alpha) * p0 + alpha * mu, dim=0)
                else:
                    p0 = F.normalize(base_p0[c], dim=0)
                    bp[c] = F.normalize((1.0 - alpha) * p0 + alpha * mu, dim=0)
                n_ref += 1
            pred_a = torch.zeros(
                (n_vox, num_classes), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                for feat, idx_part, off in zip(frag_feats, frag_idx, frag_off):
                    prob = F.softmax(head_logits(model, feat, bp, np_), dim=-1)
                    bs = 0
                    for be in off:
                        pred_a[idx_part[bs:be]] += prob[bs:be]
                        bs = be
            prob_a, _ = to_orig(pred_a, data_dict, segment, device)
            lab_a = prob_a.argmax(1).cpu().numpy().astype(np.int64)
            add(
                "d2_alpha%.2f" % alpha,
                *intersection_and_union(lab_a, seg_np, num_classes, ignore_index),
            )
            n_refined_stat[alpha].append(n_ref)

        per_scene.append(
            dict(
                name=str(data_name),
                n_points=int(seg_np.size),
                pred_hist=pr_hist.tolist(),
                gt_hist=gt_hist.tolist(),
                t_sec=round(time.time() - t0, 2),
            )
        )
        if (idx + 1) % 20 == 0 or idx == 0:
            print(
                "[diag] scene %d/%d %s n=%d t=%.1fs elapsed=%.0fs"
                % (
                    idx + 1,
                    len(loader),
                    data_name,
                    seg_np.size,
                    time.time() - t0,
                    time.time() - t_start,
                ),
                flush=True,
            )

    results = dict(
        config=os.path.abspath(args.config_file),
        weight=cfg.weight,
        n_scenes=len(per_scene),
        num_classes=num_classes,
        num_bases=num_bases,
        refine=args.refine,
        conf_q=args.conf_q,
        min_points=args.min_points,
        prior_eps=args.prior_eps,
        total_sec=round(time.time() - t_start, 1),
        per_scene=per_scene,
    )
    for name, (inter, union, target, output) in meters.items():
        results[name] = scene_metrics(inter, union, target, output, num_bases)
    results["n_refined_mean"] = {
        "alpha%.2f" % a: float(np.mean(v)) if v else 0.0 for a, v in n_refined_stat.items()
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    print("=" * 80)
    names = ["baseline"] + ["d1_" + n for n, _, _ in prior_arms] + [
        "d2_alpha%.2f" % a for a in alphas
    ]
    for name in names:
        r = results[name]
        print(
            "%-16s mIoU %.4f  base %.4f  novel %.4f  HM %.4f"
            % (name, r["mIoU"], r["base"], r["novel"], r["hm"])
        )
    print("n_refined_mean", results["n_refined_mean"])
    print("[diag] wrote", args.out)


if __name__ == "__main__":
    main()
