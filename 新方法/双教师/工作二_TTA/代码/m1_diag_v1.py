#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Work-2 kill-or-go diagnostics for GFS-PCS (one fold, val split).

D1: oracle class-prior correction (uses GT labels -> upper bound only, NOT a method)
D2: label-free transductive prototype refinement (M1 candidate); structurally
    never touches labels: the refinement block only receives predictions+features.
D3: scene-level predicted class prior (saved for offline JS-divergence analysis)

Inference/metric protocol is copied from GFSSemSegTester.one_regis_test so that
the baseline column reproduces the logged fold number.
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
from pointcept.utils.misc import intersection_and_union


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-file", required=True)
    p.add_argument("--weight", default=None)
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--taus", default="0.25,0.5,0.75,1.0")
    p.add_argument("--alphas", default="0.5")
    p.add_argument("--conf-q", type=float, default=0.2)
    p.add_argument("--min-points", type=int, default=30)
    p.add_argument("--refine", choices=["novel", "all"], default="novel")
    p.add_argument("--max-scenes", type=int, default=0)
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


def run_fragments(model, fragment_list, n_vox, num_classes, want_feat, device):
    """Sliding-window fragment inference; returns summed softmax probs (+ mean feat)."""
    pred = torch.zeros((n_vox, num_classes), dtype=torch.float32, device=device)
    feat_acc = None
    cnt = torch.zeros((n_vox, 1), dtype=torch.float32, device=device)
    holder = {}

    def hook(module, inp, out):
        holder["feat"] = out.feat if hasattr(out, "feat") else out

    handle = model.backbone.register_forward_hook(hook) if want_feat else None
    try:
        for i in range(len(fragment_list)):
            input_dict = collate_fn([fragment_list[i]])
            for k in list(input_dict.keys()):
                if isinstance(input_dict[k], torch.Tensor):
                    input_dict[k] = input_dict[k].to(device, non_blocking=True)
            idx_part = input_dict["index"]
            with torch.no_grad():
                out = model(input_dict)
                prob = F.softmax(out["seg_logits"], dim=-1)
                f = holder.get("feat") if want_feat else None
                if want_feat and feat_acc is None:
                    feat_acc = torch.zeros(
                        (n_vox, f.shape[1]), dtype=torch.float32, device=device
                    )
                bs = 0
                for be in input_dict["offset"]:
                    be = int(be)
                    pred[idx_part[bs:be]] += prob[bs:be]
                    if want_feat:
                        feat_acc[idx_part[bs:be]] += f[bs:be].float()
                        cnt[idx_part[bs:be]] += 1.0
                    bs = be
    finally:
        if handle is not None:
            handle.remove()
    if feat_acc is not None:
        feat_acc = feat_acc / cnt.clamp_min(1.0)
    return pred, feat_acc


def to_orig(prob_vox, data_dict, segment, device):
    """Map voxel-level probs back to original points, like the tester does."""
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
    loader = tester.test_loader
    device = torch.device("cuda:0")

    num_classes = int(cfg.data.num_base_novels)
    num_bases = int(cfg.data.num_bases)
    ignore_index = int(cfg.data.ignore_index)
    assert hasattr(model, "novel_proto"), "expect RegisTrainSegmentor"
    print(
        "[diag] classes=%d base=%d novel=%d weight=%s"
        % (num_classes, num_bases, num_classes - num_bases, cfg.weight),
        flush=True,
    )

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    meters = {}
    per_scene = []
    n_refined_stat = {a: [] for a in alphas}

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

        pred_vox, feat_vox = run_fragments(
            model, fragment_list, n_vox, num_classes, True, device
        )
        prob_orig, seg_eval = to_orig(pred_vox, data_dict, segment, device)
        if isinstance(seg_eval, torch.Tensor):
            seg_np = seg_eval.cpu().numpy()
        else:
            seg_np = np.asarray(seg_eval)
        seg_np = seg_np.astype(np.int64)

        # ---------- baseline ----------
        labels = prob_orig.argmax(1).cpu().numpy().astype(np.int64)
        inter, union, target, output = intersection_and_union(
            labels, seg_np, num_classes, ignore_index
        )
        add("baseline", inter, union, target, output)

        # ---------- D3: scene prior (pred vs gt, gt for analysis only) ----------
        valid = seg_np >= 0
        gt_hist = np.bincount(seg_np[valid], minlength=num_classes).astype(np.float64)
        gt_hist = gt_hist / max(gt_hist.sum(), 1.0)
        pr_hist = np.bincount(labels, minlength=num_classes).astype(np.float64)
        pr_hist = pr_hist / max(pr_hist.sum(), 1.0)

        # ---------- D1: oracle prior correction ----------
        p = prob_orig / prob_orig.sum(1, keepdim=True).clamp_min(1e-12)
        logp = torch.log(p.clamp_min(1e-12))
        pi_t = torch.as_tensor(gt_hist, device=device, dtype=torch.float32)
        logpi = torch.log(pi_t.clamp_min(1e-6))
        for tau in taus:
            lab_t = (logp - tau * logpi).argmax(1).cpu().numpy().astype(np.int64)
            inter, union, target, output = intersection_and_union(
                lab_t, seg_np, num_classes, ignore_index
            )
            add("d1_tau%.2f" % tau, inter, union, target, output)

        # ---------- D2: label-free prototype refinement (M1) ----------
        # only predictions + features below; no labels in this block
        pv = pred_vox / pred_vox.sum(1, keepdim=True).clamp_min(1e-12)
        conf, plab = pv.max(1)
        classes = (
            list(range(num_bases, num_classes))
            if args.refine == "novel"
            else list(range(num_classes))
        )
        orig_novel = model.novel_proto.data.clone()
        orig_base = model.base_proto.data.clone()
        try:
            for alpha in alphas:
                refined = {}
                for c in classes:
                    m = plab == c
                    if int(m.sum()) < args.min_points:
                        continue
                    cc = conf[m]
                    thr = torch.quantile(cc, 1.0 - args.conf_q)
                    sel = m & (conf >= thr)
                    if int(sel.sum()) < args.min_points:
                        continue
                    mu = F.normalize(feat_vox[sel].mean(0), dim=0)
                    if c >= num_bases:
                        p0 = F.normalize(model.novel_proto.data[c], dim=0)
                    else:
                        p0 = F.normalize(model.base_proto.data[c], dim=0)
                    refined[c] = F.normalize((1.0 - alpha) * p0 + alpha * mu, dim=0)
                with torch.no_grad():
                    for c, v in refined.items():
                        if c >= num_bases:
                            model.novel_proto.data[c] = v
                        else:
                            model.base_proto.data[c] = v
                pred2_vox, _ = run_fragments(
                    model, fragment_list, n_vox, num_classes, False, device
                )
                with torch.no_grad():
                    model.novel_proto.data.copy_(orig_novel)
                    model.base_proto.data.copy_(orig_base)
                prob2_orig, _ = to_orig(pred2_vox, data_dict, segment, device)
                lab2 = prob2_orig.argmax(1).cpu().numpy().astype(np.int64)
                inter, union, target, output = intersection_and_union(
                    lab2, seg_np, num_classes, ignore_index
                )
                add("d2_alpha%.2f" % alpha, inter, union, target, output)
                n_refined_stat[alpha].append(len(refined))
        finally:
            with torch.no_grad():
                model.novel_proto.data.copy_(orig_novel)
                model.base_proto.data.copy_(orig_base)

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
    for name in ["baseline"] + ["d1_tau%.2f" % t for t in taus] + ["d2_alpha%.2f" % a for a in alphas]:
        r = results[name]
        print(
            "%-14s mIoU %.4f  base %.4f  novel %.4f  HM %.4f"
            % (name, r["mIoU"], r["base"], r["novel"], r["hm"])
        )
    print("n_refined_mean", results["n_refined_mean"])
    print("[diag] wrote", args.out)


if __name__ == "__main__":
    main()
