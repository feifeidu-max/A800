#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Work-2 kill-or-go diagnostics for GFS-PCS (one fold).

Two protocols:
  --protocol val  : whole-scene single forward (fast, same as training-time eval)
  --protocol test : official 42-crop sliding window (slow; used for confirmation)

Arms:
  baseline        : argmax of summed softmax
  d1_match_tau*   : logp + tau*log(pi_gt)                  (oracle, upper bound)
  d1_ratio_tau*   : logp + tau*(log pi_gt - log pi_pred)   (oracle, scene-bias correction)
  d1_boost_tau*   : logp - tau*log(pi_pred)                (M3 as written, label-free)
  d2_alpha*       : label-free prototype refinement (M1); alpha=0 must equal baseline
  D3              : per-scene pred/gt class priors saved for offline JS analysis
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets import build_dataset, collate_fn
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
    p.add_argument("--protocol", choices=["val", "test"], default="val")
    p.add_argument("--taus", default="0.25,0.5,1.0")
    p.add_argument("--alphas", default="0,0.1,0.25,0.5")
    p.add_argument("--conf-q", type=float, default=0.2)
    p.add_argument("--min-points", type=int, default=100)
    p.add_argument("--refine", choices=["novel", "all"], default="novel")
    p.add_argument("--prior-eps", type=float, default=1e-4)
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=100000, help="val protocol: max points per forward")
    p.add_argument("--frag-stride", type=int, default=1, help="test protocol: keep every N-th crop")
    p.add_argument("--global-prior", default="", help="json with pred_global/gt_global class priors")
    p.add_argument("--betas", default="1,3,10", help="d2_sim prototype-similarity scales")
    return p.parse_args()


def scene_metrics(inter, union, target, output, num_bases):
    iou = inter / (union + 1e-10)
    base = float(np.mean(iou[:num_bases]))
    novel = float(np.mean(iou[num_bases:]))
    hm = 2.0 * base * novel / (base + novel + 1e-10)
    return dict(mIoU=float(np.mean(iou)), base=base, novel=novel, hm=hm,
                iou_class=[float(x) for x in iou])


def head_logits(model, feat, base_proto, novel_proto):
    ob, on, og = model.orthogonal_decompose(feat, base_proto, novel_proto)
    n, c = feat.shape
    pb = model.classifier(ob.reshape(n * model.num_base, c)).view(n, model.num_base)
    fn = torch.cat([og, on], dim=1)
    pn = model.classifier_n(fn.reshape(n * (1 + model.num_novel), c)).view(n, 1 + model.num_novel)
    return torch.cat([pb, pn[:, 1:]], dim=1)


def to_orig(prob_vox, data_dict, segment, device):
    if "origin_segment" in data_dict.keys():
        inv = data_dict["inverse"]
        inv_t = inv.to(device).long() if isinstance(inv, torch.Tensor) else torch.as_tensor(
            inv, device=device, dtype=torch.long)
        return prob_vox[inv_t], data_dict["origin_segment"]
    return prob_vox, segment


class Agg:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.m = {}

    def add(self, name, inter, union, target, output):
        if name not in self.m:
            self.m[name] = [np.zeros(self.num_classes, np.int64) for _ in range(4)]
        for k, v in enumerate([inter, union, target, output]):
            self.m[name][k] += v


def head_logits_chunked(model, feat, bp, np_, chunk=50000):
    outs = []
    for s in range(0, feat.shape[0], chunk):
        outs.append(head_logits(model, feat[s:s + chunk], bp, np_))
    return torch.cat(outs, 0)


def diagnostics(model, prob_eval, seg_np, prob_vox, feat_vox, name, args, agg, per_scene,
                num_classes, num_bases, ignore_index, device, gpri=None):
    """baseline/D1/D3 use eval-resolution probs; D2 uses voxel-level probs+features."""
    # baseline
    labels = prob_eval.argmax(1).cpu().numpy().astype(np.int64)
    agg.add("baseline", *intersection_and_union(labels, seg_np, num_classes, ignore_index))

    # D3 priors
    valid = seg_np >= 0
    gt_hist = np.bincount(seg_np[valid], minlength=num_classes).astype(np.float64)
    gt_hist /= max(gt_hist.sum(), 1.0)
    pr_hist = np.bincount(labels, minlength=num_classes).astype(np.float64)
    pr_hist /= max(pr_hist.sum(), 1.0)

    # D1 prior arms
    p = prob_eval / prob_eval.sum(1, keepdim=True).clamp_min(1e-12)
    logp = torch.log(p.clamp_min(1e-12))
    eps = args.prior_eps
    log_gt = torch.log(torch.as_tensor(gt_hist, device=device, dtype=torch.float32) + eps)
    log_pr = torch.log(torch.as_tensor(pr_hist, device=device, dtype=torch.float32) + eps)
    for tau in [float(x) for x in args.taus.split(",") if x.strip()]:
        for mode, adj in (
            ("match", logp + tau * log_gt),
            ("ratio", logp + tau * (log_gt - log_pr)),
            ("boost", logp - tau * log_pr),
        ):
            lab = adj.argmax(1).cpu().numpy().astype(np.int64)
            agg.add("d1_%s_tau%.2f" % (mode, tau),
                    *intersection_and_union(lab, seg_np, num_classes, ignore_index))

    # D1b: global-prior arms
    if gpri is not None:
        log_gg = torch.log(torch.as_tensor(gpri["gt_global"], device=device, dtype=torch.float32) + eps)
        log_gp = torch.log(torch.as_tensor(gpri["pred_global"], device=device, dtype=torch.float32) + eps)
        for tau in [float(x) for x in args.taus.split(",") if x.strip()]:
            for mode, adj in (
                ("gbias", logp + tau * (log_gg - log_gp)),
                ("gscene", logp + tau * (log_gg - log_pr)),
                ("lfree", logp + tau * (log_gp - log_pr)),
            ):
                lab = adj.argmax(1).cpu().numpy().astype(np.int64)
                agg.add("d1_%s_tau%.2f" % (mode, tau),
                        *intersection_and_union(lab, seg_np, num_classes, ignore_index))

    # D2 label-free prototype refinement (voxel-level; no labels involved)
    pv = prob_vox / prob_vox.sum(1, keepdim=True).clamp_min(1e-12)
    conf, plab = pv.max(1)
    classes = (list(range(num_bases, num_classes)) if args.refine == "novel"
               else list(range(num_classes)))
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
        mu = F.normalize((w[:, None] * feat_vox[sel]).sum(0) / w.sum().clamp_min(1e-12), dim=0)
        protos[c] = mu
    for alpha in [float(x) for x in args.alphas.split(",") if x.strip()]:
        bp, np_ = base_p0.clone(), novel_p0.clone()
        for c, mu in protos.items():
            if c >= num_bases:
                j = c - num_bases
                np_[j] = F.normalize((1 - alpha) * F.normalize(novel_p0[j], dim=0) + alpha * mu, dim=0)
            else:
                bp[c] = F.normalize((1 - alpha) * F.normalize(base_p0[c], dim=0) + alpha * mu, dim=0)
        with torch.no_grad():
            logits2 = head_logits_chunked(model, feat_vox, bp, np_)
        lab = logits2.argmax(1).cpu().numpy().astype(np.int64)
        agg.add("d2_alpha%.2f" % alpha,
                *intersection_and_union(lab, seg_np, num_classes, ignore_index))
        per_scene.setdefault("n_refined", {}).setdefault("alpha%.2f" % alpha, []).append(len(protos))

    # D2b: orthogonality-preserving refinement (Gram-Schmidt on the mixed novel basis)
    if protos:
        for alpha in [0.25, 0.5]:
            np_ = novel_p0.clone()
            for c, mu in protos.items():
                if c >= num_bases:
                    j = c - num_bases
                    np_[j] = F.normalize((1 - alpha) * F.normalize(novel_p0[j], dim=0) + alpha * mu, dim=0)
            q = np_.clone()
            for i in range(q.shape[0]):
                v = q[i].clone()
                if i > 0:
                    v = v - (q[:i] @ v)[:, None].mul(q[:i]).sum(0)
                q[i] = F.normalize(v, dim=0)
            if feat_vox.shape[0] != seg_np.size:
                continue
            with torch.no_grad():
                logits_o = head_logits_chunked(model, feat_vox, base_p0, q)
            lab = logits_o.argmax(1).cpu().numpy().astype(np.int64)
            agg.add("d2orth_alpha%.2f" % alpha,
                    *intersection_and_union(lab, seg_np, num_classes, ignore_index))

    # D2c: prototype-similarity re-ranking (keeps the trained head intact)
    if protos:
        sim = torch.zeros((feat_vox.shape[0], num_classes), dtype=torch.float32, device=device)
        fz = F.normalize(feat_vox, dim=1)
        for c, mu in protos.items():
            sim[:, c] = fz @ mu
        if feat_vox.shape[0] == seg_np.size:
            logp_v = torch.log(pv.clamp_min(1e-12))
            for beta in [float(x) for x in args.betas.split(",") if x.strip()]:
                lab = (logp_v + beta * sim).argmax(1).cpu().numpy().astype(np.int64)
                agg.add("d2sim_beta%.1f" % beta,
                        *intersection_and_union(lab, seg_np, num_classes, ignore_index))

    per_scene["scenes"].append(dict(name=str(name), n_points=int(seg_np.size),
                                    pred_hist=pr_hist.tolist(), gt_hist=gt_hist.tolist()))


def run_val(model, cfg, args, agg, per_scene, num_classes, num_bases, ignore_index, device, gpri=None):
    ds = build_dataset(cfg.data.val)
    print("[diag] val dataset size", len(ds), flush=True)
    n = len(ds) if not args.max_scenes else min(len(ds), args.max_scenes)
    for i in range(n):
        t0 = time.time()
        d = ds[i]
        seg = d.pop("segment")
        name = d.pop("name", None)
        if name is None:
            name = ds.get_data_name(i) if hasattr(ds, "get_data_name") else "scene_%04d" % i
        for k in list(d.keys()):
            if isinstance(d[k], torch.Tensor):
                d[k] = d[k].to(device)
        n_pts = int(d["coord"].shape[0])
        prob = torch.zeros((n_pts, num_classes), dtype=torch.float32, device=device)
        feat_mean = None
        holder = {}

        def hook(module, inp, out):
            holder["feat"] = out.feat if hasattr(out, "feat") else out

        h = model.backbone.register_forward_hook(hook)
        try:
            starts = list(range(0, n_pts, args.chunk))
            for s in starts:
                e = min(s + args.chunk, n_pts)
                sub = {}
                for k, v in d.items():
                    if isinstance(v, torch.Tensor) and v.shape[0] == n_pts:
                        sub[k] = v[s:e]
                sub["offset"] = torch.tensor([e - s], device=device)
                with torch.no_grad():
                    logits = model(sub)["seg_logits"]
                    prob[s:e] = F.softmax(logits, dim=-1)
                    f = holder["feat"]
                    if feat_mean is None:
                        feat_mean = torch.zeros((n_pts, f.shape[1]), dtype=torch.float32, device=device)
                    feat_mean[s:e] = f.float()
        finally:
            h.remove()
        seg_np = seg.cpu().numpy().astype(np.int64) if isinstance(seg, torch.Tensor) else np.asarray(seg).astype(np.int64)
        diagnostics(model, prob, seg_np, prob, feat_mean, name, args, agg, per_scene,
                    num_classes, num_bases, ignore_index, device, gpri)
        if (i + 1) % 20 == 0 or i == 0:
            print("[diag] %d/%d %s n=%d t=%.1fs" % (i + 1, n, name, n_pts, time.time() - t0), flush=True)


def run_test(model, cfg, args, agg, per_scene, num_classes, num_bases, ignore_index, device, gpri=None):
    tester = GFSSemSegTester(cfg, verbose=False)
    ds = tester.test_loader.dataset
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                         num_workers=args.num_workers, pin_memory=True,
                                         collate_fn=tester.collate_fn)
    print("[diag] test dataset size", len(ds), "frag_stride", args.frag_stride, flush=True)
    for idx, data_dict in enumerate(loader):
        if args.max_scenes and idx >= args.max_scenes:
            break
        t0 = time.time()
        data_dict = data_dict[0]
        fragment_list = data_dict.pop("fragment_list")
        segment = data_dict.pop("segment")
        name = data_dict.pop("name")
        if args.frag_stride > 1:
            fragment_list = fragment_list[:: args.frag_stride]
        n_vox = int(segment.size)
        prob = torch.zeros((n_vox, num_classes), dtype=torch.float32, device=device)
        feat_acc = torch.zeros((n_vox, int(cfg.model.backbone_out_channels)), dtype=torch.float32, device=device)
        cnt = torch.zeros((n_vox, 1), dtype=torch.float32, device=device)
        for frag in fragment_list:
            input_dict = collate_fn([frag])
            for k in list(input_dict.keys()):
                if isinstance(input_dict[k], torch.Tensor):
                    input_dict[k] = input_dict[k].to(device, non_blocking=True)
            idx_part = input_dict["index"]
            off = [int(be) for be in input_dict["offset"]]
            with torch.no_grad():
                point = model.backbone(Point(dict(input_dict)))
                feat = point.feat if hasattr(point, "feat") else point
                prob_part = F.softmax(head_logits(model, feat, model.base_proto.data,
                                                  model.novel_proto.data), dim=-1)
                bs = 0
                for be in off:
                    prob[idx_part[bs:be]] += prob_part[bs:be]
                    feat_acc[idx_part[bs:be]] += feat[bs:be].float()
                    cnt[idx_part[bs:be]] += 1.0
                    bs = be
        feat_mean = feat_acc / cnt.clamp_min(1.0)
        prob_orig, seg_eval = to_orig(prob, data_dict, segment, device)
        seg_np = (seg_eval.cpu().numpy() if isinstance(seg_eval, torch.Tensor)
                  else np.asarray(seg_eval)).astype(np.int64)
        diagnostics(model, prob_orig, seg_np, prob, feat_mean, name, args, agg, per_scene,
                    num_classes, num_bases, ignore_index, device, gpri)
        if (idx + 1) % 10 == 0 or idx == 0:
            print("[diag] %d/%d %s n=%d frags=%d t=%.1fs" % (
                idx + 1, len(loader), name, seg_np.size, len(fragment_list), time.time() - t0), flush=True)


def main():
    args = parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    options = {"save_path": args.workdir, "vis": None, "resume": True}
    if args.weight:
        options["weight"] = args.weight
    cfg = default_config_parser(args.config_file, options)
    cfg = default_setup(cfg)

    model = None
    if args.protocol == "test":
        tester = GFSSemSegTester(cfg, verbose=True)
        model = tester.model
    else:
        # build model exactly like the tester does
        from pointcept.models import build_model
        from pointcept.engines.defaults import create_ddp_model
        model = create_ddp_model(build_model(cfg.model).cuda(), broadcast_buffers=False)
        ckpt = torch.load(cfg.weight, map_location="cpu")
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(sd, strict=True)
        print("[diag] loaded weight epoch", ckpt.get("epoch"), flush=True)
    model.eval()
    device = torch.device("cuda:0")

    num_classes = int(cfg.data.num_base_novels)
    num_bases = int(cfg.data.num_bases)
    ignore_index = int(cfg.data.ignore_index)
    assert hasattr(model, "novel_proto")
    print("[diag] protocol=%s classes=%d base=%d novel=%d weight=%s" % (
        args.protocol, num_classes, num_bases, num_classes - num_bases, cfg.weight), flush=True)

    gpri = None
    if args.global_prior:
        gpri = json.load(open(args.global_prior))
        gpri["pred_global"] = list(np.asarray(gpri["pred_global"], dtype=np.float64) /
                                   max(np.sum(gpri["pred_global"]), 1e-12))
        gpri["gt_global"] = list(np.asarray(gpri["gt_global"], dtype=np.float64) /
                                 max(np.sum(gpri["gt_global"]), 1e-12))
        print("[diag] global prior loaded", args.global_prior, flush=True)
    agg = Agg(num_classes)
    per_scene = {"scenes": [], "n_refined": {}}
    t0 = time.time()
    if args.protocol == "val":
        run_val(model, cfg, args, agg, per_scene, num_classes, num_bases, ignore_index, device, gpri)
    else:
        run_test(model, cfg, args, agg, per_scene, num_classes, num_bases, ignore_index, device, gpri)

    results = dict(config=os.path.abspath(args.config_file), weight=cfg.weight,
                   protocol=args.protocol, n_scenes=len(per_scene["scenes"]),
                   num_classes=num_classes, num_bases=num_bases, refine=args.refine,
                   conf_q=args.conf_q, min_points=args.min_points, prior_eps=args.prior_eps,
                   total_sec=round(time.time() - t0, 1),
                   per_scene=per_scene["scenes"])
    for nm, (inter, union, target, output) in agg.m.items():
        results[nm] = scene_metrics(inter, union, target, output, num_bases)
    results["n_refined_mean"] = {k: float(np.mean(v)) if v else 0.0
                                 for k, v in per_scene["n_refined"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    print("=" * 80)
    for nm in sorted(agg.m):
        r = results[nm]
        print("%-18s mIoU %.4f  base %.4f  novel %.4f  HM %.4f" % (nm, r["mIoU"], r["base"], r["novel"], r["hm"]))
    print("n_refined_mean", results["n_refined_mean"])
    print("[diag] wrote", args.out)


if __name__ == "__main__":
    main()
