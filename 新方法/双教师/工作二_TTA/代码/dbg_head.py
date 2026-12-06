#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Debug: why does head_logits differ from RegisTrainSegmentor.forward?"""
import torch
import torch.nn.functional as F

from pointcept.datasets import collate_fn
from pointcept.engines.defaults import default_config_parser, default_setup
from pointcept.engines.test import GFSSemSegTester
from pointcept.models.utils.structure import Point

cfg = default_config_parser(
    "dual_teacher_v4/work2/cfg_regis1.py",
    {"save_path": "dual_teacher_v4/work2/dbg", "vis": None, "resume": True,
     "weight": "exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth"},
)
cfg = default_setup(cfg)
tester = GFSSemSegTester(cfg, verbose=False)
model = tester.model
model.eval()
ds = tester.test_loader.dataset
d = ds[0]
frags = d["fragment_list"]
print("n_frag", len(frags), "n_points", int(d["segment"].size))

frag = collate_fn([frags[0]])
for k in list(frag.keys()):
    if isinstance(frag[k], torch.Tensor):
        frag[k] = frag[k].cuda()
print("keys", sorted(frag.keys()), "index", frag["index"].shape, "offset", frag["offset"])

with torch.no_grad():
    l1 = model(dict(frag))["seg_logits"]
    l2 = model(dict(frag))["seg_logits"]
    p1 = model.backbone(Point(dict(frag)))
    f1 = p1.feat if hasattr(p1, "feat") else p1
    p2 = model.backbone(Point(dict(frag)))
    f2 = p2.feat if hasattr(p2, "feat") else p2
print("model(x) twice  max|d| =", float((l1 - l2).abs().max()))
print("backbone twice  max|d| =", float((f1 - f2).abs().max()))


def head(feat):
    ob, on, og = model.orthogonal_decompose(feat, model.base_proto.data, model.novel_proto.data)
    n, c = feat.shape
    pb = model.classifier(ob.reshape(n * model.num_base, c)).view(n, model.num_base)
    fn = torch.cat([og, on], dim=1)
    pn = model.classifier_n(fn.reshape(n * (1 + model.num_novel), c)).view(n, 1 + model.num_novel)
    return torch.cat([pb, pn[:, 1:]], dim=1)


with torch.no_grad():
    lh = head(f1)
print("head(feat1) vs model(x) max|d| =", float((lh - l1).abs().max()))
print("logit stats", float(l1.min()), float(l1.max()), float(l1.std()))
print("diff stats", float((lh - l1).abs().mean()), float((lh - l1).abs().median()))
i = int((lh - l1).abs().max(1).values.argmax())
print("worst point", i, "l1", l1[i].max().item(), "lh", lh[i].max().item())
print("argmax agree", float((l1.argmax(1) == lh.argmax(1)).float().mean()))
