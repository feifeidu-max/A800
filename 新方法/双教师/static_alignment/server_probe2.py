#!/usr/bin/env python3
"""
Probe 2 (server): DEFINITIVE final_class decoding test on the real cache.

For each scene .pth: decode RLE masks, assign each point the max-conf instance's
final_class, then for each candidate decoder D map D(fc) -> official ScanNet200
name -> position p in CLASS_LABELS_200, and compare with the fork's segment200
(= position into CLASS_LABELS_200, confirmed). Report per-point accuracy.

The correct decoder wins with high per-point accuracy.
"""
import os, sys, json, collections
import numpy as np
import torch

CACHE_GSAM = "/chencen005/users/duqifei/open3dis_cache/x_gsam/Scannet200_OpenVocab_GSAM"
CACHE_ISB  = "/chencen005/users/duqifei/open3dis_cache/x_isb/Result_OpenVocab_ISBNet-GSAM/final_result_hier_agglo"
VAL_ROOT = "/datasets/public/ScanNet200/val"

CLASS_LABELS_200 = [
    "wall","chair","floor","table","door","couch","cabinet","shelf","desk",
    "office chair","bed","pillow","sink","picture","window","toilet","bookshelf",
    "monitor","curtain","book","armchair","coffee table","box","refrigerator",
    "lamp","kitchen cabinet","towel","clothes","tv","nightstand","counter",
    "dresser","stool","cushion","plant","ceiling","bathtub","end table",
    "dining table","keyboard","bag","backpack","toilet paper","printer",
    "tv stand","whiteboard","blanket","shower curtain","trash can","closet",
    "stairs","microwave","stove","shoe","computer tower","bottle","bin",
    "ottoman","bench","board","washing machine","mirror","copier","basket",
    "sofa chair","file cabinet","fan","laptop","shower","paper","person",
    "paper towel dispenser","oven","blinds","rack","plate","blackboard",
    "piano","suitcase","rail","radiator","recycling bin","container","wardrobe",
    "soap dispenser","telephone","bucket","clock","stand","light",
    "laundry basket","pipe","clothes dryer","guitar","toilet paper holder",
    "seat","speaker","column","bicycle","ladder","bathroom stall","shower wall",
    "cup","jacket","storage bin","coffee maker","dishwasher","paper towel roll",
    "machine","mat","windowsill","bar","toaster","bulletin board","ironing board",
    "fireplace","soap dish","kitchen counter","doorframe","toilet paper dispenser",
    "mini fridge","fire extinguisher","ball","hat","shower curtain rod",
    "water cooler","paper cutter","tray","shower door","pillar","ledge",
    "toaster oven","mouse","toilet seat cover dispenser","furniture","cart",
    "storage container","scale","tissue box","light switch","crate","power outlet",
    "decoration","sign","projector","closet door","vacuum cleaner","candle",
    "plunger","stuffed animal","headphones","dish rack","broom","guitar case",
    "range hood","dustpan","hair dryer","water bottle","handicap bar","purse",
    "vent","shower floor","water pitcher","mailbox","bowl","paper bag",
    "alarm clock","music stand","projector screen","divider","laundry detergent",
    "bathroom counter","object","bathroom vanity","closet wall","laundry hamper",
    "bathroom stall door","ceiling light","trash bin","dumbbell","stair rail",
    "tube","bathroom cabinet","cd case","closet rod","coffee kettle","structure",
    "shower head","keyboard piano","case of water bottles","coat rack",
    "storage organizer","folded chair","fire alarm","power strip","calendar",
    "poster","potted plant","luggage","mattress",
]
assert len(CLASS_LABELS_200) == 200, len(CLASS_LABELS_200)
INSTANCE_CAT = [n for n in CLASS_LABELS_200 if n not in ("wall", "floor")]
name2pos = {n: i for i, n in enumerate(CLASS_LABELS_200)}

def rle_decode(rle):
    length = rle["length"]; s = rle["counts"]
    if isinstance(s, str): s = s.split()
    s = np.asarray(s, dtype=np.int32)
    starts, nums = s[0::2] - 1, s[1::2]
    ends = starts + nums
    mask = np.zeros(length, dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask

def build_decoders():
    d = {}
    d["icat_chairfirst"]  = lambda fc: INSTANCE_CAT[fc] if 0 <= fc < len(INSTANCE_CAT) else None
    d["official_wall0"]   = lambda fc: CLASS_LABELS_200[fc] if 0 <= fc < 200 else None
    d["official_plus1"]   = lambda fc: CLASS_LABELS_200[fc+1] if 0 <= fc+1 < 200 else None
    d["official_minus1"]  = lambda fc: CLASS_LABELS_200[fc-1] if 0 <= fc-1 < 200 else None
    # fc -> fork segment200 value directly (identity): maps to position == fc
    d["seg_identity"]     = lambda fc: CLASS_LABELS_200[fc] if 0 <= fc < 200 else None
    return d

def test_scene(pth, seg, decoders):
    d = torch.load(pth, map_location="cpu")
    N = seg.shape[0]
    masks, cats = d["ins"], d["final_class"].tolist()
    confs = d["conf"].tolist()
    cf = np.full(N, -1.0)
    fcw = np.full(N, -2, dtype=np.int64)
    for k in range(len(masks)):
        m = masks[k]
        mask = rle_decode(m) if isinstance(m, dict) else (m == 1).numpy().astype(np.uint8)
        if mask.shape[0] != N:
            continue
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        better = cf[idx] < confs[k]
        idx_b = idx[better]
        fcw[idx_b] = cats[k]
        cf[idx_b] = confs[k]
    valid = seg >= 0
    acc = {}
    for dname, dec in decoders.items():
        pred = np.full(N, -1, dtype=np.int64)
        for fc in set(fcw[valid].tolist()):
            nm = dec(fc)
            if nm is None:
                continue
            p = name2pos.get(nm)
            if p is None:
                continue
            sel = fcw == fc
            pred[sel] = p
        m = valid & (pred >= 0)
        tot = int(m.sum())
        ok = int((m & (pred == seg)).sum())
        acc[dname] = (ok, tot)
    return acc, fcw, cf

def main():
    scenes = sys.argv[2:] if len(sys.argv) > 2 else []
    cache = sys.argv[1]
    decoders = build_decoders()
    agg = collections.defaultdict(lambda: [0, 0])
    per_scene = []
    n_scene = 0
    for sc in scenes:
        pth = os.path.join(cache, sc + ".pth")
        segp = os.path.join(VAL_ROOT, sc, "segment200.npy")
        if not (os.path.isfile(pth) and os.path.isfile(segp)):
            print("skip", sc)
            continue
        seg = np.load(segp).astype(np.int64)
        acc, fcw, cf = test_scene(pth, seg, decoders)
        per_scene.append((sc, acc))
        for k, (ok, tot) in acc.items():
            agg[k][0] += ok
            agg[k][1] += tot
        n_scene += 1
    print(f"scenes={n_scene}")
    print(f"{'decoder':18s} {'ok':>12s} {'tot':>13s} {'acc':>8s}")
    for k in sorted(agg, key=lambda x: -agg[x][0]):
        ok, tot = agg[k]
        print(f"{k:18s} {ok:12,d} {tot:13,d} {ok/max(tot,1):8.4f}")
    print("--- per scene (icat_chairfirst) ---")
    for sc, acc in per_scene:
        ok, tot = acc["icat_chairfirst"]
        if tot:
            print(sc, f"{ok/max(tot,1):.4f} ({ok}/{tot})")

if __name__ == "__main__":
    main()
