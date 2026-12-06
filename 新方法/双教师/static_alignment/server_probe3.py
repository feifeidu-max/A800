#!/usr/bin/env python3
"""
Probe 3 (server): instance-level final_class decoding validation.

For each predicted instance (mask, final_class), compute the dominant GT
ScanNet200 position (fork segment200) inside the mask (excluding unannotated).
Predicted position = position of INSTANCE_CAT[fc]. Report:
  1) per-instance accuracy for each candidate decoder,
  2) a full fc -> (GT-mode position | count) table to validate every fc value.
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
assert len(CLASS_LABELS_200) == 200
INSTANCE_CAT = [n for n in CLASS_LABELS_200 if n not in ("wall", "floor")]
name2pos = {n: i for i, n in enumerate(CLASS_LABELS_200)}
pos2name = {i: n for i, n in enumerate(CLASS_LABELS_200)}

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

def decoders():
    return {
        "icat_chairfirst": lambda fc: INSTANCE_CAT[fc] if 0 <= fc < len(INSTANCE_CAT) else None,
        "official_wall0":  lambda fc: CLASS_LABELS_200[fc] if 0 <= fc < 200 else None,
        "official_plus1":  lambda fc: CLASS_LABELS_200[fc+1] if 0 <= fc+1 < 200 else None,
        "icat_plus1":      lambda fc: INSTANCE_CAT[fc+1] if 0 <= fc+1 < len(INSTANCE_CAT) else None,
        "icat_minus1":     lambda fc: INSTANCE_CAT[fc-1] if 0 <= fc-1 < len(INSTANCE_CAT) else None,
    }

def main():
    cache = sys.argv[1]
    scenes = sys.argv[2:]
    dec = decoders()
    acc = collections.defaultdict(lambda: [0, 0])
    fc_mode = collections.defaultdict(lambda: [collections.Counter(), 0])  # fc -> (GTpos counter, n_inst)
    per_scene = []
    nscene = 0
    for sc in scenes:
        pth = os.path.join(cache, sc + ".pth")
        segp = os.path.join(VAL_ROOT, sc, "segment200.npy")
        if not (os.path.isfile(pth) and os.path.isfile(segp)):
            continue
        seg = np.load(segp).astype(np.int64)
        d = torch.load(pth, map_location="cpu")
        N = seg.shape[0]
        masks, cats = d["ins"], d["final_class"].tolist()
        scene_rows = {}
        for k in range(len(masks)):
            fc = int(cats[k])
            m = masks[k]
            mask = rle_decode(m) if isinstance(m, dict) else (m == 1).numpy().astype(np.uint8)
            if mask.shape[0] != N:
                continue
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            sub = seg[idx]
            sub = sub[sub >= 0]
            if sub.size == 0:
                continue
            mode_pos = int(collections.Counter(sub.tolist()).most_common(1)[0][0])
            fc_mode[fc][0][mode_pos] += 1
            fc_mode[fc][1] += 1
            for dname, decf in dec.items():
                nm = decf(fc)
                if nm is None:
                    continue
                p = name2pos.get(nm)
                if p is None:
                    continue
                hit = int(p == mode_pos)
                acc[dname][0] += hit
                acc[dname][1] += 1
            scene_rows[fc] = (mode_pos, np.count_nonzero(sub))
        per_scene.append((sc, scene_rows))
        nscene += 1
    print(f"scenes={nscene}")
    print("=== per-instance decoder accuracy ===")
    print(f"{'decoder':18s} {'hit':>10s} {'inst':>9s} {'acc':>8s}")
    for k in sorted(acc, key=lambda x: -acc[x][0]):
        h, t = acc[k]
        print(f"{k:18s} {h:10,d} {t:9,d} {h/max(t,1):8.4f}")
    print("=== fc -> GT-mode table (sorted by fc) ===")
    out = {}
    for fc in sorted(fc_mode):
        cnt, n = fc_mode[fc]
        if n < 1:
            continue
        top = cnt.most_common(3)
        mode_pos, mode_n = top[0]
        frac = mode_n / n
        icat_name = dec["icat_chairfirst"](fc)
        icat_pos = name2pos.get(icat_name) if icat_name else None
        match = "YES" if icat_pos == mode_pos else ("oob" if icat_pos is None else "no ")
        out[fc] = {
            "fc": fc,
            "instances": n,
            "gt_mode_pos": mode_pos,
            "gt_mode_name": pos2name[mode_pos],
            "gt_mode_frac": round(frac, 3),
            "icat_name": icat_name,
            "icat_pos": icat_pos,
            "match": match,
            "top3": [[pp, pos2name[pp], cc] for pp, cc in top],
        }
        print(f"fc {fc:4d} n={n:6,d} mode=pos{mode_pos:3d} {pos2name[mode_pos]:26s} frac={frac:.3f} "
              f"icat={str(icat_name):26s} pos={icat_pos} {match}")
    json.dump(out, open(sys.argv[3], "w"), indent=1)

if __name__ == "__main__":
    main()
