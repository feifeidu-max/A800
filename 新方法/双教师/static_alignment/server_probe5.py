#!/usr/bin/env python3
"""
Probe 5 (server): point-level re-decode of the official cache with the CORRECT
static mapping, over all 312 val scenes.

  1) honestly decode each point (max-conf instance -> final_class ->
     INSTANCE_CAT name -> official pos -> GFS-57 id | None)
  2) coverage = #points whose decoded GFS id != None
  3) B accuracy = P(decoded GFS id == GT GFS id) on covered points
  4) per-GFS-class coverage + accuracy
  5) optionally save point_evidence_v3 npz

GT (fork segment200) is position into CLASS_LABELS_200; GFS-57 id by name.
"""
import os, sys, json, collections
import numpy as np
import torch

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
INSTANCE_CAT = [n for n in CLASS_LABELS_200 if n not in ("wall", "floor")]
GFS57 = ["floor","wall","door","chair","window","trash can","table","ceiling",
    "doorframe","cabinet","object","shelf","desk","sink","picture","backpack",
    "couch","box","pillow","bed","radiator","mirror","whiteboard","lamp",
    "curtain","toilet","book","monitor","bookshelf","towel","tv","clothes",
    "coffee table","office chair","nightstand","bag","dresser","toilet paper",
    "recycling bin","kitchen cabinet","refrigerator","bathtub","telephone",
    "plant","stool","keyboard","shoe","jacket","shower curtain","armchair",
    "microwave","computer tower","bathroom vanity","kitchen counter",
    "shower wall","paper towel dispenser","file cabinet"]
name2gfs = {n: i for i, n in enumerate(GFS57)}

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

def main():
    argv = sys.argv[1:]
    cache = argv[0]
    out_stats = argv[1]
    args = argv[2:]
    save_ev = False
    ev_dir = None
    if args and args[0] == "--save":
        save_ev = True
        ev_dir = args[1]
        args = args[2:]
    scenes = args
    per_cls = collections.defaultdict(lambda: [0, 0, 0])  # gfs -> [covered, correct, gt_total]
    covered = correct = 0
    known_n = 0
    per_scene = []
    for sc in scenes:
        pth = os.path.join(cache, sc + ".pth")
        segp = os.path.join(VAL_ROOT, sc, "segment200.npy")
        if not (os.path.isfile(pth) and os.path.isfile(segp)):
            continue
        seg = np.load(segp).astype(np.int64)
        seg_gfs = np.full(seg.shape, -1, dtype=np.int64)
        for gpos in range(200):
            nm = CLASS_LABELS_200[gpos]
            g = name2gfs.get(nm)
            if g is not None:
                seg_gfs[seg == gpos] = g
        known_mask = seg >= 0
        known_n += int(known_mask.sum())
        d = torch.load(pth, map_location="cpu")
        N = seg.shape[0]
        masks, cats = d["ins"], d["final_class"].tolist()
        confs = d["conf"].tolist()
        cf = np.full(N, -1.0)
        fcw = np.full(N, -1, dtype=np.int64)
        conf_fc = np.zeros(198, dtype=np.float64)
        for k in range(len(masks)):
            fc = int(cats[k])
            if not (0 <= fc < 198):
                continue
            conf_fc[fc] = max(conf_fc[fc], float(confs[k]))
            m = masks[k]
            mask = rle_decode(m) if isinstance(m, dict) else (m == 1).numpy().astype(np.uint8)
            if mask.shape[0] != N:
                continue
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            better = cf[idx] < confs[k]
            idx_b = idx[better]
            fcw[idx_b] = fc
            cf[idx_b] = confs[k]
        # decode to gfs
        dec = np.full(N, -1, dtype=np.int64)
        for fc in range(198):
            nm = INSTANCE_CAT[fc]
            g = name2gfs.get(nm)
            if g is None:
                continue
            dec[fcw == fc] = g
        valid = dec >= 0
        cov = int(valid.sum())
        ok = int((valid & (dec == seg_gfs)).sum())
        covered += cov; correct += ok
        per_scene.append((sc, cov, N, ok))
        # per-class
        for g in range(57):
            m = valid & (seg_gfs == g)
            gt_n = int((seg_gfs == g).sum())
            per_cls[g][0] += int(m.sum())
            per_cls[g][1] += int((m & (dec == g)).sum())
            per_cls[g][2] += gt_n
        if save_ev and ev_dir:
            os.makedirs(ev_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(ev_dir, sc + ".npz"),
                scene_id=sc, top1=dec.astype(np.int16), conf=cf.astype(np.float32),
                valid=valid, instance_fc=fcw,
            )
    res = {
        "scenes": len(per_scene),
        "total_points": int(sum(p[1] for p in per_scene)),
        "N_known": known_n,
        "covered": covered,
        "coverage": round(covered / max(known_n, 1), 4),
        "correct_on_covered": correct,
        "acc_on_covered": round(correct / max(covered, 1), 4),
        "per_class": {
            str(g): {"name": GFS57[g], "gt_points": per_cls[g][2],
                     "covered": per_cls[g][0], "correct": per_cls[g][1],
                     "cov_frac": round(per_cls[g][0] / max(per_cls[g][2], 1), 4),
                     "acc": round(per_cls[g][1] / max(per_cls[g][0], 1), 4)}
            for g in range(57)
        },
    }
    json.dump(res, open(out_stats, "w"), indent=1)
    print("scenes", len(per_scene), "known_N", known_n)
    print(f"covered {covered:,} ({covered/max(known_n,1):.3f})  correct {correct:,}  "
          f"acc_on_covered {correct/max(covered,1):.4f}")
    print("per-class (gfs: name, cov_frac, acc, covered, gt):")
    for g in range(57):
        c = per_cls[g]
        if c[2] > 0:
            print(f"  {g:2d} {GFS57[g]:24s} cov={c[0]/max(c[2],1):.3f} acc={c[1]/max(c[0],1):.4f} "
                  f"covered={c[0]:,} gt={c[2]:,}")

if __name__ == "__main__":
    main()
