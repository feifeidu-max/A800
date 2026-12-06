#!/usr/bin/env python3
"""
Probe 4 (server): full 312-scene sweep. For each scene, for each instance
(mask, final_class), GT mode (fork segment200 position). Filter:
  - 'clean'   : GT-mode position is ann object class (not wall(0)/floor(2)) and
                GT-mode fraction >= min_frac
Compute per-decoder clean-instance class-match accuracy, and dump per-fc table.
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
        "icat_minus1":     lambda fc: INSTANCE_CAT[fc-1] if 0 <= fc-1 >= 0 and fc-1 < len(INSTANCE_CAT) else None,
    }

def main():
    cache = sys.argv[1]
    out_json = sys.argv[2]
    min_frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    scenes = sys.argv[4:]
    dec = decoders()
    # icat match stats on clean instances
    acc = collections.defaultdict(lambda: [0, 0])
    fc_mode = collections.defaultdict(lambda: [collections.Counter(), 0, 0])  # fc -> (mode counter, n_all, n_clean)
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
        for k in range(len(masks)):
            fc = int(cats[k])
            m = masks[k]
            mask = rle_decode(m) if isinstance(m, dict) else (m == 1).numpy().astype(np.uint8)
            if mask.shape[0] != N:
                continue
            cnt = collections.Counter(seg[mask.astype(bool)].tolist())
            cnt.pop(-1, None)
            if not cnt:
                continue
            mode_pos, mode_n = cnt.most_common(1)[0]
            total = sum(cnt.values())
            frac = mode_n / total
            fc_mode[fc][0][mode_pos] += 1
            fc_mode[fc][1] += 1
            if mode_pos in (0, 2) or frac < min_frac:
                continue  # wall/floor instance or dirty mask -> skip
            fc_mode[fc][2] += 1
            for dname, decf in dec.items():
                nm = decf(fc)
                if nm is None:
                    continue
                p = name2pos.get(nm)
                if p is None:
                    continue
                acc[dname][0] += int(p == mode_pos)
                acc[dname][1] += 1
        nscene += 1
    print(f"scenes={nscene} min_frac={min_frac}")
    print("=== clean-instance decoder accuracy (object-only, mode frac>=%.2f) ===" % min_frac)
    for k in sorted(acc, key=lambda x: -acc[x][0]):
        h, t = acc[k]
        print(f"{k:18s} {h:10,d} {t:9,d} {h/max(t,1):8.4f}")
    out = {}
    for fc in sorted(fc_mode):
        cnt, n_all, n_clean = fc_mode[fc]
        if n_all < 1:
            continue
        top = cnt.most_common(6)
        mode_pos, mode_n = top[0]
        icat_name = dec["icat_chairfirst"](fc)
        icat_pos = name2pos.get(icat_name) if icat_name else None
        out[fc] = {
            "fc": fc, "n_all": n_all, "n_clean": n_clean,
            "gt_mode_pos": mode_pos, "gt_mode_name": pos2name[mode_pos],
            "gt_mode_frac": round(mode_n / max(n_all, 1), 3),
            "icat_name": icat_name, "icat_pos": icat_pos,
            "top6": [[pp, pos2name[pp], cc] for pp, cc in top],
        }
    json.dump(out, open(out_json, "w"), indent=1)
    print("saved", out_json, "fc count:", len(out))

if __name__ == "__main__":
    main()
