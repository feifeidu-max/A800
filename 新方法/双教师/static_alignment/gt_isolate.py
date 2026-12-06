import numpy as np
from collections import Counter

RPL = "/chencen005/users/duqifei/regionplc_val_evidence/v1"
EV3 = "/chencen005/users/duqifei/open3dis_cache/point_evidence_v3"
sc = "scene0011_00"

CLASS_LABELS_200 = [
"wall","chair","floor","table","door","couch","cabinet","shelf","desk","office chair","bed",
"pillow","sink","picture","window","toilet","bookshelf","monitor","curtain","book","armchair",
"coffee table","box","refrigerator","lamp","kitchen cabinet","towel","clothes","tv","nightstand",
"counter","dresser","stool","cushion","plant","ceiling","bathtub","end table","dining table",
"keyboard","bag","backpack","toilet paper","printer","tv stand","whiteboard","blanket",
"shower curtain","trash can","closet","stairs","microwave","stove","shoe","computer tower",
"bottle","bin","ottoman","bench","board","washing machine","mirror","copier","basket",
"sofa chair","file cabinet","fan","laptop","shower","paper","person","paper towel dispenser",
"oven","blinds","rack","plate","blackboard","piano","suitcase","rail","radiator","recycling bin",
"container","wardrobe","soap dispenser","telephone","bucket","clock","stand","light",
"laundry basket","pipe","clothes dryer","guitar","toilet paper holder","seat","speaker","column",
"bicycle","ladder","bathroom stall","shower wall","cup","jacket","storage bin","coffee maker",
"dishwasher","paper towel roll","machine","mat","windowsill","bar","toaster","bulletin board",
"ironing board","fireplace","soap dish","kitchen counter","doorframe","toilet paper dispenser",
"mini fridge","fire extinguisher","ball","hat","shower curtain rod","water cooler","paper cutter",
"tray","shower door","pillar","ledge","toaster oven","mouse","toilet seat cover dispenser",
"furniture","cart","storage container","scale","tissue box","light switch","crate","power outlet",
"decoration","sign","projector","closet door","vacuum cleaner","candle","plunger","stuffed animal",
"headphones","dish rack","broom","guitar case","range hood","dustpan","hair dryer","water bottle",
"handicap bar","purse","vent","shower floor","water pitcher","mailbox","bowl","paper bag",
"alarm clock","music stand","projector screen","divider","laundry detergent","bathroom counter",
"object","bathroom vanity","closet wall","laundry hamper","bathroom stall door","ceiling light",
"trash bin","dumbbell","stair rail","tube","bathroom cabinet","cd case","closet rod","coffee kettle",
"structure","shower head","keyboard piano","case of water bottles","coat rack","storage organizer",
"folded chair","fire alarm","power strip","calendar","poster","potted plant","luggage","mattress"]
GFS57 = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe","cabinet",
"object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed","radiator",
"mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel","tv","clothes",
"coffee table","office chair","nightstand","bag","dresser","toilet paper","recycling bin",
"kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard","shoe","jacket",
"shower curtain","armchair","microwave","computer tower","bathroom vanity","kitchen counter",
"shower wall","paper towel dispenser","file cabinet"]
name2g = {n: i for i, n in enumerate(GFS57)}

r = np.load("%s/%s.npz" % (RPL, sc))
o = np.load("%s/gsam/%s.npz" % (EV3, sc))
seg = np.load("/datasets/public/ScanNet200/val/%s/segment200.npy" % sc).astype(np.int64)

pi = r["point_index"].astype(np.int64)
# seg-based GFS at joined vertices
seg_gfs = np.full(len(seg), -1, dtype=np.int64)
for pos, name in enumerate(CLASS_LABELS_200):
    g = name2g.get(name)
    if g is not None:
        seg_gfs[seg == pos] = g
sg = seg_gfs[pi]

gt = r["gt"].astype(np.int64)
known = gt >= 0
print("regionplc gt vs seg-derived GFS agreement on known pts:",
      float((gt[known] == sg[known]).mean()), "on", int(known.sum()))

b = o["top1"][pi].astype(np.int64)
bv = o["valid"][pi]
b[~bv] = -1
m = bv & (sg >= 0)
print("B acc vs SEG-GFS on joined valid:", float((b[m] == sg[m]).mean()), "on", int(m.sum()))
m2 = bv & (gt >= 0)
print("B acc vs REGIONPLC-GT on joined valid:", float((b[m2] == gt[m2]).mean()), "on", int(m2.sum()))

# confusion among mismatches: sample mismatched pairs
mm = m2 & (b != gt)
pairs = Counter(zip(gt[mm].tolist(), b[mm].tolist()))
print("top mismatched (gt->b):", pairs.most_common(10))