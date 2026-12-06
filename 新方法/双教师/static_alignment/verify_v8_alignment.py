import numpy as np, glob, json

VAL = "/datasets/public/ScanNet200/val"
EV = "/chencen005/users/duqifei/regionplc_val_evidence/v8"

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
pos2g = np.asarray([name2g.get(n, -1) for n in CLASS_LABELS_200], dtype=np.int64)

scenes = sorted(glob.glob(EV + "/*.npz"))[:12]
for p in scenes:
    sc = p.split("/")[-1][:-4]
    d = np.load(p)
    pi = d["point_index"].astype(np.int64)
    gt = d["gt"].astype(np.int64)
    seg = np.load(VAL + "/%s/segment200.npy" % sc).astype(np.int64)
    coord = np.load(VAL + "/%s/coord.npy" % sc).astype(np.float32)
    # alignment check 1: gt vs seg2gfs(seg[point_index])
    seg_g = pos2g[seg[pi]]
    m = gt >= 0
    align1 = float((seg_g[m] == gt[m]).mean()) if m.sum() else 1.0
    # alignment check 2: coord_dumped vs coord[point_index]
    cd = d["coord_dumped"].astype(np.float32)
    align2 = float(np.mean(np.all(np.abs(cd - coord[pi]) < 1e-3, axis=1)))
    # raw prediction consistency
    raw = d["raw_pred"].astype(np.int64)
    raw_acc = float((raw[m] == gt[m]).mean()) if m.sum() else -1
    print("%s  n=%5d  gt_align=%.4f  coord_align=%.4f  raw_acc=%.4f  unique_pi=%s" % (
        sc, len(pi), align1, align2, raw_acc, len(np.unique(pi)) == len(pi)))