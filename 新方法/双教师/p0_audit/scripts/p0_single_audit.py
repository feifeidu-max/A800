#!/usr/bin/env python3
# P0 single-scene audit: Open3DIS cache vs GFS ScanNet200 val
# - checks mask length == Pointcept coord length
# - checks per-instance GT purity under name-based class mapping
import sys, json, torch, numpy as np

INSTANCE_CAT = ["chair", "table", "door", "couch", "cabinet", "shelf", "desk", "office chair", "bed", "pillow", "sink", "picture", "window", "toilet", "bookshelf", "monitor", "curtain", "book", "armchair", "coffee table", "box", "refrigerator", "lamp", "kitchen cabinet", "towel", "clothes", "tv", "nightstand", "counter", "dresser", "stool", "cushion", "plant", "ceiling", "bathtub", "end table", "dining table", "keyboard", "bag", "backpack", "toilet paper", "printer", "tv stand", "whiteboard", "blanket", "shower curtain", "trash can", "closet", "stairs", "microwave", "stove", "shoe", "computer tower", "bottle", "bin", "ottoman", "bench", "board", "washing machine", "mirror", "copier", "basket", "sofa chair", "file cabinet", "fan", "laptop", "shower", "paper", "person", "paper towel dispenser", "oven", "blinds", "rack", "plate", "blackboard", "piano", "suitcase", "rail", "radiator", "recycling bin", "container", "wardrobe", "soap dispenser", "telephone", "bucket", "clock", "stand", "light", "laundry basket", "pipe", "clothes dryer", "guitar", "toilet paper holder", "seat", "speaker", "column", "bicycle", "ladder", "bathroom stall", "shower wall", "cup", "jacket", "storage bin", "coffee maker", "dishwasher", "paper towel roll", "machine", "mat", "windowsill", "bar", "toaster", "bulletin board", "ironing board", "fireplace", "soap dish", "kitchen counter", "doorframe", "toilet paper dispenser", "mini fridge", "fire extinguisher", "ball", "hat", "shower curtain rod", "water cooler", "paper cutter", "tray", "shower door", "pillar", "ledge", "toaster oven", "mouse", "toilet seat cover dispenser", "furniture", "cart", "storage container", "scale", "tissue box", "light switch", "crate", "power outlet", "decoration", "sign", "projector", "closet door", "vacuum cleaner", "candle", "plunger", "stuffed animal", "headphones", "dish rack", "broom", "guitar case", "range hood", "dustpan", "hair dryer", "water bottle", "handicap bar", "purse", "vent", "shower floor", "water pitcher", "mailbox", "bowl", "paper bag", "alarm clock", "music stand", "projector screen", "divider", "laundry detergent", "bathroom counter", "object", "bathroom vanity", "closet wall", "laundry hamper", "bathroom stall door", "ceiling light", "trash bin", "dumbbell", "stair rail", "tube", "bathroom cabinet", "cd case", "closet rod", "coffee kettle", "structure", "shower head", "keyboard piano", "case of water bottles", "coat rack", "storage organizer", "folded chair", "fire alarm", "power strip", "calendar", "poster", "potted plant", "luggage", "mattress"]
NAME2ID = {"wall": 1, "chair": 2, "book": 22, "floor": 3, "door": 5, "object": 1163, "window": 16, "table": 4, "trash can": 56, "pillow": 13, "picture": 15, "ceiling": 41, "box": 26, "doorframe": 161, "monitor": 19, "cabinet": 7, "desk": 9, "shelf": 8, "office chair": 10, "towel": 31, "couch": 6, "sink": 14, "backpack": 48, "lamp": 28, "bed": 11, "bookshelf": 18, "mirror": 71, "curtain": 21, "plant": 40, "whiteboard": 52, "radiator": 96, "kitchen cabinet": 29, "toilet paper": 49, "armchair": 23, "shoe": 63, "coffee table": 24, "toilet": 17, "bag": 47, "clothes": 32, "keyboard": 46, "bottle": 65, "recycling bin": 97, "nightstand": 34, "stool": 38, "tv": 33, "file cabinet": 75, "dresser": 36, "computer tower": 64, "telephone": 101, "cup": 130, "refrigerator": 27, "end table": 44, "jacket": 131, "shower curtain": 55, "bathtub": 42, "microwave": 59, "kitchen counter": 159, "sofa chair": 74, "paper towel dispenser": 82, "bathroom vanity": 1164, "suitcase": 93, "laptop": 77, "ottoman": 67, "shower wall": 128, "printer": 50, "counter": 35, "board": 69, "soap dispenser": 100, "stove": 62, "light": 105, "closet wall": 1165, "mini fridge": 165, "fan": 76, "tissue box": 230, "blanket": 54, "bathroom stall": 125, "copier": 72, "bench": 68, "bar": 145, "soap dish": 157, "laundry hamper": 1166, "storage bin": 132, "bathroom stall door": 1167, "light switch": 232, "coffee maker": 134, "tv stand": 51, "decoration": 250, "ceiling light": 1168, "range hood": 342, "blackboard": 89, "clock": 103, "wardrobe": 99, "rail": 95, "bulletin board": 154, "mat": 140, "trash bin": 1169, "ledge": 193, "seat": 116, "mouse": 202, "basket": 73, "shower": 78, "dumbbell": 1170, "paper": 79, "person": 80, "windowsill": 141, "closet": 57, "bucket": 102, "sign": 261, "speaker": 118, "dishwasher": 136, "container": 98, "stair rail": 1171, "shower curtain rod": 170, "tube": 1172, "bathroom cabinet": 1173, "storage container": 221, "paper bag": 570, "paper towel roll": 138, "ball": 168, "closet door": 276, "laundry basket": 106, "cart": 214, "dish rack": 323, "stairs": 58, "blinds": 86, "purse": 399, "bicycle": 121, "tray": 185, "plunger": 300, "paper cutter": 180, "toilet paper dispenser": 163, "bin": 66, "toilet seat cover dispenser": 208, "guitar": 112, "mailbox": 540, "handicap bar": 395, "fire extinguisher": 166, "ladder": 122, "column": 120, "pipe": 107, "vacuum cleaner": 283, "plate": 88, "piano": 90, "water cooler": 177, "cd case": 1174, "bowl": 562, "closet rod": 1175, "bathroom counter": 1156, "oven": 84, "stand": 104, "scale": 229, "washing machine": 70, "broom": 325, "hat": 169, "guitar case": 331, "rack": 87, "water pitcher": 488, "laundry detergent": 776, "hair dryer": 370, "pillar": 191, "divider": 748, "power outlet": 242, "dining table": 45, "shower floor": 417, "shower door": 188, "coffee kettle": 1176, "structure": 1178, "clothes dryer": 110, "toaster": 148, "ironing board": 155, "alarm clock": 572, "shower head": 1179, "water bottle": 392, "keyboard piano": 1180, "projector screen": 609, "case of water bottles": 1181, "toaster oven": 195, "music stand": 581, "coat rack": 1182, "storage organizer": 1183, "machine": 139, "folded chair": 1184, "fire alarm": 1185, "fireplace": 156, "vent": 408, "furniture": 213, "power strip": 1186, "calendar": 1187, "poster": 1188, "toilet paper holder": 115, "potted plant": 1189, "stuffed animal": 304, "luggage": 1190, "headphones": 312, "crate": 233, "candle": 286, "projector": 264, "mattress": 1191, "dustpan": 356, "drawer": 25, "rod": 750, "globe": 269, "footrest": 307, "piano bench": 410, "breakfast bar": 730, "step stool": 216, "hand rail": 1192, "vending machine": 119, "ceiling fan": 682, "swiffer": 434, "foosball table": 126, "jar": 919, "footstool": 85, "folded table": 1193, "round table": 108, "hamper": 135, "poster tube": 1194, "case": 432, "carpet": 53, "thermostat": 1195, "coat": 111, "water fountain": 305, "smoke detector": 1125, "flip flops": 1196, "cloth": 1197, "banner": 1198, "clothes hanger": 1199, "whiteboard eraser": 1200, "iron": 378, "instrument case": 591, "soap": 92, "block": 1098, "wall hanging": 291, "kitchen island": 1063, "toothbrush": 1135, "shirt": 189, "cutting board": 245, "vase": 194, "shower control valve": 1201, "exercise machine": 386, "compost bin": 1202, "shorts": 857, "tire": 452, "teddy bear": 1203, "bathrobe": 346, "handrail": 152, "faucet": 83, "pantry wall": 1204, "thermos": 726, "rug": 61, "cushion": 39, "tripod": 1117, "tupperware": 1205, "shoe rack": 415, "beer bottle": 1206, "treadmill": 153, "salt": 1207, "chest": 129, "dispenser": 220, "mirror door": 1208, "remote": 231, "folded ladder": 1209, "carton": 1210, "step": 117, "drying rack": 822, "slipper": 238, "pool table": 143, "soda stream": 1211, "toilet brush": 228, "loft bed": 494, "cooking pot": 226, "heater": 91, "messenger bag": 1072, "stapler": 435, "scanner": 345, "elliptical machine": 893, "kettle": 621, "metronome": 1212, "dumbell": 297, "music book": 1213, "rice cooker": 1214, "dart board": 1215, "sewing machine": 529, "grab bar": 1216, "flowerpot": 1217, "painting": 1218, "railing": 1219, "stair": 1220, "toolbox": 525, "nerf gun": 204, "binder": 693, "desk lamp": 179, "quadcopter": 1221, "pitcher": 1222, "hanging": 1223, "mail": 1224, "closet ceiling": 1225, "hoverboard": 1226, "beanbag chair": 1227, "water heater": 571, "spray bottle": 1228, "rope": 556, "plastic container": 280, "soap bottle": 1229, "ikea bag": 1230, "sleeping bag": 1231, "duffel bag": 1232, "frying pan": 746, "oven mitt": 1233, "pot": 1234, "hand dryer": 144, "dollhouse": 282, "shampoo bottle": 167, "hair brush": 1235, "tennis racket": 1236, "display case": 1237, "ping pong table": 234, "boiler": 563, "bag of coffee beans": 1238, "banana": 1239, "carseat": 1240, "helmet": 366, "umbrella": 816, "coffee box": 1241, "envelope": 719, "wet floor sign": 284, "clothing rack": 1242, "controller": 247, "bathroom wall": 1243, "podium": 1244, "storage box": 1245, "dolly": 1246, "shampoo": 1247, "paper tray": 592, "cabinet door": 385, "changing station": 1248, "poster printer": 1249, "screen": 133, "soap bar": 301, "crutches": 1250, "studio light": 379, "toilet flush button": 1251, "trunk": 450, "grocery bag": 1252, "plastic bin": 316, "pizza box": 1253, "legs": 1254, "car": 461, "shaving cream": 1255, "luggage stand": 1256, "shredder": 599, "statue": 281, "urinal": 1257, "hose": 1258, "bike pump": 1259, "coatrack": 319, "bear": 1260, "humidifier": 1261, "toothpaste": 546, "mouthwash bottle": 1262, "poster cutter": 1263, "golf bag": 1264, "food container": 1265, "camera": 1266, "yoga mat": 1267, "card": 1268, "mug": 1269, "cardboard": 689, "rack stand": 1270, "boxes of paper": 1271, "flag": 1272, "futon": 354, "magazine": 339, "exit sign": 1009, "rolled poster": 1273, "wheel": 1274, "blackboard eraser": 1275, "organizer": 361, "doll": 1276, "book rack": 326, "laundry bag": 1277, "sponge": 1278, "lotion bottle": 1279, "can": 212, "lunch box": 1280, "food display": 1281, "storage shelf": 794, "sliding wood door": 1282, "pants": 955, "wood": 387, "washcloth": 523, "workbench": 389, "organizer shelf": 1283, "frame": 146, "exercise ball": 372, "easel": 289, "garbage bag": 440, "roomba": 321, "garage door": 976, "bike lock": 1284, "briefcase": 1285, "hand towel": 357, "bath product": 1286, "star": 1287, "map": 365, "coffee bean bag": 1288, "headboard": 81, "ipad": 1289, "display rack": 1290, "traffic cone": 948, "toiletry": 174, "canopy": 1028, "massage chair": 1291, "paper organizer": 1292, "barricade": 1005, "platform": 235, "cap": 1293, "dumbbell plates": 1294, "elevator": 1295, "cooking pan": 1296, "trash bag": 1297, "santa": 1298, "jewelry box": 1299, "boat": 1300, "sock": 1301, "kinect": 1051, "crib": 566, "plastic storage bin": 1302, "cooler": 1062, "kitchen apron": 1303, "dishwashing soap bottle": 1304, "xbox controller": 1305, "banana holder": 1306, "ping pong paddle": 298, "airplane": 1307, "conditioner bottle": 1308, "tea kettle": 1309, "bedframe": 43, "wood beam": 1310, "toilet paper package": 593, "wall mounted coat rack": 1311, "film light": 1312, "ceiling lamp": 749, "chain": 623, "sofa": 1313, "sweater": 265, "kitchen mixer": 1314, "water softener": 1315, "banister": 448, "trolley": 257, "pantry shelf": 1316, "sofa bed": 786, "loofa": 801, "shower faucet handle": 972, "toy piano": 1317, "fish": 1318, "cat litter box": 657, "electric panel": 561, "curtain rod": 513, "bunk bed": 411, "chandelier": 1122, "tape": 922, "alarm": 518, "fire hose": 814, "toy dinosaur": 1319, "cone": 1320, "glass door": 649, "hatrack": 607, "subwoofer": 819, "fire sprinkler": 1321, "trash cabinet": 1322, "photo": 227, "barrier": 817, "beachball": 712, "folded boxes": 1323, "contact lens solution bottle": 1324, "covered box": 673, "folder": 459, "mail tray": 643, "magazine rack": 765, "sticker": 1008, "lotion": 225, "buddha": 1083, "file organizer": 813, "night lamp": 1145, "fuse box": 796, "knife block": 1325, "furnace": 363, "hand sanitzer dispenser": 1326, "teapot": 997, "pen holder": 1327, "tray rack": 1328, "wig": 1329, "switch": 182, "night light": 1330, "notepad": 1331, "mail bin": 1332, "elevator button": 1333, "gaming wheel": 939, "drum set": 1334, "cosmetic bag": 480, "coffee mug": 907, "closet shelf": 1335, "baby mobile": 1336, "diaper bin": 829, "door wall": 947, "stepstool": 1116, "dress rack": 733, "cover": 123, "shopping bag": 506, "sliding door": 569, "exercise bike": 1337, "recliner chair": 1338, "soda can": 1339, "stovetop": 1340, "stepladder": 851, "tap": 142, "cable": 436, "baby changing station": 1341, "costume": 1342, "rocking chair": 885, "media center": 815, "towel rack": 401, "medal": 1343, "telescope": 1344, "closet doorframe": 1345, "glass": 160, "baseball cap": 1126, "battery disposal jar": 1346, "mop": 332, "tank": 397, "centerpiece": 551, "stick": 1163, "closet floor": 1347, "dryer sheets": 1348, "bycicle": 803, "flower stand": 484, "air mattress": 1349, "clip": 1350, "side table": 222, "display": 1351, "postcard": 1352, "display sign": 828, "paper towel": 1353, "boot": 612, "tennis racket bag": 1354, "air hockey table": 1355, "food bag": 1356, "starbucks cup": 1357}

def rle_decode(rle):
    length = rle["length"]
    s = rle["counts"]
    if isinstance(s, str):
        s = s.split()
    s = np.asarray(s, dtype=np.int32)
    starts, nums = s[0::2], s[1::2]
    starts = starts - 1
    ends = starts + nums
    mask = np.zeros(length, dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask

def audit(scene, pth_path, data_dir, out):
    d = torch.load(pth_path, map_location="cpu")
    masks, cats, conf = d["ins"], d["final_class"], d["conf"]
    coord = np.load(data_dir + "/coord.npy")
    seg = np.load(data_dir + "/segment200.npy")
    inst = np.load(data_dir + "/instance.npy")
    N = coord.shape[0]
    res = {"scene": scene, "N_pts": int(N), "n_instances": int(len(masks)),
           "mask_lengths_ok": True, "mask_lengths": [], "class_purity": {},
           "coverage": 0.0, "overlap_frac": 0.0, "conf_range": [float(conf.min()), float(conf.max())]}
    inst_id = np.full(N, -1, dtype=np.int32)
    multi = np.zeros(N, dtype=np.int32)
    per_class_pure = {}
    per_class_count = {}
    gt_match = np.zeros(N, dtype=np.int32)  # mask class == GT class
    inst_valid = 0
    for k in range(len(masks)):
        m = masks[k]
        mask = rle_decode(m) if isinstance(m, dict) else (m == 1).numpy().astype(np.uint8)
        if mask.shape[0] != N:
            res["mask_lengths_ok"] = False
            res["mask_lengths"].append(int(mask.shape[0]))
            continue
        idx = np.flatnonzero(mask)
        c = int(cats[k])
        name = INSTANCE_CAT[c]
        gid = NAME2ID.get(name, -99)
        inst_id[idx] = k
        multi_here = inst_id[idx] >= 0
        # overlap accounting: count points already assigned
        already = (inst_id[idx] != -1) & (inst_id[idx] != k)
        # simpler: track multiplicity
        n_prev = np.count_nonzero(inst_id[idx] != k)
        multi[idx] += 1
        if gid >= 0:
            gt = seg[idx]
            ok = np.count_nonzero(gt == gid)
            per_class_pure[name] = per_class_pure.get(name, [0, 0])
            per_class_pure[name][0] += ok
            per_class_pure[name][1] += len(idx)
            gt_match[idx] += (gt == gid)
        inst_valid += 1
        del n_prev
    cov = np.count_nonzero(inst_id >= 0)
    res["coverage"] = float(cov) / N
    res["overlap_frac"] = float(np.count_nonzero(multi > 1)) / N
    res["class_purity"] = {k: round(v[0] / v[1], 4) for k, v in per_class_pure.items() if v[1] > 0}
    res["class_support"] = {k: v[1] for k, v in per_class_pure.items()}
    # summary purity = weighted mean
    tot_ok = sum(v[0] for v in per_class_pure.values()); tot = sum(v[1] for v in per_class_pure.values())
    res["mean_purity_weighted"] = round(tot_ok / tot, 4) if tot else None
    res["n_instances_valid"] = inst_valid
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["scene","N_pts","n_instances","mask_lengths_ok","coverage","overlap_frac","mean_purity_weighted","n_instances_valid"]}, indent=1))
    return res

if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
