#!/usr/bin/env python3
"""
Decisive hypothesis test: which label list does the released Open3DIS cache's
`final_class` index into?

Anchor = official ScanNet200 taxonomy (from the fork's canonical copy of the
official constants: scannet200_constants.py). We test every candidate decoder
D(fc) -> official class NAME, and score it against the 312-scene aggregate
fc x segment200 distributions (map_isb.json / map_gsam.json), where
segment200 = 0-based position index into CLASS_LABELS_200 (== VALID_CLASS_IDS_200).

score(fc) = weighted fraction of points whose segment200 value equals
            CLASS_LABELS_200.index(NAME(D(fc))).
"""
import json, re, sys, collections

FORK_CONSTANTS = r"D:\Ai\a800\fewshot\HOP3D_official_20260626\pointcept\datasets\preprocessing\scannet\meta_data\scannet200_constants.py"
MAP_ISB = r"D:\Ai\a800\新方法\双教师\p0_audit\results\map_isb.json"
MAP_GSAM = r"D:\Ai\a800\新方法\双教师\p0_audit\results\map_gsam.json"

def parse_constants(path):
    src = open(path, encoding="utf-8").read()
    def grab(name):
        m = re.search(r"^%s\s*=\s*\((.*?)\)" % name, src, re.S | re.M)
        body = m.group(1)
        return [x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", body)] or \
               [int(x) for x in re.findall(r"\d+", body)]
    labels = grab("CLASS_LABELS_200")
    valid_ids = [int(x) for x in re.findall(r"^\s+(\d+),", re.search(r"^VALID_CLASS_IDS_200\s*=\s*\((.*?)\)\s*$", src, re.S|re.M).group(1), re.M)]
    # CLASS_LABELS_BASE_NOVEL is a list literal, not tuple: parse it directly
    m2 = re.search(r"^CLASS_LABELS_BASE_NOVEL\s*=\s*\[(.*?)\]", src, re.S | re.M)
    if m2:
        base_novel = [x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", m2.group(1))]
    else:
        m3 = re.search(r"^CLASS_LABELS_BASE_NOVEL\s*=\s*\((.*?)\)", src, re.S | re.M)
        base_novel = [x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", m3.group(1))]
    base = [x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", re.search(r"^CLASS_LABELS_BASE\s*=\s*\((.*?)\)", src, re.S|re.M).group(1))]
    return labels, valid_ids, base_novel, base

LABELS, VALID_IDS, BASE_NOVEL, BASE = parse_constants(FORK_CONSTANTS)
assert len(LABELS) == len(VALID_IDS) == 200, (len(LABELS), len(VALID_IDS))
name2pos = {n: i for i, n in enumerate(LABELS)}

# INSTANCE_CAT = official list minus wall(0) and floor(2) -> chair-first, 198 entries
INSTANCE_CAT = [n for n in LABELS if n not in ("wall", "floor")]

print("CLASS_LABELS_200[0:20] =", LABELS[0:20])
print("INSTANCE_CAT len =", len(INSTANCE_CAT), " first 5:", INSTANCE_CAT[:5])
print("GFS-57 len =", len(BASE_NOVEL), " base =", BASE)
print("VALID_IDS[168:178] sample =", VALID_IDS[168:178])

def build_decoders():
    d = {}
    d["official_wallfirst_pos"] = lambda fc: LABELS[fc] if 0 <= fc < 200 else None
    d["official_pos_plus1"]     = lambda fc: LABELS[fc + 1] if 0 <= fc + 1 < 200 else None
    d["official_pos_minus1"]    = lambda fc: LABELS[fc - 1] if 0 <= fc - 1 < 200 else None
    d["instance_cat_chairfirst"]= lambda fc: INSTANCE_CAT[fc] if 0 <= fc < len(INSTANCE_CAT) else None
    d["instance_cat_plus1"]     = lambda fc: INSTANCE_CAT[fc + 1] if 0 <= fc + 1 < len(INSTANCE_CAT) else None
    d["instance_cat_minus1"]    = lambda fc: INSTANCE_CAT[fc - 1] if 0 <= fc - 1 >= 0 and fc - 1 < len(INSTANCE_CAT) else None
    # final_class -> official NYU40-style id directly
    id2name = {}
    for pos, vid in enumerate(VALID_IDS):
        id2name[vid] = LABELS[pos]
    d["nyu40_id_direct"] = lambda fc: id2name.get(fc)
    # final_class -> position in 198-compressed scan200 (VALID list without wall/floor)
    comp = [(pos, vid) for pos, vid in enumerate(VALID_IDS) if vid not in (1, 3)]
    d["compressed198_pos"] = lambda fc: LABELS[comp[fc][0]] if 0 <= fc < len(comp) else None
    return d

def load_map(path):
    data = json.load(open(path, encoding="utf-8"))
    out = {}
    for fc, v in data.items():
        seg_tot = collections.Counter()
        for pair in v["top"]:
            seg_tot[int(pair[0])] += int(pair[1])
        # fill remainder to total (top-8 undercounts): distribute nothing, just keep top
        out[int(fc)] = (v["tot"], seg_tot)
    return out

def evaluate(maps, decoders, label):
    print("\n==== hypothesis test on", label, "====")
    rows = []
    for dname, decoder in decoders.items():
        correct = 0
        total = 0
        covered_fc = 0
        fc_correct = 0
        fc_total = 0
        for fc, (tot, seg_tot) in maps.items():
            name = decoder(fc)
            if name is None:
                continue
            target_pos = name2pos.get(name)
            if target_pos is None:
                continue
            fc_correct += seg_tot.get(target_pos, 0)
            fc_total += tot
        acc = fc_correct / max(fc_total, 1)
        rows.append((acc, fc_correct, fc_total, dname))
    rows.sort(reverse=True)
    for acc, c, t, name in rows:
        print(f"{name:28s} weighted-correct {c:>12,}/{t:>13,} = {acc:.4f}")

isb = load_map(MAP_ISB)
gsam = load_map(MAP_GSAM)
dec = build_decoders()
for label, m in (("ISB (ISBNet-GSAM cache)", isb), ("GSAM cache", gsam)):
    evaluate(m, dec, label)
