#!/usr/bin/env python3
"""
Build the official-ScanNet200-anchored static alignment:

  Open3DIS final_class  --INSTANCE_CAT_SCANNET_200-->  official ScanNet200 name
  official name         --CLASS_LABELS_200 position-->  VALID_CLASS_IDS_200 id (=fork segment200 value)
  official name         --name match-->                GFS-57 id (CLASS_LABELS_BASE_NOVEL order)

Outputs:
  open3dis_fc2scannet200.yaml  : full 0..197 fc -> official mapping + per-fc validation
  gfs57_to_scannet200.yaml     : GFS-57 <-> official ScanNet200 anchor table
  coverage_report.txt          : new coverage vs old empirical mapping
"""
import re, json, collections, yaml

FORK = r"D:\Ai\a800\fewshot\HOP3D_official_20260626\pointcept\datasets\preprocessing\scannet\meta_data\scannet200_constants.py"
FC_GSAM = r"D:\Ai\a800\新方法\双教师\static_alignment\fc_gsam_all.json"
FC_ISB  = r"D:\Ai\a800\新方法\双教师\static_alignment\fc_isb_all.json"
MAP_GSAM = r"D:\Ai\a800\新方法\双教师\p0_audit\results\map_gsam.json"
MAP_ISB  = r"D:\Ai\a800\新方法\双教师\p0_audit\results\map_isb.json"

src = open(FORK, encoding="utf-8").read()
def grab_list(name, bracket):
    if bracket:
        m = re.search(r"^%s\s*=\s*\[(.*?)\]" % name, src, re.S | re.M)
    else:
        m = re.search(r"^%s\s*=\s*\((.*?)\)\s*$" % (name,), src, re.S | re.M)
    body = m.group(1)
    return [x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", body)]
LABELS = grab_list("CLASS_LABELS_200", bracket=False)
VALID_IDS = [int(x) for x in re.findall(r"^\s+(\d+),", re.search(r"^VALID_CLASS_IDS_200\s*=\s*\((.*?)\)\s*$", src, re.S|re.M).group(1), re.M)]
GFS57 = grab_list("CLASS_LABELS_BASE_NOVEL", bracket=True)
BASE = set(x.strip().strip("'\"") for x in re.findall(r"['\"]([^'\"]+)['\"]", re.search(r"^CLASS_LABELS_BASE\s*=\s*\((.*?)\)", src, re.S|re.M).group(1)))
assert len(LABELS) == len(VALID_IDS) == 200
assert len(GFS57) == 57
INSTANCE_CAT = [n for n in LABELS if n not in ("wall", "floor")]
pos2name = {i: n for i, n in enumerate(LABELS)}
name2pos = {n: i for i, n in enumerate(LABELS)}
name2id  = {n: v for n, v in zip(LABELS, VALID_IDS)}
assert name2id["wall"] == 1 and name2id["chair"] == 2 and name2id["floor"] == 3 and name2id["table"] == 4

gsam = json.load(open(FC_GSAM, encoding="utf-8"))
isb  = json.load(open(FC_ISB, encoding="utf-8"))
mapg = json.load(open(MAP_GSAM, encoding="utf-8"))
mapi = json.load(open(MAP_ISB, encoding="utf-8"))
def fc_tot(m, fc):
    v = m.get(str(fc))
    return v["tot"] if v else 0

rows = []
covered_pts_g = covered_pts_i = 0
total_pts_g = sum(fc_tot(mapg, fc) for fc in range(198))
total_pts_i = sum(fc_tot(mapi, fc) for fc in range(198))
old_fc_set = set()
for fc in range(198):
    nm = INSTANCE_CAT[fc]
    pos = name2pos[nm]
    vid = name2id[nm]
    gfs_id = GFS57.index(nm) if nm in GFS57 else None
    split = ("base" if nm in BASE else "novel") if gfs_id is not None else None
    # validation: clean instance agreement under this decode (both caches)
    def stat(j, fc):
        v = j.get(str(fc))
        return v
    sg, si = stat(gsam, fc), stat(isb, fc)
    vg = {"n_clean": sg["n_clean"] if sg else 0, "gt_mode_name": (sg or {}).get("gt_mode_name")}
    vi = {"n_clean": si["n_clean"] if si else 0, "gt_mode_name": (si or {}).get("gt_mode_name")}
    if gfs_id is not None:
        covered_pts_g += fc_tot(mapg, fc)
        covered_pts_i += fc_tot(mapi, fc)
    rows.append({
        "final_class": fc, "canonical_name": nm, "scannet200_id": vid,
        "class_labels_200_pos": pos, "gfs_id": gfs_id, "gfs_split": split,
        "gsam_clean_inst": vg["n_clean"], "gsam_gt_mode": vg["gt_mode_name"],
        "isb_clean_inst": vi["n_clean"], "isb_gt_mode": vi["gt_mode_name"],
    })

# ---- outputs ----
def fc2yaml(rows):
    out = {}
    for r in rows:
        out[r["final_class"]] = {
            "canonical_name": r["canonical_name"],
            "scannet200_id": r["scannet200_id"],
            "class_labels_200_position": r["class_labels_200_pos"],
            "gfs_id": r["gfs_id"],
            "gfs_split": r["gfs_split"],
            "validation": {
                "gsam_clean_instances": r["gsam_clean_inst"],
                "gsam_gt_mode_name": r["gsam_gt_mode"],
                "isb_clean_instances": r["isb_clean_inst"],
                "isb_gt_mode_name": r["isb_gt_mode"],
            },
        }
    return {
        "version": "open3dis_fc2scannet200_v3_static",
        "anchor": "official ScanNet200 (scannet200_constants.py VALID_CLASS_IDS_200 / CLASS_LABELS_200)",
        "decoding": "final_class is a 0-based index into INSTANCE_CAT_SCANNET_200 "
                    "(official CLASS_LABELS_200 with wall/floor removed; == ablation/name.py CLASSES_200)",
        "n_fc_total": 198,
        "n_fc_in_gfs57": sum(1 for r in rows if r["gfs_id"] is not None),
        "classes": out,
    }
data = fc2yaml(rows)
with open(r"双教师\static_alignment\open3dis_fc2scannet200_v3.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

gfs_rows = []
for gix, nm in enumerate(GFS57):
    gfs_rows.append({
        "gfs_id": gix, "canonical_name": nm,
        "scannet200_id": name2id[nm], "class_labels_200_pos": name2pos[nm],
        "split": "base" if nm in BASE else "novel",
    })
gfs_data = {
    "version": "gfs57_to_scannet200_v1_static",
    "source": "GFS-VL paper supplementary benchmark class lists + fork scannet200_constants.py",
    "order": "gfs_id = index in CLASS_LABELS_BASE_NOVEL (0..56). scannet200_id = official VALID_CLASS_IDS_200 value; "
             "== fork segment200 value (position into CLASS_LABELS_200).",
    "classes": {r["gfs_id"]: {k: v for k, v in r.items() if k != "gfs_id"} for r in gfs_rows},
}
with open(r"双教师\static_alignment\gfs57_to_scannet200_v1.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(gfs_data, f, allow_unicode=True, sort_keys=False)

print("=== coverage: number of fc whose official name is one of GFS-57 ===")
n_in = sum(1 for r in rows if r["gfs_id"] is not None)
print("fc in GFS-57:", n_in, "/ 198")
print(f"GSAM point coverage (fc-total-weighted): {covered_pts_g:,} / {total_pts_g:,} = {covered_pts_g/max(total_pts_g,1):.3f}")
print(f"ISB  point coverage (fc-total-weighted): {covered_pts_i:,} / {total_pts_i:,} = {covered_pts_i/max(total_pts_i,1):.3f}")
print()
print("=== GFS-57 classes NOT covered by any fc (no Open3DIS evidence) ===")
covered_names = {r["canonical_name"] for r in rows if r["gfs_id"] is not None}
missing = [nm for nm in GFS57 if nm not in covered_names]
print("num missing:", len(missing))
print(missing)

# GFS-57 classes NOT covered by any fc is reported below inside print block
with open(r"双教师\static_alignment\coverage_report.txt", "w", encoding="utf-8") as f:
    f.write("Static alignment coverage report\n===============================\n")
    f.write(f"fc in GFS-57: {n_in}/198\n")
    f.write(f"GSAM point coverage (fc-weight): {covered_pts_g:,}/{total_pts_g:,} = {covered_pts_g/max(total_pts_g,1):.3f}\n")
    f.write(f"ISB  point coverage (fc-weight): {covered_pts_i:,}/{total_pts_i:,} = {covered_pts_i/max(total_pts_i,1):.3f}\n")
    f.write(f"GFS-57 missing from any fc: {len(missing)} -> {missing}\n")
    f.write("\nNote: coverage here = fc->official mapping coverage, i.e. the fraction of cache points whose\n"
            "max-conf final_class decodes to one of the GFS-57 classes. It is NOT semantic accuracy.\n")
print("\ncoverage_report.txt written.")
