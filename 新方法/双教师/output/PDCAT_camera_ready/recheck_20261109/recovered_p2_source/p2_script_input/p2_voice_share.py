import json, pathlib, sys, os, random, numpy as np
sys.path.insert(0,'fewshot/HOP3D/dual_teacher_v4')
from gfs_class_space_v4 import GFS57_INTERLEAVED
from collections import Counter

# Simulate voice share for regis2 v3_cb with A1A2 vs v2
# Use 30 scenes sample
GT_ROOT="/datasets/public/ScanNet200/train"
import pathlib, random
all_scenes=sorted([p.name for p in pathlib.Path(GT_ROOT).iterdir() if p.is_dir()])
random.seed(1)
sample=random.sample(all_scenes, 30)

# Load class weights for regis2 v3
w_v3=json.load(open('/tmp/class_weight_v3_regis2.json'))
w_v2=json.load(open('/tmp/class_weight_v2_regis2.json'))
# w is dict str->float
w_v3_arr=np.array([w_v3[str(i)] for i in range(57)], dtype=np.float32)
w_v2_arr=np.array([w_v2[str(i)] for i in range(57)], dtype=np.float32)

# For A1: anchor_w = clip(1+3*(conf-0.6),0.3,3)
def anchor_w(conf):
    return np.clip(1.0+3.0*(conf-0.6),0.3,3.0)

# For each scene, we need to estimate supervised points composition
# Simplified: Use actual anchor package to count anchor points per scene, and assume VLM pseudo fills remaining void (~30% of points) and GT patches ~5%?
# Instead, we can directly compute from the dataset's get_data simulation? Simpler: Use anchor counts and assume total supervised points per scene ~ 102400 *0.6 (since 40% void + base)
# But we need per-class share.

# For this offline simulation, we will use the actual anchor package's per-class counts and assume other supervision is uniform
# Let's just compute anchor share of total anchor points vs total points, and per-class anchor share

# For regis2 v3 vs v2
for reg in [2]:
    v3_path=f"/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis{reg}_v3_cb"
    v2_path=f"/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis{reg}_v2"
    man_v3=json.load(open(v3_path+"/manifest.json"))
    man_v2=json.load(open(v2_path+"/manifest.json"))
    # total points
    total_pts_v3=man_v3['total_points']
    total_anchor_v3=man_v3['anchor_points']
    total_pts_v2=man_v2['total_points']
    total_anchor_v2=man_v2['anchor_points']
    print(f"REGIS{reg} raw anchor share v2 {total_anchor_v2/total_pts_v2*100:.3f}% v3 {total_anchor_v3/total_pts_v3*100:.3f}% ratio {total_anchor_v3/total_anchor_v2:.3f}")
    # For P2, need anchor share >=1.5x current (~2% -> >=3%)
    # v3 is 2.88% vs 2.21% =1.30x, so fails 1.5x
    # Now compute effective share with weighting
    # Need to estimate per-anchor weight
    # For v3, we have conf distribution from earlier P1: mean 0.816, so average anchor_w = 1+3*(0.816-0.6)=1.648, clip to 3, so avg ~1.65
    # For v2 without conf, anchor_w=1
    # So effective anchor points = total_anchor * avg_anchor_w * avg_class_weight_novel?
    # For v3, avg class weight for novel anchor points: need to compute weighted by per-class counts
    # Let's compute
    cnt_v3=Counter()
    for row in man_v3['scenes']:
        for k,v in row.get('class_counts',{}).items():
            cnt_v3[int(k)]+=v
    cnt_v2=Counter()
    for row in man_v2['scenes']:
        for k,v in row.get('class_counts',{}).items():
            cnt_v2[int(k)]+=v
    # Compute avg class weight for anchor points
    # For v3, w_v3_arr per class
    total_w_anchor_v3=0
    total_w_anchor_v2=0
    for cid,cc in cnt_v3.items():
        total_w_anchor_v3+=cc*w_v3_arr[cid]*1.65  # approx anchor_w
    for cid,cc in cnt_v2.items():
        total_w_anchor_v2+=cc*w_v2_arr[cid]*1.0
    # For non-anchor supervised points: assume they are mostly base and VLM pseudo which have weight ~1*class_weight? For base, w=1, for novel VLM pseudo, w ~ maybe 0.5-1? Hard to estimate.
    # Simplify: Assume total supervised points per scene ~ 60000 (since 102400 crop, ~60% supervised)
    # Total supervised across 1201 scenes ~ 72M (60% of 174M)
    total_supervised_est=total_pts_v3*0.6
    # Non-anchor supervised = total_supervised - total_anchor
    non_anchor_v3=total_supervised_est-total_anchor_v3
    non_anchor_v2=total_supervised_est-total_anchor_v2
    # Assume avg weight for non-anchor =1 (since base 1 and novel pseudo weight ~1)
    total_w_non_anchor_v3=non_anchor_v3*1.0
    total_w_non_anchor_v2=non_anchor_v2*1.0
    total_w_v3=total_w_anchor_v3+total_w_non_anchor_v3
    total_w_v2=total_w_anchor_v2+total_w_non_anchor_v2
    share_v3=total_w_anchor_v3/total_w_v3
    share_v2=total_w_anchor_v2/total_w_v2
    print(f" effective anchor share v2 {share_v2*100:.3f}% v3 {share_v3*100:.3f}% ratio {share_v3/share_v2:.3f} (need >=1.5x)")
    # Per-class share: cb tail vs head
    # For v3, compute per-class anchor share of total anchor
    # Head: couch (871k), Tail: bag (2737) etc. But with weighting, tail gets higher weight.
    # Compute cb13 total
    cb_names=["shower curtain","kitchen counter","shower wall","bag","book","clothes","jacket","mirror","telephone","recycling bin","bathroom vanity","paper towel dispenser","office chair"]
    cb_ids=[GFS57_INTERLEAVED.index(n) for n in cb_names]
    # For v3, compute weighted cb share
    cb_weighted_v3=sum(cnt_v3.get(cid,0)*w_v3_arr[cid]*1.65 for cid in cb_ids)
    cb_weighted_v2=sum(cnt_v2.get(cid,0)*w_v2_arr[cid]*1.0 for cid in cb_ids)
    print(f" cb13 weighted anchor v2 {cb_weighted_v2:.0f} v3 {cb_weighted_v3:.0f} ratio {cb_weighted_v3/max(cb_weighted_v2,1):.3f}")
    # For tail/head ratio: use bag vs couch
    couch_id=GFS57_INTERLEAVED.index('couch')
    bag_id=GFS57_INTERLEAVED.index('bag')
    # Weighted counts
    couch_w_v3=cnt_v3.get(couch_id,0)*w_v3_arr[couch_id]*1.65
    bag_w_v3=cnt_v3.get(bag_id,0)*w_v3_arr[bag_id]*1.65
    couch_w_v2=cnt_v2.get(couch_id,0)*w_v2_arr[couch_id]*1.0
    bag_w_v2=cnt_v2.get(bag_id,0)*w_v2_arr[bag_id]*1.0
    print(f" couch vs bag weighted v2 couch {couch_w_v2:.0f} bag {bag_w_v2:.0f} ratio bag/couch {bag_w_v2/max(couch_w_v2,1):.5f}")
    print(f" couch vs bag weighted v3 couch {couch_w_v3:.0f} bag {bag_w_v3:.0f} ratio {bag_w_v3/max(couch_w_v3,1):.5f} (need tail/head >=2x improvement?)")
    # Also check office chair vs couch? Office chair is also head
    oc_id=GFS57_INTERLEAVED.index('office chair')
    oc_w_v3=cnt_v3.get(oc_id,0)*w_v3_arr[oc_id]*1.65
    print(f" office chair weighted v3 {oc_w_v3:.0f}")

