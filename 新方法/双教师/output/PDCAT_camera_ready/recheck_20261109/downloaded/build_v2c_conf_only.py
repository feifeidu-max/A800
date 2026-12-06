#!/usr/bin/env python3
"""Build v2c packages: v2 anchors (byte-identical) + materialized anchor_conf/anchor_teacher.

Per P4 round-1 fix and the M5 fallback (report §10): the v3 wave trains on
v2 anchors, but A1 needs per-point conf.  We join the isotonic-calibrated
conf of B'' (p2_bprime_v1 evidence, the same source the v2 builder used)
onto every v2 anchor point.  Anchors are NOT reselected: npz `anchor` arrays
are copied byte-for-byte so the E6 pairing identity is preserved.

teacher = 0 for all anchor points (v2 anchors are all B instance-pooled).
"""
import glob, hashlib, json, os, sys
import numpy as np

sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4")
from gfs_class_space_v4 import BF2BN, NUM_BASE  # noqa: E402
from build_v3_cb_targets import _apply_isotonic, _build_isotonic_map  # noqa: E402

BASE = "/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4"
BP = "/chencen005/users/duqifei/open3dis_cache/p2_bprime_v1"


def build_one(reg: str) -> dict:
    src_map = {"1": f"{BASE}/f2_anchor_isb_regis1_v2",
               "2": f"{BASE}/f2_anchor_isb_regis2_v2",
               "3": f"{BASE}/f2_anchor_isb_regis3_v2",
               "4": f"{BASE}/f2_anchor_isb_regis4",
               "5": f"{BASE}/f2_anchor_isb_regis5"}
    src = src_map[reg]
    dst = f"{BASE}/f2_anchor_isb_regis{reg}_v2c"
    man = json.load(open(f"{src}/manifest.json"))
    cal = json.load(open(man["calibration_json"]))
    primary_iso = _build_isotonic_map(cal)
    thr_raw = {int(k): float(v) for k, v in cal["min_open3dis_conf_by_class"].items()}
    cal_space = str(cal.get("class_space", "gfs57_interleaved"))
    from gfs_class_space_v4 import to_interleaved
    thr_bn = {int(to_interleaved(np.asarray([k], dtype=np.int64), cal_space)[0]): v
              for k, v in thr_raw.items()}

    os.makedirs(dst, exist_ok=True)
    stats = {"scenes": 0, "anchors": 0, "conf_ok": 0, "mismatch_fallback": 0,
             "invalid_evidence": 0, "conf_min": 1.0, "conf_mean_sum": 0.0}
    scenes_out = []
    for f in sorted(glob.glob(src + "/scene*.npz")):
        sid = os.path.basename(f)[: -len(".npz")]
        d = np.load(f)
        anchor = d["anchor"]
        ev = np.load(f"{BP}/regis{reg}/{sid}.npz")
        top1 = np.asarray(ev["top1"], dtype=np.int64).reshape(-1)      # interleaved
        conf = np.asarray(ev["conf"], dtype=np.float32).reshape(-1)
        valid = np.asarray(ev["valid"], dtype=bool).reshape(-1)
        n = anchor.size
        assert top1.size == n, f"{sid}: evidence size {top1.size} != anchor {n}"

        anchor_conf = np.zeros(n, dtype=np.float16)
        anchor_teacher = np.full(n, -1, dtype=np.int8)
        am = anchor >= NUM_BASE
        idx = np.flatnonzero(am)
        labels_bn = BF2BN[anchor[idx].astype(np.int64)]
        ok = valid[idx] & (top1[idx] == labels_bn)
        # primary: calibrated conf of B'' own prediction
        conf_f = conf[idx].astype(np.float64)
        cal_vals = np.empty(idx.size, dtype=np.float64)
        for lab in np.unique(labels_bn):
            m = labels_bn == lab
            edges, values = primary_iso.get(int(lab), (None, None))
            cal_vals[m] = _apply_isotonic(conf_f[m], edges, values)
        cal_vals = np.clip(np.nan_to_num(cal_vals, nan=0.0), 0.0, 1.0)
        # fallback for mismatch/invalid: calibrated class threshold (conservative low)
        fb = np.zeros(idx.size, dtype=np.float64)
        for lab in np.unique(labels_bn):
            m = labels_bn == lab
            edges, values = primary_iso.get(int(lab), (None, None))
            fb[m] = _apply_isotonic(thr_bn.get(int(lab), 0.5), edges, values)
        fb = np.clip(np.nan_to_num(fb, nan=0.5), 0.0, 1.0)
        use_cal = np.where(ok, cal_vals, fb)
        anchor_conf[idx] = use_cal.astype(np.float16)
        anchor_teacher[idx] = 0

        np.savez(
            f"{dst}/{sid}.npz",
            schema=np.array("dualteach_f2_anchor_target_v1"),
            scene_id=np.array(sid),
            anchor=anchor,                      # byte-identical to v2
            anchor_conf=anchor_conf,
            anchor_teacher=anchor_teacher,
        )
        stats["scenes"] += 1
        stats["anchors"] += int(am.sum())
        stats["conf_ok"] += int(ok.sum())
        stats["mismatch_fallback"] += int((~ok & valid[idx]).sum())
        stats["invalid_evidence"] += int((~valid[idx]).sum())
        vals = anchor_conf[idx].astype(np.float64)
        if vals.size:
            stats["conf_min"] = min(stats["conf_min"], float(vals.min()))
            stats["conf_mean_sum"] += float(vals.mean())
        scenes_out.append({"scene": sid, "n_points": int(n),
                           "anchor_sha256": hashlib.sha256(anchor.tobytes()).hexdigest(),
                           "conf_mean": round(float(vals.mean()), 4)})
    out_man = dict(man)
    out_man["schema"] = "dualteach_f2_anchor_target_v1_v2c"
    out_man["parent_manifest"] = f"{src}/manifest.json"
    out_man["conf_source"] = f"{BP}/regis{reg} + {man['calibration_json']}"
    out_man["conf_stats"] = {k: v for k, v in stats.items() if k != "scenes"}
    out_man["scenes"] = scenes_out
    json.dump(out_man, open(f"{dst}/manifest.json", "w"))
    return stats


def verify(reg: str) -> dict:
    src_map = {"1": f"{BASE}/f2_anchor_isb_regis1_v2",
               "2": f"{BASE}/f2_anchor_isb_regis2_v2",
               "3": f"{BASE}/f2_anchor_isb_regis3_v2",
               "4": f"{BASE}/f2_anchor_isb_regis4",
               "5": f"{BASE}/f2_anchor_isb_regis5"}
    src = src_map[reg]
    dst = f"{BASE}/f2_anchor_isb_regis{reg}_v2c"
    bad = 0
    tot_anchor = 0
    conf_nonzero = 0
    for f in sorted(glob.glob(src + "/scene*.npz")):
        sid = os.path.basename(f)[: -len(".npz")]
        a = np.load(f)["anchor"]
        b = np.load(f"{dst}/{sid}.npz")
        if not np.array_equal(a, b["anchor"]):
            bad += 1
        am = a >= NUM_BASE
        tot_anchor += int(am.sum())
        conf_nonzero += int((b["anchor_conf"][am].astype(np.float32) > 1e-6).sum())
    return {"scenes_mismatch": bad, "anchors": tot_anchor, "conf_nonzero": conf_nonzero}


if __name__ == "__main__":
    out = {}
    import sys as _sys
    folds = tuple(_sys.argv[1:]) or ("2", "4", "5")
    for reg in folds:
        st = build_one(reg)
        vf = verify(reg)
        st["conf_mean_avg"] = st.pop("conf_mean_sum") / max(st["scenes"], 1)
        out[f"regis{reg}"] = {"build": st, "verify": vf}
        print(f"regis{reg}: {json.dumps(out[f'regis{reg}'])}", flush=True)
    json.dump(out, open("/tmp/v2c_build_stats.json", "w"), indent=2)
    print("V2C DONE")
