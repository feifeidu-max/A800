#!/usr/bin/env python3
"""Independent, CPU-only acceptance of the completed Sonata attempt2 artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

START = time.monotonic()
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))

def timeout(_s, _f):
    raise TimeoutError("28-second internal verification deadline")
signal.signal(signal.SIGALRM, timeout)
signal.alarm(28)
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107")
RUN = ROOT / "runs/smoke_attempt2"
COORD = Path("/datasets/public/ScanNet200/train/scene0392_00/coord.npy")
SUMMARY_SHA = "ab531ce255919dfd8f86661f7a3ea2cf574485c4e9d64b48f6874a52e50acb3e"
COORD_SHA = "ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6"
N, M = 237895, 160916
ARTIFACTS = {"features.npz", "model_before.json", "model_after.json", "input_manifest.json", "runtime.json", "effective_config.json"}
FIELDS = {"grid_feat", "inverse", "point_id", "representative_point_id", "grid_coord"} | {"pooling_inverse_"+str(i) for i in range(4)}
report = {"status": "running", "scene": "scene0392_00", "attempt": 2,
          "purpose": "artifact_and_original_point_interface_acceptance_only",
          "gpu_used": False, "new_forward": False, "color_or_GT_read": False,
          "locked_val_or_unstarted_cache_read": False, "method_success": False,
          "formal_eligible": False, "checks": [], "hashes": {}, "pooling": []}
stamps = {}

def check(name, ok, detail=None):
    row = {"name": name, "passed": bool(ok)}
    if detail is not None:
        row["detail"] = detail
    report["checks"].append(row)
    if not ok:
        raise ValueError(name)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def bind(path, expected):
    a = path.stat(); actual = sha(path); b = path.stat()
    check("sha:"+path.name, actual == expected and (a.st_size,a.st_mtime_ns) == (b.st_size,b.st_mtime_ns))
    report["hashes"][str(path)] = actual
    stamps[str(path)] = (b.st_size,b.st_mtime_ns)

def read_json(name):
    return json.loads((RUN/name).read_text(encoding="utf-8"))

def verify():
    bind(RUN/"summary.json", SUMMARY_SHA)
    summary = read_json("summary.json")
    check("single_completed_smoke", summary["status"] == "completed" and summary["completed"] is True
          and summary["smoke_passed"] is True and summary["forward_count"] == 1
          and summary["scene"] == "scene0392_00" and summary["query_gt_loaded"] is False)
    check("exact_artifact_set", set(summary["artifact_sha256"]) == ARTIFACTS)
    for name in sorted(ARTIFACTS):
        bind(RUN/name, summary["artifact_sha256"][name])
    check("coord_bound_to_smoke", summary["input_sha256"][str(COORD)] == COORD_SHA)
    bind(COORD, COORD_SHA)
    before, after = read_json("model_before.json"), read_json("model_after.json")
    check("model_fingerprints_and_BN_equal", before == after and before["BN_buffers"] == after["BN_buffers"]
          and summary["model_unchanged"] is True and summary["BN_buffers_unchanged"] is True)
    h = hashlib.sha256()
    for name, entry in sorted(before["entries"].items()):
        h.update(json.dumps([name,entry],sort_keys=True).encode())
    check("saved_state_digest_consistent", h.hexdigest() == before["sha256"])
    report["model_state_sha256"] = before["sha256"]
    report["model_state_entries"] = len(before["entries"])
    report["BN_modules"] = before["BN_modules"]
    raw = np.load(COORD, allow_pickle=False)
    check("raw_coord_schema", raw.shape == (N,3) and raw.dtype == np.float32 and np.isfinite(raw).all())
    with np.load(RUN/"features.npz",allow_pickle=False) as f:
        check("exact_feature_schema", set(f.files) == FIELDS and len(f.files) == len(FIELDS))
        inv, ids, rep, grid = (f[k] for k in ("inverse","point_id","representative_point_id","grid_coord"))
        pools = [f["pooling_inverse_"+str(i)] for i in range(4)]
        feat = f["grid_feat"]
    check("grid_features_shape_finite", feat.shape == (M,1088) and feat.dtype == np.float32
          and all(np.isfinite(feat[start:start+8192]).all() for start in range(0,M,8192)))
    del feat
    check("original_ids_exact", ids.shape == (N,) and ids.dtype.kind in "iu" and np.array_equal(ids,np.arange(N)))
    check("grid_inverse_range", inv.shape == (N,) and inv.dtype.kind in "iu" and np.all((inv>=0)&(inv<M)))
    check("representative_identity", rep.shape == (M,) and rep.dtype.kind in "iu" and np.all((rep>=0)&(rep<N))
          and len(np.unique(rep)) == M and np.array_equal(inv[rep],np.arange(M)))
    count = np.bincount(inv,minlength=M)
    check("every_grid_cell_and_original_row_covered", np.all(count>0) and int(count.sum())==N)
    shifted = raw.copy(); lo,hi = shifted.min(0),shifted.max(0)
    shifted -= [(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]
    expected = np.floor(shifted/np.array(.02)).astype(np.int64); expected -= expected.min(0)
    check("raw_grid_exact_every_row", grid.shape == (M,3) and grid.dtype.kind in "iu" and np.array_equal(grid[inv],expected))
    report["raw_grid_max_abs_error"] = int(np.max(np.abs(grid[inv]-expected)))
    report["mapping"] = {"original_points":N,"grid_points":M,"restored_feature_shape":[N,1088],
                         "all_original_rows_covered":True,"max_points_per_grid":int(count.max())}
    recorded = summary["mapping"]
    check("mapping_summary_matches", recorded["original_points"]==N and recorded["grid_points"]==M
          and recorded["original_rows_covered"]==N and recorded["empty_grid_cells"]==0
          and recorded["max_points_per_grid"]==int(count.max()) and summary["output_shape"]==[N,1088])
    expected_channels = ((512,384),(896,192),(1088,96),(1088,48))
    hierarchy = summary["hierarchy"]
    check("four_hierarchy_records", len(hierarchy)==4)
    for stage,(p,record,channels) in enumerate(zip(pools,hierarchy,expected_channels)):
        child,parent = record["child_points"],record["parent_points"]
        check("pooling_inverse_"+str(stage), p.shape==(parent,) and p.dtype.kind in "iu"
              and np.all((p>=0)&(p<child)) and np.all(np.bincount(p,minlength=child)>0)
              and (record["child_channels"],record["parent_channels"])==channels)
        check("hierarchy_chain_"+str(stage), (stage==0 or child==hierarchy[stage-1]["parent_points"])
              and (stage!=3 or parent==M))
        report["pooling"].append({"stage":stage,"parent_rows":parent,"child_rows":child,"all_children_covered":True})
    deepest = inv.copy()
    for p in reversed(pools):
        deepest = p[deepest]
    check("composed_raw_to_deepest_coverage", deepest.shape==(N,) and np.all((deepest>=0)&(deepest<hierarchy[0]["child_points"]))
          and len(np.unique(deepest))==hierarchy[0]["child_points"])
    for path,stamp in stamps.items():
        st=Path(path).stat();check("stable:"+Path(path).name,(st.st_size,st.st_mtime_ns)==stamp)
    report.update(status="passed", artifact_interface_accepted=True, can_reuse_this_completed_feature_cache=True,
                  further_extraction_not_started=True, smoke_elapsed_seconds=summary["elapsed_seconds"],
                  recorded_forward_seconds=summary["forward_seconds"],
                  limitation="Saved state fingerprints and traced row identities are verified; no model reload, forward or method-effect claim.")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args()
    output=Path(args.output)
    if output.parent.resolve()!=(ROOT/"runs/audits").resolve() or output.exists():
        raise SystemExit("Expected a new independent JSON under runs/audits")
    output.parent.mkdir(parents=True,exist_ok=True)
    report["script_sha256"]=sha(Path(__file__).resolve());rc=0
    try:
        verify()
    except Exception as error:
        report.update(status="budget_exhausted" if isinstance(error,TimeoutError) else "failed",
                      artifact_interface_accepted=False,error=type(error).__name__+": "+str(error));rc=1
    finally:
        signal.alarm(0)
        report["runtime"]={"elapsed_seconds":time.monotonic()-START,"wall_limit_seconds":30,
                           "cpu_affinity":sorted(os.sched_getaffinity(0)),"cpu_threads":4,"exit_code":rc}
        with output.open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
        print(json.dumps({"status":report["status"],"checks":len(report["checks"]),"seconds":report["runtime"]["elapsed_seconds"],
                          "error":report.get("error"),"output":str(output)},ensure_ascii=False))
    raise SystemExit(rc)
