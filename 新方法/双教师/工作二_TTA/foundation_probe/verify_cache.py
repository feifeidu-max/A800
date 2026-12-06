#!/usr/bin/env python3
"""Independent B1 artifact audit; no producer import, forward, query labels or GPU.

Rehash committed features/JSON and small source/root assets. Do NOT reread/hash
all 732 raw geometry files: verify their sealed before/after lists, and load
only the seven development coord.npy files needed for raw-grid verification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

START=time.monotonic()
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="4"
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True
if hasattr(os,"sched_getaffinity"):
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
def expire(_s,_f): raise TimeoutError("115-second independent audit deadline")
signal.signal(signal.SIGALRM,expire);signal.alarm(115)
import numpy as np

ROOT=Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107")
RUN=ROOT/"runs/features"
SELECTIVE=Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs")
BANK,DEV=SELECTIVE/"bank",SELECTIVE/"dev"
DATA=Path("/datasets/public/ScanNet200/train")
MANIFEST_SHA="5eabc501c4cd72f1fd38df0bb1ff5291db777306374ee11645212debab84689f"
BANK_SHA="ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
CONTROL_SHA="0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
DEV_SHA="329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
DEV_SCENES=("scene0392_00","scene0181_01","scene0276_00","scene0445_01","scene0336_01","scene0656_01","scene0617_00")
SOURCES={"cache_sonata.py":"49754ab88cdfc469b978619cb7bf448c49a9b2851a93175efe222c892e12d95f",
         "test_cache.py":"2d8fa5a9f3d73816179b625ac814cd23ca9646645276fa0d2829fb72b336fd48"}
HELPERS={"smoke_sonata.py":"dd714623e44d8bd37ff25c4704ad6eb03788b4ca1545aece166fd896ccae9b86",
         "test_smoke.py":"4f48295c51ff326a89dfd752c7af6f316cd0e1dccdf22289dfb37ce39dbbcb45"}
WEIGHT_SHA="c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
CONFIG_SHA="666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923"
SEED_RULE="first four SHA256 bytes, big endian, of UTF-8 20261106|train|scene_id"
REPORT={"status":"running","purpose":"B1_saved_feature_identity_and_mapping_only","checks":[],"file_sha256":{},
        "scene_records":{},"gpu_used":False,"producer_imported":False,"new_forward":False,
        "query_GT_read":False,"locked_val_scene_read":False,"method_success":False,"formal_eligible":False,
        "scope":"Rehash 244 feature/commit pairs, support aggregate, root/source JSON and code; inspect 732 geometry SHA records without reopening all geometry. Only seven dev coord.npy arrays are read. No query probabilities/targets or original support scene geometry reopened."}
STAMPS={}
def check(name,ok,detail=None):
    row={"name":name,"passed":bool(ok)}
    if detail is not None:row["detail"]=detail
    REPORT["checks"].append(row)
    if not ok:raise ValueError(name)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()
def bind(path,expected):
    path=Path(path);s=path.stat();actual=sha(path);t=path.stat()
    check("sha:"+str(path.relative_to(ROOT) if ROOT in path.parents else path),actual==expected and (s.st_size,s.st_mtime_ns)==(t.st_size,t.st_mtime_ns))
    REPORT["file_sha256"][str(path)]=actual;STAMPS[str(path)]=(t.st_size,t.st_mtime_ns)
def js(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def exact(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes(order="C")==b.tobytes(order="C")
def arrays(path,fields,exact_fields=True):
    with np.load(path,allow_pickle=False) as f:
        check("npz_schema:"+str(path),len(f.files)==len(set(f.files)) and (set(f.files)==set(fields) if exact_fields else set(fields)<=set(f.files)))
        return {k:f[k] for k in fields}
def seed(s):return int.from_bytes(hashlib.sha256(("20261106|train|"+s).encode()).digest()[:4],"big")
def finite_feat(a,shape):
    return a.shape==shape and a.dtype==np.float32 and all(np.isfinite(a[i:i+8192]).all() for i in range(0,len(a),8192))

def verify():
    bind(RUN/"manifest.json",MANIFEST_SHA);bind(RUN/"summary.json",MANIFEST_SHA)
    m=js(RUN/"manifest.json");run=js(RUN/"run.json");ident=m["identity"]
    check("completed_all244",m["completed"] is True and m["status"]=="completed" and m["scenes_total"]==m["scenes_completed"]==244
          and m["forward_count"]==244 and m["model_load_count"]==1 and m["support_points"]==7135 and m["support_scene_count"]==237
          and m["support_rows_all_written_once"] is True and run["status"]=="completed" and run["index"]==run["total"]==244)
    check("B1_only_permissions",m["B2_allowed"] is True and m["not_classification_result"] is True and not m["reused_smoke"]
          and all(m[k] is False for k in ("query_gt_loaded","formal_eligible","method_success","unlock_locked_validation")))
    actual_identity=hashlib.sha256(json.dumps(ident,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    check("identity_sha",m["identity_sha256"]==actual_identity)
    check("fixed_root_source_identity",ident["root_sha256"]==dict(bank_manifest=BANK_SHA,control_memory=CONTROL_SHA,dev_run=DEV_SHA)
          and ident["source_sha256"]==SOURCES and ident["helper_sha256"]==HELPERS and ident["weight_sha256"]==WEIGHT_SHA
          and ident["config_sha256"]==CONFIG_SHA and ident["seed_rule"]==m["seed_rule"]==SEED_RULE)
    bind(BANK/"manifest.json",BANK_SHA);bind(BANK/"control_memory.npz",CONTROL_SHA);bind(DEV/"run.json",DEV_SHA)
    bank,devrun=js(BANK/"manifest.json"),js(DEV/"run.json")
    check("root_records_complete",bank["status"]==devrun["status"]=="completed" and bank["control_memory_sha256"]==CONTROL_SHA
          and devrun["identity"]["partition"]=="development" and devrun["identity"]["split"]=="train"
          and [r["scene"] for r in devrun["identity"]["scenes"]]==list(DEV_SCENES))
    check("dev_identity_hash",hashlib.sha256(json.dumps(devrun["identity"],sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()==devrun["identity_sha256"])
    for name,digest in dict(SOURCES,**HELPERS).items():bind(ROOT/"code"/name,digest)
    check("official_runtime_source_count",len(ident["official_source_sha256"])==12)
    for rel,digest in ident["official_source_sha256"].items():
        path=(ROOT/"assets/source_18c09ff"/rel).resolve()
        check("official_path:"+rel,(ROOT/"assets/source_18c09ff").resolve() in path.parents and rel.startswith("sonata/") and rel.endswith(".py"))
        bind(path,digest)
    bind(ROOT/"assets/model_v2/config.json",CONFIG_SHA)
    # Weight identity was verified twice by B1; do not reread the 434MB checkpoint.
    check("recorded_weight_hash",m["input_sha256"][str(ROOT/"assets/model_v2/sonata.pth")]==WEIGHT_SHA)
    ids=("label","scene","point_id","coord")
    control=arrays(BANK/"control_memory.npz",ids,False)
    check("control_support_identity",control["label"].shape==control["scene"].shape==control["point_id"].shape==(7135,)
          and control["coord"].shape==(7135,3) and np.array_equal(np.unique(control["label"]),np.arange(57)))
    support_names=sorted(np.unique(control["scene"]).tolist())
    expected_names=support_names+list(DEV_SCENES)
    check("fixed237support7dev",len(support_names)==237 and set(support_names)==set(bank["memory_scenes"])
          and not set(support_names)&set(DEV_SCENES) and [r["scene"] for r in ident["scenes"]]==expected_names
          and set(m["commits"])==set(expected_names) and len(m["commits"])==244)
    for role,names in (("support",support_names),("dev",DEV_SCENES)):
        folder=RUN/role/"scenes"
        check("actual_committed_scene_directories:"+role,set(p.name for p in folder.iterdir())==set(names))
    allowed_artifacts={"support_sonata.npz","model_before.json","model_after.json","effective_config.json","runtime.json"}
    check("artifact_table",set(m["artifact_sha256"])==allowed_artifacts and m["support_sonata_sha256"]==m["artifact_sha256"]["support_sonata.npz"])
    for name,digest in m["artifact_sha256"].items():bind(RUN/name,digest)
    aggregate=arrays(RUN/"support_sonata.npz",("feat",)+ids)
    check("aggregate7135x1088finite",finite_feat(aggregate["feat"],(7135,1088)))
    for field in ids:check("aggregate_identity_exact:"+field,exact(aggregate[field],control[field]))
    before,after=js(RUN/"model_before.json"),js(RUN/"model_after.json")
    h=hashlib.sha256()
    for name,entry in sorted(before["entries"].items()):h.update(json.dumps([name,entry],sort_keys=True).encode())
    check("all_model_states_unchanged",before==after and h.hexdigest()==before["sha256"]==m["model_state_sha256_before"]==m["model_state_sha256_after"]
          and m["model_unchanged"] is True and m["BN_buffers_unchanged"] is True)
    REPORT["model"]={"sha256":before["sha256"],"state_entries":len(before["entries"]),"BN_modules":before["BN_modules"]}
    costs={r["scene"]:r for r in m["scene_costs"]}
    check("budget_records",set(costs)==set(expected_names) and len(m["scene_costs"])==244 and m["wall_seconds"]==3600
          and m["scene_seconds"]==90 and 0<m["elapsed_seconds"]<=3600 and all(0<r["scene_wall_seconds"]<=90 for r in costs.values()))
    assigned=np.zeros(7135,dtype=np.int64);geometry_paths=set();max_grid_error=0;dev_count=0
    bank_records={r["scene"]:r for r in bank["scene_records"]}
    for index,row in enumerate(ident["scenes"]):
        s,role,n=row["scene"],row["role"],row["raw_points"]
        check(s+":role_seed",role==("support" if s in bank_records else "dev") and row["seed"]==seed(s))
        entry=m["commits"][s];relative=role+"/scenes/"+s
        check(s+":commit_directory",entry["directory"]==relative)
        folder=RUN/relative;bind(folder/"commit.json",entry["commit_sha256"]);c=js(folder/"commit.json")
        check(s+":commit_identity",c["scene"]==s and c["role"]==role and c["status"]=="committed" and c["identity_sha256"]==actual_identity
              and c["seed"]==seed(s) and c["seed_rule"]==SEED_RULE and c["raw_points"]==n and c["bank_rows"]==row["bank_rows"]
              and c["source_sha256"]==SOURCES and c["helper_sha256"]==HELPERS and c["weight_sha256"]==WEIGHT_SHA
              and c["model_state_sha256"]==before["sha256"] and c["feature_sha256"]==entry["feature_sha256"])
        check(s+":frozen_forward_flags",c["forward_count"]==1 and c["eval"] is True and c["inference_mode"] is True
              and c["RNG_state_restored"] is True and c["query_gt_loaded"] is False and c["not_classification_result"] is True
              and c["raw_point_identity_checked"] is True)
        check(s+":geometry_record_equality",set(row["geometry_sha256"])=={"coord","color","normal"}
              and c["geometry_sha256_before"]==c["geometry_sha256_after"]==row["geometry_sha256"])
        for field,digest in row["geometry_sha256"].items():
            path=str(DATA/s/(field+".npy"));geometry_paths.add(path)
            check(s+":geometry_manifest:"+field,m["input_sha256"].get(path)==digest)
        check(s+":scene_cost",costs[s]["role"]==role and costs[s]["forward_seconds"]==c["forward_seconds"]
              and costs[s]["scene_wall_seconds"]>=c["extract_seconds"]>=c["forward_seconds"]>=0
              and costs[s]["peak_allocated_bytes"]==c["peak_allocated_bytes"] and costs[s]["peak_reserved_bytes"]==c["peak_reserved_bytes"])
        mapping=c["mapping"];mg=mapping["grid_points"]
        check(s+":recorded_mapping",mapping["original_points"]==mapping["original_rows_covered"]==n and mapping["empty_grid_cells"]==0
              and mapping["representative_inverse_identity"] is True and mapping["raw_grid_coordinates_exact"] is True)
        chain=c["hierarchy"];channels=((512,384),(896,192),(1088,96),(1088,48))
        check(s+":hierarchy_record",len(chain)==4 and all((r["child_channels"],r["parent_channels"])==channels[i]
              and (i==0 or r["child_points"]==chain[i-1]["parent_points"]) for i,r in enumerate(chain)) and chain[-1]["parent_points"]==mg)
        fp=folder/"features.npz";bind(fp,entry["feature_sha256"])
        if role=="support":
            fields=("feat","row_index")+ids;shard=arrays(fp,fields)
            indices=np.asarray(row["bank_rows"],dtype=np.int64)
            wanted=np.flatnonzero(control["scene"]==s)
            check(s+":support_rows",np.array_equal(indices,wanted) and np.array_equal(shard["row_index"],wanted)
                  and c["support_bank_coord_equal"] is True and c["query_binding"] is None and n==bank_records[s]["checks"]["raw_points"])
            check(s+":support_features",finite_feat(shard["feat"],(len(indices),1088)) and exact(shard["feat"],aggregate["feat"][indices]))
            for field in ids:check(s+":support_identity:"+field,exact(shard[field],control[field][indices]))
            assigned[indices]+=1
        else:
            fields=("grid_feat","inverse","point_id","representative_point_id","grid_coord");shard=arrays(fp,fields)
            dpath=DEV/"scenes"/s/"commit.json";bind(dpath,devrun["scene_commit_sha256"][s]);dc=js(dpath)
            check(s+":dev_source_binding",c["query_binding"]["commit_sha256"]==devrun["scene_commit_sha256"][s]
                  and c["query_binding"]["query_sha256"]==dc["files"]["query.npz"] and dc["identity_sha256"]==devrun["identity_sha256"]
                  and dc["n_points"]==n and c["support_bank_coord_equal"] is None and row["bank_rows"]==[])
            for field,digest in row["geometry_sha256"].items():check(s+":dev_geometry_binding:"+field,devrun["identity"]["query_input_sha256"][str(DATA/s/(field+".npy"))]==digest)
            bind(DATA/s/"coord.npy",row["geometry_sha256"]["coord"]);raw=np.load(DATA/s/"coord.npy",allow_pickle=False)
            inv,rep,grid=shard["inverse"],shard["representative_point_id"],shard["grid_coord"]
            check(s+":dev1088finite",finite_feat(shard["grid_feat"],(mg,1088)))
            check(s+":dev_inverse",inv.shape==(n,) and inv.dtype.kind in "iu" and np.all((inv>=0)&(inv<mg))
                  and rep.shape==(mg,) and rep.dtype.kind in "iu" and np.all((rep>=0)&(rep<n)) and len(np.unique(rep))==mg
                  and np.array_equal(inv[rep],np.arange(mg)) and np.all(np.bincount(inv,minlength=mg)>0)
                  and np.array_equal(shard["point_id"],np.arange(n)))
            check(s+":raw_coord_schema",raw.shape==(n,3) and raw.dtype==np.float32 and np.isfinite(raw).all())
            shifted=raw.copy();lo,hi=shifted.min(0),shifted.max(0)
            shifted-=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]
            expected=np.floor(shifted/np.array(.02)).astype(np.int64);expected-=expected.min(0)
            check(s+":raw_grid_exact",grid.shape==(mg,3) and grid.dtype.kind in "iu" and np.array_equal(grid[inv],expected))
            max_grid_error=max(max_grid_error,int(np.max(np.abs(grid[inv]-expected))))
            check(s+":grid_point_counts",mapping["max_points_per_grid"]==int(np.bincount(inv,minlength=mg).max()))
            del raw,shifted,expected;dev_count+=1
        check(s+":saved_shapes",c["array_shapes"]=={k:list(v.shape) for k,v in shard.items()})
        REPORT["scene_records"][s]={"role":role,"seed":row["seed"],"raw_points":n,"grid_points":mg,"support_rows":len(row["bank_rows"]),
                                    "feature_sha256":entry["feature_sha256"],"commit_sha256":entry["commit_sha256"],"passed":True}
        del shard
        if (index+1)%50==0 or role=="dev":print("[verify B1]",index+1,"/244",s,flush=True)
    check("support_all7135_once",np.all(assigned==1))
    check("geometry732_records_complete",len(geometry_paths)==732 and geometry_paths<=set(m["input_sha256"]))
    expected_input_paths=set(geometry_paths)|{str(BANK/"manifest.json"),str(BANK/"control_memory.npz"),str(DEV/"run.json"),
          str(ROOT/"assets/model_v2/sonata.pth"),str(ROOT/"assets/model_v2/config.json")}
    expected_input_paths|={str(ROOT/"code"/k) for k in dict(SOURCES,**HELPERS)}
    expected_input_paths|={str(ROOT/"assets/source_18c09ff"/k) for k in ident["official_source_sha256"]}
    expected_input_paths|={str(DEV/"scenes"/s/"commit.json") for s in DEV_SCENES}
    check("exact_input_path_whitelist760",set(m["input_sha256"])==expected_input_paths and len(expected_input_paths)==760)
    for path,digest in REPORT["file_sha256"].items():
        if path in m["input_sha256"]:check("current_input_SHA:"+path,digest==m["input_sha256"][path])
    check("cost_aggregation",abs(m["total_forward_seconds"]-sum(r["forward_seconds"] for r in costs.values()))<1e-8
          and m["peak_allocated_bytes"]==max(r["peak_allocated_bytes"] for r in costs.values())
          and m["peak_reserved_bytes"]==max(r["peak_reserved_bytes"] for r in costs.values()))
    for path,stamp in STAMPS.items():
        st=Path(path).stat()
        if (st.st_size,st.st_mtime_ns)!=stamp:raise ValueError("artifact changed during audit: "+path)
    check("all_processed_artifacts_stable",True)
    REPORT.update(status="passed",cache_artifacts_accepted=True,support_identity_rows=7135,support_shards_verified=237,dev_scenes_verified=dev_count,
                  scene_commits_verified=244,raw_dev_grid_max_abs_error=max_grid_error,geometry_SHA_records_verified=732,
                  geometry_files_rehashed=7,geometry_file_fields_read=["coord"],input_path_records_verified=760,
                  B1_elapsed_seconds=m["elapsed_seconds"],max_scene_wall_seconds=max(r["scene_wall_seconds"] for r in costs.values()),
                  single_model_load_count=m["model_load_count"],forward_count=m["forward_count"],
                  further_stage_started=False,limitation="Supports reuse of B1 artifacts only. No independent rerun of encoder, no method effect, no reread of 725 remaining raw geometry files or checkpoint tensor.")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True);args=parser.parse_args();output=Path(args.output)
    if output.parent.resolve()!=(ROOT/"runs/audits").resolve() or output.exists():raise SystemExit("Expected new runs/audits JSON")
    output.parent.mkdir(parents=True,exist_ok=True);REPORT["script_sha256"]=sha(Path(__file__).resolve());rc=0
    try:verify()
    except Exception as error:
        REPORT.update(status="budget_exhausted" if isinstance(error,TimeoutError) else "failed",cache_artifacts_accepted=False,error=type(error).__name__+": "+str(error));rc=1
    finally:
        signal.alarm(0);REPORT["runtime"]={"elapsed_seconds":time.monotonic()-START,"wall_limit_seconds":120,"cpu_threads":4,
                                          "cpu_affinity":sorted(os.sched_getaffinity(0)),"exit_code":rc}
        with output.open("x",encoding="utf-8") as f:json.dump(REPORT,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
        print(json.dumps({"status":REPORT["status"],"checks":len(REPORT["checks"]),"seconds":REPORT["runtime"]["elapsed_seconds"],"error":REPORT.get("error"),"output":str(output)},ensure_ascii=False))
    raise SystemExit(rc)
