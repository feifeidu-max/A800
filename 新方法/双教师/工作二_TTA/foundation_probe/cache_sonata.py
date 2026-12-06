#!/usr/bin/env python3
"""B1 only: fixed Sonata features, one GPU7 model, no query labels or classifier.
No resume/overwrite: failed attempts and successful scene commits are retained.
"""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
sys.dont_write_bytecode = True
import numpy as np

HELPER_SHA = {"smoke_sonata.py": "dd714623e44d8bd37ff25c4704ad6eb03788b4ca1545aece166fd896ccae9b86",
              "test_smoke.py": "4f48295c51ff326a89dfd752c7af6f316cd0e1dccdf22289dfb37ce39dbbcb45"}
BANK_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
CONTROL_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
DEV_SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
SUPPORT_POINTS, SUPPORT_SCENES, SCENE_SECONDS = 7135, 237, 90.
GEOMETRY = ("coord", "color", "normal")
SEED_RULE = "first four SHA256 bytes, big endian, of UTF-8 20261106|train|scene_id"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def load_helpers():
    root = Path(__file__).resolve().parent
    for name, expected in HELPER_SHA.items():
        require(sha(root/name) == expected, "frozen helper SHA mismatch: "+name)
    spec = importlib.util.spec_from_file_location("_frozen_sonata_smoke", root/"smoke_sonata.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


h = load_helpers()  # Frozen helper imports NumPy only; no torch/official/GPU.


def scene_seed(scene):
    return int.from_bytes(hashlib.sha256(("20261106|train|"+scene).encode()).digest()[:4], "big")


def npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate NPZ field")
        return {k:f[k] for k in (f.files if keys is None else keys)}


def save_npz(path, arrays):
    with Path(path).open("xb") as f:
        np.savez(f, **arrays)
    return sha(path)


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, wall_seconds, clock=time.monotonic):
        self.clock, self.started, self.wall = clock, clock(), wall_seconds
        self.scene_started = None; self.scene = None; self.lock = threading.RLock()

    def check(self):
        with self.lock:
            now = self.clock()
            if now-self.started >= self.wall:
                raise BudgetExceeded("whole B1 budget exhausted; no B2 from partial cache")
            if self.scene_started is not None and now-self.scene_started >= SCENE_SECONDS:
                raise BudgetExceeded("scene budget exhausted: "+str(self.scene)+"; whole cache incomplete")

    def begin(self, scene):
        with self.lock:
            self.check(); self.scene, self.scene_started = scene, self.clock()

    def finish(self):
        with self.lock:
            self.check(); self.scene, self.scene_started = None, None


@contextmanager
def fixed_rng(torch, value):
    py, numpy = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            random.seed(value); np.random.seed(value)
            torch.manual_seed(value); torch.cuda.manual_seed_all(value)
            yield
    finally:
        random.setstate(py); np.random.set_state(numpy)


class Encoder:
    """One model per process. Labels never enter this class."""
    def __init__(self, source, weight, config):
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "only GPU7 authorized")
        import torch
        from importlib import metadata
        self.torch = torch
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible GPU required")
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        info = subprocess.run(["nvidia-smi", "--id=7", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                              check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10).stdout.strip().split(",")
        require(len(info) == 3 and info[0].strip() == "7", "GPU identity mismatch")
        versions = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__)
        for name in ("flash-attn", "spconv-cu118", "torch-scatter", "timm", "huggingface-hub"):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = "not_found"
        self.runtime = dict(versions=versions, gpu_uuid=info[1].strip(), gpu_name=info[2].strip(), physical_gpu=7, device="cuda:0", cpu_threads=4)
        require("sonata" not in sys.modules, "official module already imported")
        spec = importlib.util.spec_from_file_location("sonata", source/"sonata/__init__.py", submodule_search_locations=[str(source/"sonata")])
        self.sonata = importlib.util.module_from_spec(spec); sys.modules["sonata"] = self.sonata; spec.loader.exec_module(self.sonata)
        for name, module in list(sys.modules.items()):
            if name == "sonata" or name.startswith("sonata."):
                path = Path(module.__file__).resolve()
                require(source in path.parents and path.relative_to(source).as_posix() in h.SOURCE_SHA, "official import escaped reviewed source")
        with fixed_rng(torch, 20261106):
            checkpoint = h.safe_checkpoint(torch, weight, config)
            self.effective = h.config_contract(checkpoint["config"], config)
            model = self.sonata.model.PointTransformerV3(**checkpoint["config"])
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.requires_grad_(False); model.eval(); self.model = model.to("cuda:0")
        self.transform_config = copy.deepcopy(self.sonata.transform.default().cfg)
        require(self.transform_config[-1]["feat_keys"] == ("coord", "color", "normal"), "official feature contract")
        self.transform_config[-1]["keys"] = tuple(self.transform_config[-1]["keys"])+( "point_id", )
        self.before = self.fingerprint()

    def fingerprint(self):
        require(not any(m.training for m in self.model.modules()) and not any(p.requires_grad for p in self.model.parameters()), "model not frozen/eval")
        return h.model_fingerprint(self.model)

    def extract(self, raw, value, selected_ids=None):
        torch = self.torch; n = len(raw["coord"])
        h.check_geometry(raw, n)
        started=time.monotonic(); torch.cuda.reset_peak_memory_stats(0)
        with fixed_rng(torch, value):
            data = {k:raw[k].astype(np.float32, copy=True) for k in GEOMETRY}
            data["point_id"] = np.arange(n, dtype=np.int64)
            data["index_valid_keys"] = ["coord", "color", "normal", "point_id"]
            point = self.sonata.transform.Compose(self.transform_config)(data)
        inverse = point["inverse"].numpy().copy(); representative = point["point_id"].numpy().copy(); grid = point["grid_coord"].numpy().copy()
        mapping = h.check_inverse(raw["coord"], representative, grid, inverse)
        require(tuple(point["feat"].shape) == (len(representative), 9), "invalid 9D input")
        point = {k:v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k,v in point.items()}
        with fixed_rng(torch, value), torch.inference_mode():
            before=time.monotonic(); point=self.model(point); torch.cuda.synchronize(0); forward=time.monotonic()-before
            hierarchy=[]
            for stage in range(4):
                require("pooling_parent" in point and "pooling_inverse" in point, "missing traced pooling")
                parent=point.pop("pooling_parent"); inv=point.pop("pooling_inverse")
                h.check_hierarchy_channels(stage, int(point.feat.shape[1]), int(parent.feat.shape[1]))
                require(inv.numel() == parent.feat.shape[0] and int(inv.min()) >= 0 and int(inv.max()) < point.feat.shape[0], "invalid pooling inverse")
                hierarchy.append(dict(parent_points=int(parent.feat.shape[0]), child_points=int(point.feat.shape[0]),
                                      parent_channels=int(parent.feat.shape[1]), child_channels=int(point.feat.shape[1])))
                parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1) if stage < 2 else point.feat[inv]
                point=parent
            require("pooling_parent" not in point and tuple(point.feat.shape) == (len(representative),1088) and bool(torch.isfinite(point.feat).all()), "invalid full grid features")
            require(np.array_equal(point.inverse.cpu().numpy(),inverse) and np.array_equal(point.point_id.cpu().numpy(),representative), "point mapping changed")
            if selected_ids is None:
                arrays=dict(grid_feat=point.feat.float().cpu().numpy().copy(), inverse=inverse, point_id=np.arange(n),
                            representative_point_id=representative, grid_coord=grid)
            else:
                index=torch.from_numpy(inverse[selected_ids].astype(np.int64)).to("cuda:0")
                arrays=dict(feat=point.feat[index].float().cpu().numpy().copy())
        return arrays, dict(mapping=mapping, hierarchy=hierarchy, raw_points=n, seed=value, forward_seconds=forward,
            extract_seconds=time.monotonic()-started, forward_count=1, peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(0), eval=True, inference_mode=True, RNG_state_restored=True)


def plan_inputs(bank, dev, data, bind):
    bind(h.under(bank,"manifest.json"),BANK_SHA); bind(h.under(bank,"control_memory.npz"),CONTROL_SHA); bind(h.under(dev,"run.json"),DEV_SHA)
    manifest=h.read_json(bank/"manifest.json"); run=h.read_json(dev/"run.json")
    require(manifest["status"] == run["status"] == "completed" and manifest["control_memory_sha256"] == CONTROL_SHA and manifest["control_nodes"] == SUPPORT_POINTS, "fixed bank status/budget")
    require(run["identity"]["partition"] == "development" and run["identity"]["split"] == "train" and tuple(r["scene"] for r in run["identity"]["scenes"]) == DEV_SCENES, "fixed seven train dev scenes")
    memory=npz(bank/"control_memory.npz", ("coord","label","scene","point_id"))
    labels, scans, ids, coord=(memory[k] for k in ("label","scene","point_id","coord"))
    require(labels.shape == scans.shape == ids.shape == (SUPPORT_POINTS,) and coord.shape == (SUPPORT_POINTS,3), "support identity shapes")
    require(labels.dtype.kind in "iu" and np.array_equal(np.unique(labels),np.arange(57)) and ids.dtype.kind in "iu" and np.all(ids>=0), "support class/ID range")
    require(np.isfinite(coord).all() and len(set(zip(scans.tolist(),ids.tolist()))) == SUPPORT_POINTS, "support unique points/coordinates")
    require(np.bincount(labels,minlength=57).tolist() == [manifest["class_unique_budgets"][str(c)] for c in range(57)], "class budgets changed")
    support_scenes=sorted(np.unique(scans).tolist())
    require(len(support_scenes) == SUPPORT_SCENES and set(support_scenes) == set(manifest["memory_scenes"]) and not set(support_scenes)&set(DEV_SCENES), "support/dev scene whitelist")
    records={r["scene"]:r for r in manifest["scene_records"]}; rows=[]
    require(set(records) == set(support_scenes), "support scene record whitelist")
    for scene in support_scenes+list(DEV_SCENES):
        require(scene.startswith("scene") and len(scene)==12 and scene[5:9].isdigit() and scene[9]=="_" and scene[10:].isdigit(), "invalid scan name")
        support=scene in records
        if support:
            count=records[scene]["checks"]["raw_points"]
            indices=np.flatnonzero(scans==scene)
            require(records[scene]["checks"]["point_id_is_raw_row"] is True and np.all(ids[indices]<count), "support raw point contract")
            query_binding=None
        else:
            path=h.under(dev,f"scenes/{scene}/commit.json"); bind(path,run["scene_commit_sha256"][scene]); commit=h.read_json(path)
            require(commit["status"]=="committed" and commit["scene"]==scene and commit["identity_sha256"]==run["identity_sha256"], "dev scene commit binding")
            count=commit["n_points"]; indices=np.empty(0,dtype=np.int64)
            query_binding=dict(commit_sha256=run["scene_commit_sha256"][scene],query_sha256=commit["files"]["query.npz"],
                               source_probability="existing frozen query cache, never copied/recomputed by B1")
        paths={key:str(h.under(data,f"train/{scene}/{key}.npy")) for key in GEOMETRY}
        expected={} if support else {key:run["identity"]["query_input_sha256"][paths[key]] for key in GEOMETRY}
        rows.append(dict(scene=scene,role="support" if support else "dev",raw_points=count,bank_rows=indices.tolist(),
                         paths=paths,expected_hashes=expected,query_binding=query_binding))
    return memory,rows


def support_payload(memory, indices, raw, extracted):
    ids=memory["point_id"][indices]
    require(np.array_equal(raw["coord"][ids],memory["coord"][indices]), "support bank/raw coord mismatch")
    feat=extracted["feat"]
    require(feat.shape==(len(indices),1088) and feat.dtype==np.float32 and np.isfinite(feat).all(), "invalid support features")
    return dict(feat=feat,row_index=indices,**{k:memory[k][indices] for k in ("label","scene","point_id","coord")})


def commit_scene(out, row, arrays, record):
    scene=row["scene"]; role=row["role"]
    staging=out/".partial"/scene; staging.mkdir(parents=True,exist_ok=False)
    digest=save_npz(staging/"features.npz",arrays)
    record.update(feature_sha256=digest,array_shapes={k:list(v.shape) for k,v in arrays.items()},status="committed")
    h.write_json(staging/"commit.json",record,exclusive=True)
    destination=out/role/"scenes"/scene
    destination.parent.mkdir(parents=True,exist_ok=True); require(not destination.exists(),"scene already committed")
    os.replace(staging,destination)
    return dict(directory=str(destination.relative_to(out)),feature_sha256=digest,commit_sha256=sha(destination/"commit.json"))


class ManifestStore:
    """Serialize every manifest read/write with the main status/watchdog RLock."""
    def __init__(self, out, lock):
        self.path, self.lock = Path(out)/"manifest.json", lock

    def read(self):
        with self.lock:
            return h.read_json(self.path) if self.path.exists() else {}

    def write(self, value, exclusive=False):
        with self.lock:
            h.write_json(self.path, value, exclusive=exclusive)


def execute(args,out,progress,budget,encoder_factory=Encoder,manifest_store=None):
    manifest_store = manifest_store if manifest_store is not None else ManifestStore(out, threading.RLock())
    bank,dev,data,source=(Path(v).resolve() for v in (args.bank_dir,args.dev_dir,args.data_root,args.source_dir))
    weight,config_path=Path(args.weight).resolve(),Path(args.config).resolve()
    inputs={}
    def bind(path,expected=None):
        budget.check(); key=str(Path(path).resolve()); digest=sha(path)
        require(expected is None or digest==expected,"input SHA mismatch: "+key)
        require(key not in inputs or inputs[key]==digest,"input changed: "+key)
        inputs[key]=digest; budget.check(); return digest
    progress("validate_fixed_roots_CPU",0)
    memory,rows=plan_inputs(bank,dev,data,bind)
    total=len(rows)
    require(total==SUPPORT_SCENES+len(DEV_SCENES),"scene count mismatch")
    require({p.relative_to(source).as_posix() for p in (source/"sonata").rglob("*.py")}==set(h.SOURCE_SHA) and not list((source/"sonata").rglob("*.pyc")),"official source whitelist")
    for rel,digest in h.SOURCE_SHA.items(): bind(h.under(source,rel),digest)
    require(weight.stat().st_size==h.WEIGHT_BYTES,"weight size mismatch")
    bind(weight,h.WEIGHT_SHA); bind(config_path,h.CONFIG_SHA)
    for name,digest in HELPER_SHA.items(): bind(Path(__file__).resolve().with_name(name),digest)
    code={name:bind(Path(__file__).resolve().with_name(name)) for name in ("cache_sonata.py","test_cache.py")}
    progress("freeze_all_geometry_SHA_before_array_reads_CPU",0)
    for i,row in enumerate(rows):
        progress("freeze_all_geometry_SHA_before_array_reads_CPU",0,scene=row["scene"],geometry_index=i,geometry_total=total)
        row["geometry_sha256"]={key:bind(row["paths"][key],row["expected_hashes"].get(key)) for key in GEOMETRY}
    identity=dict(root_sha256=dict(bank_manifest=BANK_SHA,control_memory=CONTROL_SHA,dev_run=DEV_SHA),
        source_sha256=code,helper_sha256=HELPER_SHA,official_source_sha256=h.SOURCE_SHA,weight_sha256=h.WEIGHT_SHA,config_sha256=h.CONFIG_SHA,
        seed_rule=SEED_RULE,scenes=[dict(scene=r["scene"],role=r["role"],raw_points=r["raw_points"],geometry_sha256=r["geometry_sha256"],bank_rows=r["bank_rows"],seed=scene_seed(r["scene"])) for r in rows])
    identity_sha=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    manifest=dict(status="running",completed=False,identity=identity,identity_sha256=identity_sha,input_sha256=dict(inputs),
        commits={},scenes_total=total,scenes_completed=0,support_points=SUPPORT_POINTS,support_scene_count=SUPPORT_SCENES,
        seed_rule=SEED_RULE,reused_smoke=False,query_gt_loaded=False,not_classification_result=True,formal_eligible=False,method_success=False,unlock_locked_validation=False,
        support_geometry_provenance="new B1 pre-read file SHA freeze; not claimed as historical support geometry hashes",
        dev_geometry_provenance="SHA matches frozen development run",resume_policy="none; preserve failed attempt and use separate explicitly authorized output",
        disclosures=["Independent Sonata encoder is an additional model resource.","Public SSL recipe includes unlabelled evaluation-scene exposure; no strictly unseen inductive claim."])
    manifest_store.write(manifest,exclusive=True)
    progress("load_one_frozen_encoder_GPU7",0)
    encoder=encoder_factory(source,weight,h.read_json(config_path)); budget.check()
    before=encoder.before
    h.write_json(out/"model_before.json",before,exclusive=True)
    h.write_json(out/"effective_config.json",encoder.effective,exclusive=True)
    h.write_json(out/"runtime.json",encoder.runtime,exclusive=True)
    manifest.update(runtime=encoder.runtime,model_state_sha256_before=before["sha256"],transform_config=encoder.transform_config)
    manifest_store.write(manifest)
    feat=np.empty((SUPPORT_POINTS,1088),dtype=np.float32); filled=np.zeros(SUPPORT_POINTS,dtype=bool)
    scene_records=[]
    for index,row in enumerate(rows):
        scene=row["scene"]; budget.begin(scene); started=time.monotonic()
        progress("extract_full_scene_GPU7",index,scene=scene)
        for key in GEOMETRY: bind(row["paths"][key],row["geometry_sha256"][key])
        raw={key:np.load(row["paths"][key],allow_pickle=False) for key in GEOMETRY}
        h.check_geometry(raw,row["raw_points"])
        indices=np.asarray(row["bank_rows"],dtype=np.int64)
        ids=memory["point_id"][indices] if row["role"]=="support" else None
        if ids is not None:
            require(np.array_equal(raw["coord"][ids],memory["coord"][indices]),"support bank/raw coord mismatch before forward")
        budget.check(); arrays,detail=encoder.extract(raw,scene_seed(scene),ids); budget.check()
        require(detail["seed"] == scene_seed(scene) and detail["raw_points"] == row["raw_points"], "encoder scene identity mismatch")
        if ids is not None:
            arrays=support_payload(memory,indices,raw,arrays)
            require(not filled[indices].any(),"support rows assigned twice")
            feat[indices]=arrays["feat"]; filled[indices]=True
        else:
            require(arrays["grid_feat"].ndim==2 and arrays["grid_feat"].shape[1]==1088 and arrays["grid_feat"].dtype==np.float32 and np.isfinite(arrays["grid_feat"]).all(),"invalid dev feature schema")
            h.check_inverse(raw["coord"],arrays["representative_point_id"],arrays["grid_coord"],arrays["inverse"])
            require(np.array_equal(arrays["point_id"],np.arange(row["raw_points"])),"dev point ID mismatch")
        after_geometry={key:bind(row["paths"][key],row["geometry_sha256"][key]) for key in GEOMETRY}
        record=dict(scene=scene,role=row["role"],identity_sha256=identity_sha,geometry_sha256_before=row["geometry_sha256"],
            geometry_sha256_after=after_geometry,query_binding=row["query_binding"],source_sha256=code,helper_sha256=HELPER_SHA,
            weight_sha256=h.WEIGHT_SHA,model_state_sha256=before["sha256"],seed_rule=SEED_RULE,raw_point_identity_checked=True,
            support_bank_coord_equal=True if ids is not None else None,bank_rows=row["bank_rows"],query_gt_loaded=False,not_classification_result=True,**detail)
        budget.check(); commit=commit_scene(out,row,arrays,record); budget.check()
        record["scene_wall_seconds"]=time.monotonic()-started
        # Wall time includes commit/hash; this is run metadata, not a rewritten scene commit.
        scene_records.append(dict(scene=scene,role=row["role"],scene_wall_seconds=record["scene_wall_seconds"],forward_seconds=detail["forward_seconds"],
                                  peak_allocated_bytes=detail["peak_allocated_bytes"],peak_reserved_bytes=detail["peak_reserved_bytes"]))
        manifest["commits"][scene]=commit; manifest["scenes_completed"]=index+1
        manifest_store.write(manifest); budget.finish()
        del arrays,raw
    require(filled.all() and len(manifest["commits"])==total and np.isfinite(feat).all(),"incomplete support rows or scenes; B2 forbidden")
    progress("assemble_support_and_verify_frozen_model_CPU",total)
    aggregate=dict(feat=feat,**memory)
    support_sha=save_npz(out/"support_sonata.npz",aggregate)
    after=encoder.fingerprint(); h.check_model_unchanged(before,after)
    h.write_json(out/"model_after.json",after,exclusive=True)
    progress("final_all_input_SHA_verification_CPU",total)
    for path,expected in list(inputs.items()): bind(path,expected)
    for scene,commit in manifest["commits"].items():
        folder=out/commit["directory"]
        require(sha(folder/"commit.json")==commit["commit_sha256"] and sha(folder/"features.npz")==commit["feature_sha256"],"committed scene changed")
        budget.check()
    artifacts={name:sha(out/name) for name in ("support_sonata.npz","model_before.json","model_after.json","effective_config.json","runtime.json")}
    manifest.update(status="completed",completed=True,scenes_completed=total,support_sonata_sha256=support_sha,artifact_sha256=artifacts,
        support_rows_all_written_once=True,model_state_sha256_after=after["sha256"],model_unchanged=True,BN_buffers_unchanged=True,
        scene_costs=scene_records,forward_count=total,model_load_count=1,total_forward_seconds=sum(r["forward_seconds"] for r in scene_records),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in scene_records),peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in scene_records),
        input_sha256=inputs)
    budget.check()
    return manifest


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir","weight","config","bank-dir","dev-dir","data-root","out-dir"):
        ap.add_argument("--"+name,required=True)
    ap.add_argument("--wall-seconds",type=float,default=3600.)
    args=ap.parse_args(argv)
    require(np.isfinite(args.wall_seconds) and 0<args.wall_seconds<=3600,"wall budget must be in (0,3600]")
    out=Path(args.out_dir).resolve()
    for raw in (args.source_dir,args.bank_dir,args.dev_dir,args.data_root,str(Path(args.weight).parent),str(Path(args.config).parent)):
        root=Path(raw).resolve(); require(out!=root and root not in out.parents and out not in root.parents,"OUT must be isolated from inputs")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; preserve attempt, no overwrite/resume")
    budget=Budget(args.wall_seconds); lock=threading.RLock(); done=threading.Event()
    manifest_store=ManifestStore(out,lock)
    state=dict(status="running",phase="start_CPU",index=0,total=SUPPORT_SCENES+len(DEV_SCENES),device="cuda:0",physical_gpu=7,cpu_threads=4,
        pid=os.getpid(),wall_seconds=args.wall_seconds,scene_seconds=SCENE_SECONDS,completed=False,query_gt_loaded=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
    def progress(phase,index,**extra):
        with lock:
            state.update(phase=phase,index=index,elapsed_seconds=time.monotonic()-budget.started,**extra)
            h.write_json(out/"run.json",state); h.write_json(out/"progress.json",state)
            print("[CACHE]",phase,index,"/",state["total"],extra.get("scene",""),state["status"],flush=True)
    def fail(status,error):
        with lock:
            if state["status"]!="running": return
            progress(state["phase"],state["index"],status=status,error=error,completed=False,B2_allowed=False)
            manifest=manifest_store.read()
            manifest.update(status=status,completed=False,error=error,B2_allowed=False,method_success=False,formal_eligible=False,unlock_locked_validation=False)
            manifest_store.write(manifest)
            if not (out/"summary.json").exists(): h.write_json(out/"summary.json",dict(state),exclusive=True)
    def watchdog():
        while not done.wait(.1):
            try: budget.check()
            except BudgetExceeded as error:
                with lock:
                    if state["status"] != "running": return
                    try:
                        fail("budget_exhausted",str(error))
                    finally:
                        os._exit(2)
    progress("start_CPU",0); monitor=threading.Thread(target=watchdog,daemon=True); monitor.start()
    try:
        result=execute(args,out,progress,budget,manifest_store=manifest_store)
        with lock:
            budget.check(); result.update(wall_seconds=args.wall_seconds,scene_seconds=SCENE_SECONDS,elapsed_seconds=time.monotonic()-budget.started,B2_allowed=True)
            manifest_store.write(result)
            h.write_json(out/"summary.json",result,exclusive=True)
            progress("finished_cache",state["total"],status="completed",completed=True,B2_allowed=True)
        return 0
    except BudgetExceeded as error:
        fail("budget_exhausted",str(error)); return 2
    except Exception as error:
        fail("failed",type(error).__name__+": "+str(error)); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__=="__main__":
    sys.exit(main())
