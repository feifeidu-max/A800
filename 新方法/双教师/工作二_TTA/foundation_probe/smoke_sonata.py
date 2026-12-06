#!/usr/bin/env python3
"""One full-scene Sonata interface smoke: GPU7, 180s, no labels or classifier.
Third-party code is imported only inside execute(), after static-source SHA checks.
"""
import argparse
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
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True
import numpy as np

SCENE, N_POINTS = "scene0392_00", 237895
SCENE_PATH = Path("/datasets/public/ScanNet200/train/scene0392_00")
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
WEIGHT_SHA = "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
WEIGHT_BYTES = 434008287
CONFIG_SHA = "666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923"
PUBLIC_ONLY_CONFIG = dict(dec_channels=[96, 96, 192, 384], dec_depths=[3, 3, 3, 3],
                          dec_num_head=[6, 6, 12, 32], dec_patch_size=[1024]*5,
                          freeze_encoder=False, layer_scale=None)
ENCODER_DEFAULTS = dict(freeze_encoder=False, layer_scale=None)
UNUSED_DECODER_DEFAULTS = dict(dec_channels=[96, 96, 192, 384], dec_depths=[3, 3, 3, 3],
                               dec_num_head=[6, 6, 12, 32], dec_patch_size=[1024]*4)
COMMIT = "18c09ff8d713494f78a8213792262b910977a65d"
REVISION = "df99897472c09f91ba9288da0a034aacffc0b010"
INPUT_SHA = {
    "coord": "ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
    "color": "d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50",
    "normal": "3d3a534efec374fef240862f6058deaf0b69031defb558b1d8a84323c71485bd",
}
SOURCE_SHA = {
    "sonata/__init__.py": "22638c884da43277f461e0bbd8ee30f462b5a114288bda3fc48eaaa45b580bab",
    "sonata/data.py": "b33cda801c7076c9120c7dccb4813c846909400726dd0a51a43a40c0d7fb5188",
    "sonata/model.py": "227ff72c2131fc35d351ec9e9021be1ebaeb0b90bffc8db9936ceb03e49a2f8c",
    "sonata/module.py": "bb9f455509b233eac2b798df0d8efeefa64124628f493ec15dfa92aecabf3cff",
    "sonata/registry.py": "4da4d76fc60eec722ef268077cf0f77ddb6f61fe63e0162bf24db8363ca1feec",
    "sonata/serialization/__init__.py": "e6461b37ccb5dcb24725943271259c4f74dac89d27b22becb97e48ce04c8a9b1",
    "sonata/serialization/default.py": "27a5b667b969256f37f9457e432fd0f7f396974ba26ef395719cfcdb6e0fef31",
    "sonata/serialization/hilbert.py": "da92628b80c4a396bd4027ee6f77e4a411037913bca05e5809fd2b0cba890355",
    "sonata/serialization/z_order.py": "a6cfc1db67eda5c653033664df84a789ca639df1a1f4836b20c09ae006fc2379",
    "sonata/structure.py": "61e696a46833292d7816d30a7f633d2728dceb5a037e0fb0bb7191a9111f6812",
    "sonata/transform.py": "cf799a0c2d4d835ee722ef6300b5c1ffc401b12a129bed783c081a6cce23c615",
    "sonata/utils.py": "373fb39316bc12f55c002d77ce6b4e1a48b049f47c1baac82f61ada20327be59",
}
SEED = int.from_bytes(hashlib.sha256(("20261107|"+SCENE+"|sonata_smoke").encode()).digest()[:4], "big")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, exclusive=False):
    path = Path(path); text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)
    else:
        tmp = path.with_suffix(".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)


def under(root, relative):
    root = Path(root).resolve(); path = (root/relative).resolve()
    require(root in path.parents, "input escapes declared root")
    return path


def check_geometry(data, n):
    require(set(data) == {"coord", "color", "normal"}, "geometry-only field whitelist")
    for key, value in data.items():
        require(value.shape == (n, 3) and value.dtype.kind in "fiu" and np.isfinite(value).all(), "invalid geometry: "+key)
    require(n > 0 and np.all((data["color"] >= 0) & (data["color"] <= 255)), "color must be original RGB [0,255], no clipping")


def check_inverse(raw_coord, representative_ids, grid_coord, inverse):
    n, m = len(raw_coord), len(representative_ids)
    require(representative_ids.dtype.kind in "iu" and representative_ids.shape == (m,) and m > 0, "representative ID type/shape")
    require(np.all((representative_ids >= 0) & (representative_ids < n)) and len(np.unique(representative_ids)) == m, "representative IDs not unique/in range")
    require(inverse.shape == (n,) and inverse.dtype.kind in "iu" and np.all((inverse >= 0) & (inverse < m)), "original grid inverse missing/out of range")
    require(np.array_equal(inverse[representative_ids], np.arange(m)), "representative ID/inverse disagreement")
    count = np.bincount(inverse.astype(np.int64), minlength=m)
    require(np.all(count > 0), "uncovered grid representative")
    shifted = raw_coord.astype(np.float32, copy=True)
    lo, hi = shifted.min(0), shifted.max(0)
    shifted -= [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]]
    expected = np.floor(shifted/np.array(.02)).astype(np.int64)
    expected -= expected.min(0)
    require(grid_coord.shape == (m, 3) and np.array_equal(grid_coord[inverse], expected), "raw-grid identity mismatch or FNV voxel collision")
    return dict(original_points=n, grid_points=m, original_rows_covered=n, empty_grid_cells=0,
                representative_inverse_identity=True, raw_grid_coordinates_exact=True,
                max_points_per_grid=int(count.max()), grid_inverse_semantics="one grid representative feature per original input row")


def check_hierarchy_channels(stage, child_channels, parent_channels):
    expected = ((512, 384), (896, 192), (1088, 96), (1088, 48))
    require(0 <= stage < 4 and (child_channels, parent_channels) == expected[stage], "encoder hierarchy channel mismatch")


def check_model_unchanged(before, after):
    require(before == after, "model parameters/buffers/BN state changed during inference")


def normalize_config(value):
    if type(value) is dict:
        require(all(type(k) is str for k in value), "config differs: keys must be strings")
        return {k: normalize_config(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return [normalize_config(v) for v in value]
    require(type(value) in (str, bool, int, float, type(None)), "config differs: unsupported value type")
    return value


def same_typed(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(same_typed(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(same_typed(a, b) for a, b in zip(left, right))
    return left == right


def config_contract(checkpoint_config, public_config):
    require(type(checkpoint_config) is dict and type(public_config) is dict, "config differs: expected dictionaries")
    actual, expected = normalize_config(checkpoint_config), normalize_config(public_config)
    require(not (set(actual)-set(expected)), "config differs: checkpoint-only keys forbidden")
    require(set(expected)-set(actual) == set(PUBLIC_ONLY_CONFIG), "config differs: exact six public-only keys required")
    require(same_typed({k: expected[k] for k in PUBLIC_ONLY_CONFIG}, PUBLIC_ONLY_CONFIG), "config differs: public-only values/types changed")
    require(actual.get("enc_mode") is True and expected.get("enc_mode") is True, "config differs: encoder-only mode required")
    require(all(same_typed(actual[k], expected[k]) for k in actual), "config differs: shared value/type changed")
    effective = copy.deepcopy(actual); effective.update(ENCODER_DEFAULTS)
    return dict(public_config_sha256=CONFIG_SHA, checkpoint_config_json_normalized=actual,
                constructor_uses_checkpoint_config_unmodified=True, normalization="tuple/list only; all scalar types and values exact",
                checkpoint_only_keys=[], public_only_keys=sorted(PUBLIC_ONLY_CONFIG),
                effective_encoder_config=effective, applied_constructor_defaults=dict(ENCODER_DEFAULTS),
                unused_decoder=dict(reason="enc_mode is True; decoder is not constructed",
                    public_values={k: expected[k] for k in UNUSED_DECODER_DEFAULTS},
                    constructor_defaults=copy.deepcopy(UNUSED_DECODER_DEFAULTS),
                    dec_patch_size_note="public length 5 versus constructor default length 4; both unused in encoder-only mode"))


def safe_checkpoint(torch, path, config):
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    require(type(ckpt) is dict and "config" in ckpt and "state_dict" in ckpt, "checkpoint lacks config/state_dict")
    config_contract(ckpt["config"], config)
    require(isinstance(ckpt["state_dict"], dict) and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in ckpt["state_dict"].items()), "checkpoint state must contain only named tensors")
    return ckpt


def model_fingerprint(model):
    h = hashlib.sha256(); entries = {}; bn = {}; bn_modules = []
    for name, module in model.named_modules():
        if "BatchNorm" in type(module).__name__:
            bn_modules.append(name)
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        raw = tensor.reshape(-1).view(__import__("torch").uint8).numpy()
        item = hashlib.sha256(raw.tobytes()).hexdigest()
        entry = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=item)
        entries[name] = entry
        h.update(json.dumps([name, entry], sort_keys=True).encode())
        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            bn[name] = entry
    return dict(sha256=h.hexdigest(), entries=entries, BN_modules=bn_modules, BN_buffers=bn,
                parameter_count=sum(v.numel() for v in model.parameters()), buffer_count=sum(v.numel() for v in model.buffers()))


def set_rng(torch):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def execute(args, out, progress):
    source = Path(args.source_dir).resolve(); weight = Path(args.weight).resolve(); config_path = Path(args.config).resolve()
    dev = Path(args.dev_dir).resolve(); scene_dir = Path(args.scene_dir).resolve()
    require(scene_dir == SCENE_PATH.resolve(), "only fixed complete scene0392_00 path is allowed")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "only physical GPU7 is authorized")
    inputs, stamps = {}, {}
    def bind(path, expected=None):
        path = Path(path).resolve(); st = path.stat(); value = sha(path)
        require(expected is None or value == expected, "SHA mismatch: "+str(path))
        inputs[str(path)] = value; stamps[str(path)] = (st.st_size, st.st_mtime_ns)
        require(stamps[str(path)] == (path.stat().st_size, path.stat().st_mtime_ns), "input changed during hash")
        return value
    progress("verify_code_weight_geometry_CPU", 0)
    require({p.relative_to(source).as_posix() for p in (source/"sonata").rglob("*.py")} == set(SOURCE_SHA), "unreviewed/missing Sonata Python source")
    require(not list((source/"sonata").rglob("*.pyc")), "cached bytecode not allowed in official source")
    for rel, digest in SOURCE_SHA.items():
        bind(under(source, rel), digest)
    bind(config_path, CONFIG_SHA)
    require(weight.stat().st_size == WEIGHT_BYTES, "official checkpoint byte count mismatch")
    bind(weight, WEIGHT_SHA)
    dev_run_path = under(dev, "run.json"); bind(dev_run_path, DEV_SHA); dev_run = read_json(dev_run_path)
    config = read_json(config_path)
    require(config["in_channels"] == 9 and config["enc_mode"] is True and config["enable_flash"] is True and config["enc_channels"] == [48, 96, 192, 384, 512], "fixed base encoder config mismatch")
    require(dev_run["status"] == "completed" and dev_run["identity"]["split"] == "train" and dev_run["identity"]["partition"] == "development" and SCENE in [r["scene"] for r in dev_run["identity"]["scenes"]], "fixed train/dev metadata mismatch")
    raw = {}
    for name, expected in INPUT_SHA.items():
        path = under(scene_dir, name+".npy")
        require(dev_run["identity"]["query_input_sha256"][str(path)] == expected, "geometry not bound to frozen development")
        bind(path, expected); raw[name] = np.load(path, allow_pickle=False)
    check_geometry(raw, N_POINTS)
    runner_sha = {p.name:bind(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_smoke.py").resolve())}
    record = dict(source_commit=COMMIT, hf_revision=REVISION, input_sha256=inputs, runner_sha256=runner_sha, scene=SCENE,
        seed=SEED, config=config, checkpoint_load=dict(weights_only=True, map_location="cpu", strict=True, automatic_download=False),
        query_gt_loaded=False, forward_count=0, method_success=False, formal_eligible=False, unlock_locked_validation=False,
        source_model="facebook/sonata base independent pretrained encoder; not the HOP3D source backbone", not_classification_result=True,
        feature_semantics="192+384+512 encoder hierarchy; native feature space, no classifier or L2 normalization", status="validated")
    write_json(out/"input_manifest.json", record, exclusive=True)
    progress("import_verified_dependencies_and_official_package_CPU", 0)
    import torch
    from importlib import metadata
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible CUDA GPU required")
    torch.cuda.set_device(0)
    nvidia = subprocess.run(["nvidia-smi", "--id=7", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, text=True).stdout.strip()
    pieces = [s.strip() for s in nvidia.split(",")]
    require(len(pieces) == 4 and pieces[0] == "7" and pieces[1].startswith("GPU-"), "GPU7 identity query mismatch")
    record["gpu"] = dict(physical_index=7, visible_device="cuda:0", uuid=pieces[1], name=pieces[2], memory_total_mib=int(pieces[3]))
    versions = {"python":sys.version, "torch":torch.__version__, "cuda":torch.version.cuda, "numpy":np.__version__}
    for package in ("scipy", "spconv-cu118", "torch-scatter", "flash-attn", "timm", "huggingface-hub", "addict", "torchvision"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not_found"
    record["runtime"] = versions
    write_json(out/"runtime.json", dict(gpu=record["gpu"], runtime=versions), exclusive=True)
    require("sonata" not in sys.modules, "Sonata package already loaded before verified import")
    spec = importlib.util.spec_from_file_location("sonata", source/"sonata/__init__.py", submodule_search_locations=[str(source/"sonata")])
    sonata = importlib.util.module_from_spec(spec); sys.modules["sonata"] = sonata; spec.loader.exec_module(sonata)
    for name, module in list(sys.modules.items()):
        if name == "sonata" or name.startswith("sonata."):
            loaded = Path(module.__file__).resolve()
            require(source in loaded.parents and loaded.relative_to(source).as_posix() in SOURCE_SHA, "official module resolved outside reviewed code")
    set_rng(torch)
    progress("safe_checkpoint_and_strict_encoder_CPU", 0)
    ckpt = safe_checkpoint(torch, weight, config)
    record["config_compatibility"] = config_contract(ckpt["config"], config)
    write_json(out/"effective_config.json", record["config_compatibility"], exclusive=True)
    model = sonata.model.PointTransformerV3(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True); del ckpt
    model.requires_grad_(False); model.eval()
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()), "model not frozen/eval")
    before = model_fingerprint(model)
    write_json(out/"model_before.json", before, exclusive=True)
    progress("official_transform_and_point_identity_CPU", 0)
    cfg = copy.deepcopy(sonata.transform.default().cfg)
    require(cfg[-1]["type"] == "Collect" and cfg[-1]["feat_keys"] == ("coord", "color", "normal"), "official feature contract changed")
    # IDs are audit metadata only; all geometric/numeric transforms stay official.
    cfg[-1]["keys"] = tuple(cfg[-1]["keys"])+( "point_id", )
    data = {k:v.astype(np.float32, copy=True) for k,v in raw.items()}
    data["point_id"] = np.arange(N_POINTS, dtype=np.int64)
    data["index_valid_keys"] = ["coord", "color", "normal", "point_id"]
    set_rng(torch)
    point = sonata.transform.Compose(cfg)(data)
    inverse = point["inverse"].cpu().numpy().copy(); representative = point["point_id"].cpu().numpy().copy()
    grid_coord = point["grid_coord"].cpu().numpy().copy()
    mapping = check_inverse(raw["coord"], representative, grid_coord, inverse)
    require(tuple(point["feat"].shape) == (len(representative), 9) and bool(torch.isfinite(point["feat"]).all()), "invalid 9-channel input")
    del data, raw
    torch.cuda.reset_peak_memory_stats(0)
    model = model.to("cuda:0")
    point = {k:v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k,v in point.items()}
    set_rng(torch)
    progress("single_complete_scene_forward_GPU7", 0)
    forward_start = time.monotonic()
    pooling = {}; dimensions = []
    with torch.inference_mode():
        point = model(point)
        torch.cuda.synchronize(0)
        forward_seconds = time.monotonic()-forward_start
        require(point.feat.shape[1] == 512, "deepest encoder must be 512D")
        for stage in range(4):
            require("pooling_parent" in point and "pooling_inverse" in point, "missing traced encoder hierarchy")
            parent = point.pop("pooling_parent"); inv = point.pop("pooling_inverse")
            check_hierarchy_channels(stage, int(point.feat.shape[1]), int(parent.feat.shape[1]))
            require(inv.ndim == 1 and inv.numel() == parent.feat.shape[0] and int(inv.min()) >= 0 and int(inv.max()) < point.feat.shape[0], "invalid hierarchy inverse")
            pooling["pooling_inverse_"+str(stage)] = inv.cpu().numpy().copy()
            dimensions.append(dict(child_points=int(point.feat.shape[0]), parent_points=int(parent.feat.shape[0]), child_channels=int(point.feat.shape[1]), parent_channels=int(parent.feat.shape[1])))
            parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1) if stage < 2 else point.feat[inv]
            point = parent
        require("pooling_parent" not in point and tuple(point.feat.shape) == (len(representative), 1088), "expected complete 1088D grid feature reconstruction")
        require(bool(torch.isfinite(point.feat).all()), "nonfinite 1088D output")
        require(np.array_equal(point.inverse.cpu().numpy(), inverse) and np.array_equal(point.point_id.cpu().numpy(), representative), "forward changed raw-grid mapping")
        grid_feat = point.feat.float().cpu().numpy().copy()
    after = model_fingerprint(model)
    write_json(out/"model_after.json", after, exclusive=True)
    check_model_unchanged(before, after)
    require(not any(m.training for m in model.modules()), "module train mode changed")
    torch.cuda.synchronize(0)
    record.update(forward_count=1, forward_seconds=forward_seconds, mapping=mapping, hierarchy=dimensions,
                  output_shape=[N_POINTS, 1088], all_original_features_finite=True, model_unchanged=True, BN_buffers_unchanged=True,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                  transform_config=cfg, dropout_disabled=True, shuffle_orders=config["shuffle_orders"],
                  determinism="fixed Python/NumPy/Torch CPU/CUDA RNG and eval; no claim of cross-platform bit identity",
                  storage="grid_feat[inverse] reconstructs N x 1088; original point_id is arange(N), no full-size duplicate feature file")
    progress("save_lossless_features_and_recheck_SHA_CPU", 0)
    path = out/"features.npz"
    with path.open("xb") as f:
        np.savez(f, grid_feat=grid_feat, inverse=inverse, point_id=np.arange(N_POINTS), representative_point_id=representative,
                 grid_coord=grid_coord, **pooling)
    record["artifact_sha256"] = {"features.npz":sha(path), "model_before.json":sha(out/"model_before.json"), "model_after.json":sha(out/"model_after.json"),
                                  "input_manifest.json":sha(out/"input_manifest.json"), "runtime.json":sha(out/"runtime.json"),
                                  "effective_config.json":sha(out/"effective_config.json")}
    for path, expected in inputs.items():
        require(sha(path) == expected, "input/code/weight changed during smoke: "+path)
    record.update(status="completed", completed=True, smoke_passed=True)
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "weight", "config", "dev-dir", "out-dir"):
        ap.add_argument("--"+name, required=True)
    ap.add_argument("--scene-dir", default=str(SCENE_PATH))
    ap.add_argument("--wall-seconds", type=float, default=180.)
    args = ap.parse_args(argv)
    require(np.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 180, "budget must be in (0,180]")
    out = Path(args.out_dir).resolve()
    for name in (args.source_dir, args.dev_dir, args.scene_dir, str(Path(args.weight).parent), str(Path(args.config).parent)):
        root = Path(name).resolve()
        require(out != root and out not in root.parents and root not in out.parents, "output must be isolated from inputs")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty; refuse overwrite")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start_CPU", index=0, total=1, device="cuda:0", physical_gpu=7, cpu_threads=4,
                 pid=os.getpid(), scene=SCENE, wall_seconds=args.wall_seconds, method_success=False, formal_eligible=False, unlock_locked_validation=False)
    def progress(phase, index, status="running", **extra):
        with lock:
            state.update(phase=phase, index=index, status=status, elapsed_seconds=time.monotonic()-started, **extra)
            write_json(out/"run.json", state); write_json(out/"progress.json", state)
            print("[SMOKE]", phase, status, flush=True)
    def failure(status, message):
        with lock:
            if state["status"] != "running":
                return
            progress(state["phase"], state["index"], status, completed=False, smoke_passed=False, error=message)
            if not (out/"summary.json").exists():
                write_json(out/"summary.json", state, exclusive=True)
    def expire():
        with lock:
            if state["status"] == "running":
                failure("budget_exhausted", "whole single-scene smoke exceeded wall budget; no retry/crop")
                os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon=True
    progress("start_CPU", 0); timer.start()
    try:
        result = execute(args, out, progress)
        with lock:
            if time.monotonic()-started >= args.wall_seconds:
                failure("budget_exhausted", "wall budget exceeded before final commit"); return 2
            result["elapsed_seconds"] = time.monotonic()-started
            write_json(out/"summary.json", result, exclusive=True)
            progress("finished_GPU7_smoke", 1, "completed", completed=True, smoke_passed=True)
        return 0
    except Exception as error:
        failure("failed", type(error).__name__+": "+str(error)); return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
