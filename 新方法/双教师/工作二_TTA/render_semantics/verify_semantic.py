#!/usr/bin/env python3
"""N6-B independent saved-output audit. No model imports, loading, or inference."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107")
OUT, RENDER = ROOT/"runs/semantic_attempt1", ROOT/"runs/render"
RUNTIME, DEPS = ROOT/"runtime/yoloe_40cd_v1", ROOT/"dependencies/target_v1"
ASSETS = ROOT/"assets/yoloe_40cd_b584_v1"
DEV = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev")
SCENE, N, HEIGHT, WIDTH = "scene0392_00", 237895, 480, 640
COMMIT = "40cd606cabdbe2b566d6f14a6b162c89206e9a1b"
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
COMMIT_SHA = "1d2e9b970b9e4e83a6a92338de00376161dacc88e413de5ad28c4601d51446cc"
QUERY_SHA = "958a789ae3215af90378bbb4122499f0d8762dea78f41f61eebe8893beeb9072"
TARGET_SHA = "f13fe1c3a6653f2d4db5c7a33aadf2932dc4bc3a26dd9dd55441df3ef4cb8a8b"
RENDER_SHA = "e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7"
ARRAYS_SHA = "4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383"
VOCAB_SHA = "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f"
MODEL_SHA = "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"
TEXT_SHA = "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a"
RUNTIME_SHA = "6fb151920bfbcc81e9513400a27e17916996ad32a94b040e75bcf17be62d02d2"
DEPS_SHA = "7efee61cdff66858a56d384d955789cbff7d935ebfb624a19f7c7038017f0922"
STATE_SHA = "230d48adab4c09fe7df99f0a5a539eab5f087772a53fae41e30cf4c0c6ed95bd"
SOURCES = {"run_semantic_probe.py": "a2defe8edc99348b0bac9d8e99de723c1919526d1b828c471628c5f8ba28e84f",
           "test_semantic_probe.py": "bd01ae9d3c37f9d7563098f57f6c16510dbbe1403c362df26ea1dc05f60f5ac6",
           "prepare_yoloe_runtime.py": "cb735a0b9198a3f8d2d4f373be6ce1f834a7d6b02e56f5227c189720d719f320"}
PATCHES = {"ultralytics/utils/__init__.py": "fca52a5db29c160375d7f64b1aba50b8f34e7526c81a1baffc804650fc3d8d7d",
           "ultralytics/nn/tasks.py": "011c6eec5648064767d3210754054fb31e18e2ef403dd9c32a3df520ccb308c7",
           "ultralytics/nn/text_model.py": "b1b003582c543449b606220ab0c524e6c3fec80281e236786887b3d9d89ddfdd",
           "third_party/ml-mobileclip/mobileclip/__init__.py": "1e36a5dd9bb1dd291cba40116ced611fc3598b44a3536e4c9859e3a0e3cc2e39"}
PINS = {"timm": "0.9.5", "open-clip-torch": "2.20.0", "ftfy": "6.1.1", "huggingface-hub": "0.26.5",
        "sentencepiece": "0.2.0", "safetensors": "0.5.3", "protobuf": "3.20.3"}
SETTINGS = dict(imgsz=640, conf=.25, iou=.7, max_det=300, augment=False, half=False, retina_masks=True, save=False, show=False, verbose=False, device=0)
REQUIRED = {"detector_outputs.npz", "text_embeddings.npz", "vocabulary.json", "point_evidence.npz", "input_identity.json",
            "runtime_identity.json", "model_state_before.json", "model_state_after.json", "timings.json"}
TOP_SHA = {"summary.json": "f65f1cfa213e835ab114057ce27caec9c7d43d1a819a39b0418b8e550d605c77",
           "prediction_seal.json": "eb451a648b46bd3b44db6e1d8e6560e1b20c84d746cdd1935b1f72927df961c8",
           "run.json": "a8da4d90b05b608f5e586460e95cd38ad9cbd328dfa652df1dfd59a280624648",
           "progress.json": "a8da4d90b05b608f5e586460e95cd38ad9cbd328dfa652df1dfd59a280624648"}
JOB_SHA = {"semantic_attempt1.log": "228f6abd622281ccd9d92d1f70545cea47dbfab3693b2177c12973e3b5854dd0",
           "semantic_attempt1.json": "51e88af0702bcbffaf41a5861b8464dbbc597f98584ecd1163e2df06fc6bb3ca",
           "semantic_attempt1.launch.json": "fe33abe28398319873ec60717feafc25840ac3e80e3fb16e7d3b89e7e235a2b1"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def js(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Audit:
    def __init__(self, started):
        self.started, self.phase, self.count = started, "seal_identity", 0
        self.groups, self.hashes = collections.Counter(), {}
        self.evaluation_barrier = None

    def check(self, ok, label):
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(ok):
            raise AssertionError(self.phase + ": " + label)

    def file(self, path, expected):
        key = str(path)
        if key not in self.hashes:
            self.hashes[key] = digest(path)
        self.check(self.hashes[key] == expected, "file identity " + key)
        return self.hashes[key]

    def array(self, actual, expected, label, bits=False):
        actual, expected = np.asarray(actual), np.asarray(expected)
        good = actual.shape == expected.shape and np.array_equal(actual, expected)
        if bits:
            good = good and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
        self.check(good, label)

    def close(self, actual, expected, label):
        actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.check(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
                   and np.allclose(actual, expected, rtol=0, atol=1e-10), label)

    def tree(self, actual, expected, label):
        if isinstance(expected, dict):
            self.check(isinstance(actual, dict) and set(actual) == set(expected), label + " keys")
            for key, value in expected.items():
                self.tree(actual[key], value, label + "/" + str(key))
        elif isinstance(expected, list):
            self.check(isinstance(actual, list) and len(actual) == len(expected), label + " list length")
            for index, value in enumerate(expected):
                self.tree(actual[index], value, label + "/" + str(index))
        elif isinstance(expected, float):
            self.close(actual, expected, label)
        else:
            self.check(type(actual) is type(expected) and actual == expected, label)

    def npz(self, path, keys):
        with np.load(path, allow_pickle=False) as f:
            self.check(set(f.files) == set(keys) and len(f.files) == len(set(f.files)), "exact NPZ schema " + str(path))
            return {key: f[key] for key in f.files}

    def inventory(self, root, expected, manifest):
        actual = {}
        for path in root.rglob("*"):
            self.check(not path.is_symlink(), "no inventory symlink")
            if path.is_file() and path.name != manifest:
                actual[path.relative_to(root).as_posix()] = path
        self.check(set(actual) == set(expected), "complete file inventory " + str(root))
        for name, path in actual.items():
            self.file(path, expected[name])


def identity(a, transfer):
    for name, value in TOP_SHA.items():
        a.file(OUT/name, value)
    summary, seal = js(OUT/"summary.json"), js(OUT/"prediction_seal.json")
    a.check(set(seal["artifacts"]) == REQUIRED and len(REQUIRED) == 9, "exact9 pre-evaluation seal")
    a.check(summary["output_sha256"] == seal["artifacts"] and summary["prediction_seal_sha256"] == TOP_SHA["prediction_seal.json"], "summary seal binding")
    a.check(seal["predictions_before_source_prob_and_GT"] is True and seal["settings"] == SETTINGS and seal["source_sha256"] == SOURCES, "sealed protocol/source declarations")
    for name, value in seal["artifacts"].items():
        a.file(OUT/name, value)
    a.check({p.name for p in OUT.iterdir() if p.is_file()} == REQUIRED | set(TOP_SHA), "exact13 saved output files")
    transfer_map = {name: a.hashes[str(OUT/name)] for name in sorted(REQUIRED | set(TOP_SHA))}
    a.check(hashlib.sha256(json.dumps(transfer_map, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == transfer, "local13 transfer hash agreement")
    ident, ri, timings = (js(OUT/name) for name in ("input_identity.json", "runtime_identity.json", "timings.json"))
    expected_inputs = {str(RENDER/"render.png"): RENDER_SHA, str(RENDER/"render_arrays.npz"): ARRAYS_SHA,
        str(DEV/"run.json"): DEV_SHA, str(ROOT/"code/class_vocabulary.json"): VOCAB_SHA,
        str(ASSETS/"yoloe-11s-seg.pt"): MODEL_SHA, str(ASSETS/"mobileclip_blt.pt"): TEXT_SHA}
    a.check(ident["input_sha256"] == expected_inputs, "exact generation input bindings")
    for filename, value in expected_inputs.items():
        a.file(filename, value)
    a.check((ASSETS/"yoloe-11s-seg.pt").stat().st_size == 27803986 and (ASSETS/"mobileclip_blt.pt").stat().st_size == 599214572, "fixed checkpoint sizes; no loading")
    for name, value in SOURCES.items():
        a.file(ROOT/"code"/name, value)
    for key, value in dict(scene=SCENE, frame_id="00000", n_points=N, dev_run_sha256=DEV_SHA, scene_commit_sha256=COMMIT_SHA,
                           query_sha256=QUERY_SHA, target_sha256=TARGET_SHA, render_png_sha256=RENDER_SHA,
                           render_arrays_sha256=ARRAYS_SHA, vocabulary_sha256=VOCAB_SHA, seed=20261107).items():
        a.check(ident[key] == value, "input identity " + key)
    a.check(ident["generation_query_prob_read"] is False and ident["generation_query_GT_read"] is False, "saved generation no-source/GT declarations")
    a.check(ident["settings"] == SETTINGS and ident["source_sha256"] == summary["source_sha256"] == SOURCES, "fixed settings and source")
    a.check(summary["status"] == "completed" and summary["detector_count"] == 0, "completed zero-detection result")
    a.check(summary["timings"] == timings and 0 < summary["elapsed_seconds"] <= 300, "timing binding/budget")
    for key in ("method_success", "formal_eligible", "unlock_locked_validation"):
        a.check(summary[key] is False, "result scope " + key)
    for key in ("recomputed_detections_and_point_evidence", "complete_identity_checks", "source_probability_read_after_seal", "query_GT_read_after_seal"):
        a.check(summary[key] is True, "recorded check declaration " + key)
    for key in ("text_encoding_calls", "official_eval_warmup_calls", "semantic_image_forward_calls"):
        a.check(timings[key] == 1, "recorded single call " + key)
    a.check(timings["forward_input_shapes"] == [[1, 3, 640, 640], [1, 3, 640, 640]], "recorded warmup/image input shape")
    a.check(all(np.isfinite(timings[key]) and timings[key] > 0 for key in ("runtime_total_seconds", "text_encoding_seconds", "eval_warmup_seconds", "semantic_inference_seconds")), "finite recorded durations")
    a.check(0 < timings["peak_allocated_bytes"] <= timings["peak_reserved_bytes"], "recorded memory counters")
    run = js(OUT/"run.json")
    a.check(run == js(OUT/"progress.json") and run["status"] == "completed" and run["completed"] is True and run["decision"] == summary["decision"], "terminal records consistent")
    for name, value in JOB_SHA.items():
        a.file(ROOT/"jobs"/name, value)
    job, launch = js(ROOT/"jobs/semantic_attempt1.json"), js(ROOT/"jobs/semantic_attempt1.launch.json")
    a.check(job["status"] == "completed" and job["returncode"] == 0 and job["child_pid"] == run["pid"], "dispatcher rc0/worker identity")
    a.check(all(launch["source_sha256"][name] == value for name, value in SOURCES.items()), "launch fixed scientific source")
    a.file(ROOT/"code/dispatch_semantic.py", "e7802fe70f5174a326e9ea8ce46ff5e6b4860089be0dd6725de74c5e33b0a4e0")
    a.check(launch["argv"][:3] == ["/usr/bin/python3.10", "-I", "-B"] and launch["gpu"] == 7 and launch["cpu_threads"] == 4 and launch["wall_seconds"] == 300 and launch["outer_wall_seconds"] == 330, "launch interpreter/resource limits")
    log = (ROOT/"jobs/semantic_attempt1.log").read_text(encoding="utf-8")
    expected_events = ["Build text model mobileclip:blt", "one_fixed_RGB_semantic_forward_GPU7", "map_all_detections_to_unique_raw_points_CPU", "evaluate_sealed_C_and_V_CPU"]
    a.check(all(log.count(event) == 1 for event in expected_events), "saved loader/forward/seal evaluation log order")
    a.check([log.index(event) for event in expected_events] == sorted(log.index(event) for event in expected_events), "saved event sequence")
    a.check("Traceback" not in log and '"returncode": 0' in log, "no saved exception and successful dispatch log")
    return summary, ident, ri, timings


def runtime_identity(a, summary, ri):
    a.phase = "runtime_dependency_identity_and_loading_records"
    a.file(RUNTIME/"runtime_manifest.json", RUNTIME_SHA)
    a.file(DEPS/"dependency_manifest.json", DEPS_SHA)
    r, d = js(RUNTIME/"runtime_manifest.json"), js(DEPS/"dependency_manifest.json")
    a.check(ri["runtime_manifest_sha256"] == summary["runtime_manifest_sha256"] == RUNTIME_SHA and ri["dependency_manifest_sha256"] == summary["dependency_manifest_sha256"] == DEPS_SHA, "runtime binding")
    a.check(r["status"] == d["status"] == "completed" and r["source_commit"] == ri["source_commit"] == COMMIT, "fixed runtime completed")
    a.check(r["source_zip_sha256"] == "bec9d01917b2b96764b84c1338a4e72604e3890acecf9005ebc22c485d9951db", "official source zip binding")
    a.check(set(r["patches"]) == set(PATCHES) and len(r["source_files"]) == 894 and len(r["runtime_files"]) == 895, "four patched files and exact source/runtime counts")
    for name, value in PATCHES.items():
        a.check(r["source_files"][name] == r["patches"][name]["before_sha256"] == value and r["runtime_files"][name] == r["patches"][name]["after_sha256"], "reviewed patch hashes " + name)
    for name, value in r["source_files"].items():
        if name not in PATCHES:
            a.check(r["runtime_files"][name] == value, "unmodified official runtime file " + name)
    a.check(r["prepare_source_sha256"] == SOURCES["prepare_yoloe_runtime.py"], "runtime preparation source")
    a.check(d["pins"] == d["installed_distributions"] == PINS and len(d["files"]) == 586, "exact private dependency versions and file count")
    a.check(d["system_metadata_unchanged"] is True and d["pointcept_metadata_unchanged"] is True and d["cpu_validation"]["status"] == "completed" and d["python"] == "3.10.12", "saved private dependency validation")
    a.inventory(RUNTIME, r["runtime_files"], "runtime_manifest.json")
    a.inventory(DEPS, d["files"], "dependency_manifest.json")
    a.check(ri["versions"] == d["versions"] and ri["native_torch_IO_unchanged"] is True, "saved actual runtime dependency identity")
    a.check(ri["network_or_process_events"] == [] and set(ri["allowed_local_socket_events"]) <= {"socket.bind", "socket.connect", "socket.getaddrinfo"}, "saved runtime access records")
    a.check(ri["main_checkpoint"] == dict(sha256=MODEL_SHA, loader="only exact audited official nn.Module; explicit weights_only=False"), "recorded exact main loader")
    a.check(ri["text_checkpoint"] == dict(sha256=TEXT_SHA, loader="weights_only=True strict state keys; no fallback"), "recorded tensor-only text loader")
    a.check(ri["asset_static_review_sha256"] == "b6382134842be1e08e3d1d73d01db53952284b50266bb9cb6a43ab480ba57d97", "prior static asset review binding")
    config = ROOT/"runs/semantic_attempt1_yolo_config"
    environment = dict(N6_YOLOE_PATH=str(ASSETS/"yoloe-11s-seg.pt"), N6_MOBILECLIP_PATH=str(ASSETS/"mobileclip_blt.pt"),
        YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config), PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true", PYTHONDONTWRITEBYTECODE="1")
    a.check(ri["environment"] == environment, "scoped offline/private environment record")
    settings = dict(settings_version="0.0.6", datasets_dir=str(config/"datasets"), weights_dir=str(config/"weights"), runs_dir=str(config/"runs"), uuid="0"*64, api_key="", openai_api_key="")
    settings.update({name: False for name in ("sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb", "vscode_msg")})
    a.check(ri["settings"] == settings, "recorded private config all integration flags disabled")
    for module, filename in ri["module_paths"].items():
        path = Path(filename)
        root, inventory = (RUNTIME, r["runtime_files"]) if module.split(".")[0] in ("ultralytics", "mobileclip", "clip") else (DEPS, d["files"])
        a.check(root in path.parents and path.relative_to(root).as_posix() in inventory, "recorded module path within verified inventory " + module)
    return r, d


def image_text_state(a, summary, timings):
    a.phase = "RGB_preprocessing_vocabulary_PE_initialized_state"
    from PIL import Image
    arrays = a.npz(RENDER/"render_arrays.npz", ("rgb", "owner_id", "depth", "valid"))
    with Image.open(RENDER/"render.png") as image:
        image.load()
        a.check(image.mode == "RGB" and image.size == (640, 480), "fixed PIL RGB dimensions")
        pixels = np.asarray(image)
    a.array(pixels, arrays["rgb"], "render PNG RGB equals frozen render array", bits=True)
    a.check(pixels.dtype == np.uint8, "RGB uint8 preprocessing input")
    owner, valid = arrays["owner_id"], arrays["valid"]
    a.check(owner.shape == valid.shape == (480, 640) and owner.dtype == np.int64 and valid.dtype == bool, "owner map schema")
    a.check(np.array_equal(valid, owner >= 0) and np.all(owner[~valid] == -1) and np.all(owner[valid] < N), "valid original owner IDs")
    a.check(int(valid.sum()) == 173507 and len(np.unique(owner[valid])) == 32845, "fixed valid pixel and visible point counts")
    a.file(RENDER/"manifest.json", "7639146515ff869c672c338f331e1cca6631c319ec0fc84cb81c83e873c8e842")
    render = js(RENDER/"manifest.json")
    a.check(render["scene"] == SCENE and render["frame_id"] == "00000" and render["geometry_preflight_passed"] is True, "render preflight success")
    # Pure NumPy reconstruction of the reviewed PIL->BGR->letterbox->RGB contract.
    bgr = np.ascontiguousarray(pixels[:, :, ::-1])
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[80:560] = bgr
    chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32)/255.
    a.check(chw.shape == (1, 3, 640, 640) and np.isfinite(chw).all() and chw.min() >= 0 and chw.max() <= 1, "independent expected image preprocessing")
    a.array(chw[0, :, 80:560].transpose(1, 2, 0), pixels.astype(np.float32)/255., "PIL/BGR/RGB central pixels unchanged", bits=True)
    a.check(timings["forward_input_shapes"][1] == list(chw.shape), "saved forward shape matches letterbox contract")
    vocab = js(OUT/"vocabulary.json")
    a.file(OUT/"vocabulary.json", VOCAB_SHA)
    labels = vocab["ordered_labels"]
    a.check(vocab["num_classes"] == len(labels) == len(set(labels)) == 57 and vocab["num_base"] == 12 and vocab["num_novel"] == 45, "full57 vocabulary without filtering")
    for index, row in enumerate(vocab["classes"]):
        a.check(row["training_index"] == index and row["label"] == labels[index] and row["is_base"] == (index < 12), "vocabulary order " + str(index))
    before, after = js(OUT/"model_state_before.json"), js(OUT/"model_state_after.json")
    a.check(before == after and len(before["entries"]) == 230 and before["sha256"] == STATE_SHA, "230 initialized before/after state records identical")
    a.check(before["names"] == labels and before["scope"] == "after load/text/set_classes/fuse/AutoBackend/eval warmup; parameters, persistent buffers and explicit PE", "state scope and all57 names")
    combined = hashlib.sha256()
    for name, row in sorted(before["entries"].items()):
        a.check(set(row) == {"shape", "dtype", "sha256"} and re.fullmatch("[0-9a-f]{64}", row["sha256"]) is not None, "state record schema " + name)
        combined.update(json.dumps([name, row], sort_keys=True).encode())
    a.check(combined.hexdigest() == STATE_SHA, "combined initialized-state metadata digest")
    embeddings = a.npz(OUT/"text_embeddings.npz", ("embeddings",))["embeddings"]
    a.check(embeddings.shape == (1, 57, 512) and embeddings.dtype == np.float32 and np.isfinite(embeddings).all(), "finite full57 text embeddings")
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=-1)
    a.check(np.allclose(norms, 1, atol=1e-5, rtol=0), "saved normalized text features")
    pe = before["entries"]["__explicit_nonpersistent_pe__"]
    a.check(pe == dict(shape=[1, 57, 512], dtype="torch.float32", sha256=hashlib.sha256(embeddings.tobytes()).hexdigest()), "saved text PE bytes bound to initialized model state")
    for scale in range(3):
        base = "model.23.cv3.%d.2" % scale
        a.check(before["entries"][base+".weight"]["shape"] == [57, 128, 1, 1] and before["entries"][base+".bias"]["shape"] == [57], "fused classifier has57 outputs at scale " + str(scale))
    return arrays, dict(PIL_input="RGB uint8 H480 W640", intermediate_order="PIL RGB -> loader BGR -> predictor RGB", scale=1.,
        padding=dict(top=80, bottom=80, left=0, right=0, value=114), expected_tensor_shape=list(chw.shape),
        expected_preprocessed_rgb_sha256=hashlib.sha256(chw.tobytes()).hexdigest(), expected_contract_reconstructed=True,
        actual_model_input_tensor_saved=False, saved_PE_shape=list(embeddings.shape), saved_PE_norm_range=[float(norms.min()), float(norms.max())],
        obvious_static_RGB_PE_fuse_error_found=False, logits_before_NMS_saved=False)


def evidence(a, arrays, summary):
    a.phase = "zero_detections_and_owner_backprojection"
    detections = a.npz(OUT/"detector_outputs.npz", ("masks", "boxes", "class_id", "confidence", "detection_index"))
    expected_shapes = {"masks": ((0, 480, 640), np.bool_), "boxes": ((0, 4), np.float32), "class_id": ((0,), np.int64),
                       "confidence": ((0,), np.float32), "detection_index": ((0,), np.int64)}
    for key, (shape, dtype) in expected_shapes.items():
        a.check(detections[key].shape == shape and detections[key].dtype == dtype, "complete empty detector output schema " + key)
    owner, valid = arrays["owner_id"], arrays["valid"]
    visibility = np.zeros(N, dtype=bool)
    visibility[np.unique(owner[valid])] = True
    external = np.full(N, -1, dtype=np.int16)
    confidence = np.full(N, -1., dtype=np.float64)
    winner = np.full(N, -1, dtype=np.int32)
    # General independent confidence-priority assignment; this exact run has zero iterations.
    for index in sorted(range(len(detections["class_id"])), key=lambda i: (-float(detections["confidence"][i]), i)):
        ids = np.unique(owner[valid & detections["masks"][index]])
        ids = ids[winner[ids] == -1]
        external[ids] = detections["class_id"][index]
        confidence[ids] = detections["confidence"][index]
        winner[ids] = index
    permutation = external.copy()
    for value in range(57):
        permutation[external == value] = (value+1) % 12 if value < 12 else 12 + ((value-12+1) % 45)
    expected = dict(point_id=np.arange(N, dtype=np.int64), external=external, permuted=permutation, confidence=confidence,
                    winner=winner, V=visibility, C=winner >= 0)
    stored = a.npz(OUT/"point_evidence.npz", expected)
    for key, value in expected.items():
        a.array(stored[key], value, "independent owner-to-point evidence " + key, bits=True)
    a.check(not stored["C"].any() and int(stored["V"].sum()) == 32845 and np.all(stored["external"] == -1) and np.all(stored["permuted"] == -1), "C empty/V fixed/all external unknown")
    a.check(summary["detected_points"] == 0 and summary["visible_points"] == 32845, "summary domains")
    return stored


def one_metric(target, prediction, domain):
    selected = np.flatnonzero(domain & (target >= 0))
    cm = np.zeros((12, 58), dtype=np.int64)
    np.add.at(cm, (target[selected], prediction[selected]+1), 1)
    denominators = cm.sum(axis=1)
    correct = np.asarray([cm[c, c+1] for c in range(12)], dtype=np.int64)
    present = np.flatnonzero(denominators)
    accuracy = [100.*int(correct[c])/int(denominators[c]) if denominators[c] else None for c in range(12)]
    return dict(domain_points=int(domain.sum()), legal_base_points=len(selected), present_base_classes=present.tolist(),
        missing_base_classes=np.flatnonzero(denominators == 0).tolist(), class_denominators=denominators.tolist(), class_correct=correct.tolist(),
        class_accuracy=accuracy, macro_accuracy=float(np.mean([accuracy[c] for c in present])) if len(present) else None,
        micro_accuracy=100.*int(correct.sum())/len(selected) if len(selected) else None, no_evidence_legal_points=int(cm[:, 0].sum()),
        cm=cm.tolist(), cm_columns="-1 then 0..56")


def evaluate(a, summary, ident, evidence):
    a.phase = "authorized_evaluation_after_identity_barrier"
    a.evaluation_barrier = dict(exact9_seal_verified=True, all_runtime_dependency_files_hashed=True, vocabulary_PE_and_input_contract_verified=True,
                               assertions_before_source_or_GT=a.count, elapsed_before_source_or_GT=time.monotonic()-a.started)
    a.file(DEV/"run.json", DEV_SHA)
    a.file(DEV/"scenes/scene0392_00/commit.json", COMMIT_SHA)
    dev, commit = js(DEV/"run.json"), js(DEV/"scenes/scene0392_00/commit.json")
    a.check(dev["status"] == "completed" and dev["identity"]["split"] == "train" and dev["identity"]["partition"] == "development", "authorized frozen dev root")
    a.check(dev["scene_commit_sha256"][SCENE] == COMMIT_SHA and commit["identity_sha256"] == dev["identity_sha256"] and commit["n_points"] == N, "commit identity chain")
    a.check(commit["files"]["query.npz"] == QUERY_SHA and commit["evaluator_files"] == {"evaluator/targets_scene0392_00.npz": TARGET_SHA}, "only authorized source/target files")
    query_path, target_path = DEV/"scenes/scene0392_00/query.npz", DEV/"evaluator/targets_scene0392_00.npz"
    a.file(query_path, QUERY_SHA)
    a.file(target_path, TARGET_SHA)
    with np.load(query_path, allow_pickle=False) as f:
        a.check(set(f.files) == {"coord", "prob", "point_id", "feat"} and len(f.files) == 4, "query fields; onlyprob/pointid read")
        point_id, prob = f["point_id"], f["prob"]
    a.array(point_id, evidence["point_id"], "source original point identity", bits=True)
    a.check(prob.shape == (N, 57) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(axis=1), 1, atol=1e-5, rtol=0), "source probability simplex")
    target = a.npz(target_path, ("point_id", "target"))
    a.array(target["point_id"], evidence["point_id"], "target original point identity", bits=True)
    y = target["target"]
    a.check(y.shape == (N,) and y.dtype.kind in "iu" and np.all((y >= -1) & (y < 12)), "base0..11 or ignore only")
    a.array(np.bincount(y[y >= 0], minlength=12), commit["base_counts"], "authorized full-scene class counts")
    values = dict(external=evidence["external"], source=prob.argmax(axis=1), permuted=evidence["permuted"])
    domains = {}
    for name in ("C", "V"):
        mask = evidence[name]
        record = {key: one_metric(y, prediction, mask) for key, prediction in values.items()}
        record.update(domain_points=int(mask.sum()), legal_base_points=int(np.count_nonzero(mask & (y >= 0))),
                      covered_points=int(np.count_nonzero(mask & evidence["C"])), covered_legal_base_points=int(np.count_nonzero(mask & evidence["C"] & (y >= 0))))
        domains[name] = record
        for key in values:
            expected_cm = np.asarray(record[key]["cm"], dtype=np.int64)
            a.array(summary["domains"][name][key]["cm"], expected_cm, "independent CM12x58 " + name + "/" + key)
            a.tree({k:v for k,v in summary["domains"][name][key].items() if k != "cm"}, {k:v for k,v in record[key].items() if k != "cm"}, "independent domain metric " + name + "/" + key)
        a.tree({k:v for k,v in summary["domains"][name].items() if k not in values}, {k:v for k,v in record.items() if k not in values}, "domain coverage " + name)
    c, v = domains["C"], domains["V"]
    covered_base = c["legal_base_points"] > 0
    gain = c["external"]["macro_accuracy"] - max(c["source"]["macro_accuracy"], c["permuted"]["macro_accuracy"]) if covered_base else None
    macro = v["external"]["macro_accuracy"] is not None and v["external"]["macro_accuracy"] >= v["source"]["macro_accuracy"]
    micro = v["external"]["micro_accuracy"] is not None and v["external"]["micro_accuracy"] >= v["source"]["micro_accuracy"]
    gates = dict(C_has_legal_base=covered_base, C_macro_gain_vs_best_source_or_permuted_pp=gain,
                 C_macro_gain_at_least_1pp=bool(covered_base and gain >= 1), V_macro_not_below_source=bool(macro), V_micro_not_below_source=bool(micro))
    decision = "continue_semantic_information_research_not_success" if covered_base and gain >= 1 and macro and micro else "stop_N6_B"
    a.tree(summary["gates"], gates, "fixed scientific gates")
    a.check(summary["decision"] == decision, "independent decision")
    a.check(c["legal_base_points"] == 0 and all(c[k]["macro_accuracy"] is None and c[k]["micro_accuracy"] is None for k in values), "C empty metrics are null not zero")
    a.check(v["legal_base_points"] == 28345 and v["external"]["no_evidence_legal_points"] == 28345, "allV legal base external unknown counted wrong")
    a.array(v["external"]["present_base_classes"], [1, 4, 6, 9, 10, 11], "six present base classes without deletion")
    return dict(decision=decision, domains=domains, gates=gates, six_CM_exact=True, cm_shape_each=[12, 58], C_empty_is_not_zero_accuracy=True,
                zero_detection_is_completed_information_probe=True, engineering_failure=False, zero_detection_cause_established=False)


def run(a, transfer):
    global np
    import numpy as np
    summary, ident, ri, timings = identity(a, transfer)
    runtime_identity(a, summary, ri)
    arrays, contract = image_text_state(a, summary, timings)
    stored = evidence(a, arrays, summary)
    scientific = evaluate(a, summary, ident, stored)
    a.phase = "final_small_evidence_identity"
    for filename, expected in list(a.hashes.items()):
        path = Path(filename)
        if OUT in path.parents or ROOT/"code" in path.parents:
            a.check(digest(path) == expected, "saved evidence unchanged during audit " + filename)
    return dict(scientific=scientific, local_transfer_verified=True, local_transfer_file_count=13, local_transfer_manifest_sha256=transfer,
        deployment_contract=contract, no_obvious_deployment_blocker_in_reviewed_code_or_saved_log=True,
        recorded_worker_seconds=summary["elapsed_seconds"], recorded_timings=timings,
        scope_limits=[
            "No producer/runtime import, torch load, model construction, tokenizer execution, forward, training or extra detection.",
            "RGB/PIL/channel/letterbox and text-setclasses-fuse order checked statically; expected input reconstructed in NumPy. Actual model input tensor and pre-NMS logits were not saved, so no dynamic replay or zero-detection cause proof.",
            "Model before/after is the already-initialized post-text/setclasses/fuse/warmup state. Only saved metadata and saved PE bytes were compared; model weights were not reconstructed.",
            "All runtime/dependency inventories and checkpoints are byte-hashed once. End checks repeat only saved output and runner-source hashes; no claim of repeated full large-input verification.",
            "This audit delayed source probability and base GT reads until exact9 seal and identity/evidence validation. Historical no-GT flow is supported only by static code and saved records, not independently observed runtime chronology.",
            "C has no detections/legal points and macro/micro are null. V unknown external predictions count wrong. Zero detections do not establish domain mismatch or rule out all hidden deployment defects.",
        ])


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-transfer-sha256", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Preserve prior audit: " + str(output))
    if output.parent != ROOT/"runs/audits" or not re.fullmatch("[0-9a-f]{64}", args.local_transfer_sha256):
        raise ValueError("Require isolated audit output and verified local transfer digest")
    output.parent.mkdir(parents=True, exist_ok=True)
    a = Audit(started)
    report = dict(status="running", audit_script_sha256=digest(__file__), cpu_threads=4, cuda_visible_devices="", wall_limit_seconds=55,
                  float_atol=1e-10, float_rtol=0)
    def timeout(signum, frame):
        raise TimeoutError("N6 saved semantic audit exceeded55s")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 55)
    try:
        report.update(run(a, args.local_transfer_sha256))
        a.check(digest(__file__) == report["audit_script_sha256"], "audit script unchanged")
        a.check(time.monotonic()-started < 55, "total wall budget")
        report["status"], code = "passed", 0
    except Exception as error:
        report.update(status="failed", error=type(error).__name__+": "+str(error), traceback=traceback.format_exc())
        code = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    report.update(assertions=a.count, assertions_by_phase=dict(a.groups), verified_file_count=len(a.hashes), verified_file_sha256=a.hashes,
                  source_GT_read_barrier=a.evaluation_barrier, elapsed_seconds=time.monotonic()-started, last_phase=a.phase)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=report["status"], assertions=a.count, verified_files=len(a.hashes), elapsed_seconds=report["elapsed_seconds"],
        decision=report.get("scientific",{}).get("decision"), output=str(output), output_sha256=digest(output),
        audit_script_sha256=report["audit_script_sha256"], error=report.get("error"))), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
