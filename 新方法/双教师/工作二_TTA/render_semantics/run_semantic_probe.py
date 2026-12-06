#!/usr/bin/env python3
"""N6-B single fixed RGB semantic information probe. No source-driven generation.
Only evaluator() reads source probability and authorized base GT, after exact seal.
Runtime preparation/loading is supplied by the reviewed fixed-fork contract.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
sys.dont_write_bytecode = True
import numpy as np

SCENE, N_POINTS, VISIBLE_POINTS = "scene0392_00", 237895, 32845
WIDTH, HEIGHT, SEED = 640, 480, 20261107
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
RENDER_SHA = "e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7"
ARRAYS_SHA = "4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383"
VOCAB_SHA = "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f"
WEIGHT_SHA = "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"
TEXT_SHA = "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a"
SOURCE_COMMIT = "40cd606cabdbe2b566d6f14a6b162c89206e9a1b"
SETTINGS = dict(imgsz=640, conf=.25, iou=.7, max_det=300, augment=False, half=False,
                retina_masks=True, save=False, show=False, verbose=False, device=0)
REQUIRED = {"detector_outputs.npz", "text_embeddings.npz", "vocabulary.json", "point_evidence.npz",
            "input_identity.json", "runtime_identity.json", "model_state_before.json", "model_state_after.json", "timings.json"}
EVIDENCE_KEYS = {"point_id", "external", "permuted", "confidence", "winner", "V", "C"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def under(root, relative):
    path = (root / relative).resolve()
    require(root.resolve() in path.parents, "input escapes root")
    return path


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), "duplicate NPZ field")
        return {k: f[k] for k in (f.files if keys is None else keys)}


def save_npz(path, **arrays):
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return sha(path)


def validate_detections(detections, height=HEIGHT, width=WIDTH):
    require(set(detections) == {"masks", "boxes", "class_id", "confidence", "detection_index"}, "detector output field whitelist")
    masks, boxes, labels, confidence, indices = (detections[k] for k in ("masks", "boxes", "class_id", "confidence", "detection_index"))
    count = len(labels)
    require(count <= 300 and labels.shape == (count,) and labels.dtype.kind in "iu" and np.all((labels >= 0) & (labels < 57)), "invalid complete 57-class detections")
    require(masks.shape == (count, height, width) and masks.dtype == bool, "masks must be bool on exact original image domain; no resize")
    require(boxes.shape == (count, 4) and boxes.dtype.kind == "f" and np.isfinite(boxes).all(), "invalid boxes")
    require(np.all(boxes[:, 0] <= boxes[:, 2]) and np.all(boxes[:, 1] <= boxes[:, 3]) and np.all(boxes >= 0)
            and np.all(boxes[:, (0, 2)] <= width) and np.all(boxes[:, (1, 3)] <= height), "boxes outside original image")
    require(confidence.shape == (count,) and confidence.dtype.kind == "f" and np.isfinite(confidence).all()
            and np.all((confidence >= .25) & (confidence <= 1)), "confidence outside fixed post-NMS threshold/range")
    require(indices.shape == (count,) and indices.dtype.kind in "iu" and np.array_equal(indices, np.arange(count)), "must preserve original post-NMS detection order")
    return count


def permute_labels(labels):
    require(labels.dtype.kind in "iu" and np.all((labels >= -1) & (labels < 57)), "invalid external label range")
    result = labels.copy()
    base = (labels >= 0) & (labels < 12); novel = labels >= 12
    result[base] = (labels[base] + 1) % 12
    result[novel] = 12 + (labels[novel] - 12 + 1) % 45
    return result


def point_evidence(owner, valid, detections, n_points=N_POINTS):
    require(owner.ndim == 2 and owner.dtype == np.int64 and valid.shape == owner.shape and valid.dtype == bool, "owner/valid schema")
    require(np.array_equal(valid, owner >= 0) and np.all(owner[~valid] == -1) and np.all(owner[valid] < n_points), "invalid original owner identity")
    count = validate_detections(detections, *owner.shape)
    V = np.zeros(n_points, dtype=bool); V[np.unique(owner[valid])] = True
    external = np.full(n_points, -1, dtype=np.int16)
    confidence = np.full(n_points, -1., dtype=np.float64)
    winner = np.full(n_points, -1, dtype=np.int32)
    order = np.lexsort((detections["detection_index"], -detections["confidence"].astype(np.float64)))
    for index in order:
        ids = np.unique(owner[valid & detections["masks"][index]])
        available = ids[winner[ids] < 0]
        external[available] = detections["class_id"][index]
        confidence[available] = detections["confidence"][index]
        winner[available] = index
    C = winner >= 0
    require(not np.any(C & ~V), "detection coverage outside geometric visibility")
    return dict(point_id=np.arange(n_points, dtype=np.int64), external=external, permuted=permute_labels(external),
                confidence=confidence, winner=winner, V=V, C=C)


def validate_point_evidence(evidence, owner, valid, detections, n_points):
    require(set(evidence) == EVIDENCE_KEYS, "point evidence fields")
    expected = point_evidence(owner, valid, detections, n_points)
    for key, value in expected.items():
        require(evidence[key].dtype == value.dtype and np.array_equal(evidence[key], value), "evidence cannot be recomputed: " + key)


def domain_metrics(target, predictions, domain):
    require(target.ndim == 1 and target.dtype.kind in "iu" and np.all((target >= -1) & (target < 12)), "only base/ignore targets authorized")
    require(domain.shape == target.shape and domain.dtype == bool, "domain shape/type")
    require(predictions.shape == target.shape and predictions.dtype.kind in "iu" and np.all((predictions >= -1) & (predictions < 57)), "prediction axes/range")
    keep = domain & (target >= 0)
    y, pred = target[keep], predictions[keep]
    counts = np.bincount(y, minlength=12)
    correct = np.bincount(y[pred == y], minlength=12)
    present = np.flatnonzero(counts > 0)
    accuracy = [100. * int(correct[c]) / int(counts[c]) if counts[c] else None for c in range(12)]
    cm = np.bincount(y * 58 + pred + 1, minlength=12 * 58).reshape(12, 58)
    return dict(domain_points=int(domain.sum()), legal_base_points=int(keep.sum()),
                present_base_classes=present.tolist(), missing_base_classes=np.flatnonzero(counts == 0).tolist(),
                class_denominators=counts.tolist(), class_correct=correct.tolist(), class_accuracy=accuracy,
                macro_accuracy=float(np.mean([accuracy[c] for c in present])) if len(present) else None,
                micro_accuracy=100. * int(correct.sum()) / int(counts.sum()) if counts.sum() else None,
                no_evidence_legal_points=int((pred == -1).sum()), cm=cm.tolist(), cm_columns="-1 then 0..56")


def evaluate_domains(target, source, evidence):
    require(source.shape == target.shape and source.dtype.kind in "iu" and np.all((source >= 0) & (source < 57)), "source prediction class/identity")
    reports = {}
    for name in ("C", "V"):
        domain = evidence[name]
        report = {key: domain_metrics(target, values, domain) for key, values in
                  (("external", evidence["external"]), ("source", source), ("permuted", evidence["permuted"]))}
        legal = domain & (target >= 0)
        report.update(domain_points=int(domain.sum()), legal_base_points=int(legal.sum()),
                      covered_points=int((domain & evidence["C"]).sum()), covered_legal_base_points=int((legal & evidence["C"]).sum()))
        reports[name] = report
    c, v = reports["C"], reports["V"]
    covered_base = c["legal_base_points"] > 0
    gain = c["external"]["macro_accuracy"] - max(c["source"]["macro_accuracy"], c["permuted"]["macro_accuracy"]) if covered_base else None
    macro_ok = v["external"]["macro_accuracy"] is not None and v["external"]["macro_accuracy"] >= v["source"]["macro_accuracy"]
    micro_ok = v["external"]["micro_accuracy"] is not None and v["external"]["micro_accuracy"] >= v["source"]["micro_accuracy"]
    passed = covered_base and gain >= 1. and macro_ok and micro_ok
    return dict(decision="continue_semantic_information_research_not_success" if passed else "stop_N6_B", domains=reports,
                gates=dict(C_has_legal_base=covered_base, C_macro_gain_vs_best_source_or_permuted_pp=gain,
                           C_macro_gain_at_least_1pp=covered_base and gain >= 1., V_macro_not_below_source=bool(macro_ok), V_micro_not_below_source=bool(micro_ok)),
                method_success=False, formal_eligible=False, unlock_locked_validation=False,
                definitions=dict(domain="C=all detected visible raw point IDs, V=all geometric visible raw point IDs; frozen before GT",
                    macro="equal mean over base classes actually present in this fixed domain", no_evidence="-1 is wrong on V legal base targets",
                    confidence="instance class confidence; no calibrated pixel/dense57 probability claim", negative_control="base and novel separately cyclic +1, same detections/coverage/winners"))


def verify_seal(out):
    path = out / "prediction_seal.json"
    require(path.is_file(), "all outputs must be sealed before source probability or GT")
    seal = read_json(path)
    require(seal.get("predictions_before_source_prob_and_GT") is True and type(seal.get("artifacts")) is dict and set(seal["artifacts"]) == REQUIRED, "exact required artifact set incomplete")
    for name, digest in seal["artifacts"].items():
        require(sha(under(out, name)) == digest, "sealed artifact changed: " + name)
    return seal


def evaluator(out, dev, render):
    seal = verify_seal(out)  # No NPZ/source/target read before exact 9-artifact check.
    identity = read_json(out / "input_identity.json")
    require(identity["scene"] == SCENE and identity["n_points"] == N_POINTS and identity["dev_run_sha256"] == DEV_SHA, "sealed source identity")
    require(sha(render / "render_arrays.npz") == ARRAYS_SHA == identity["render_arrays_sha256"], "sealed render identity")
    arrays = load_npz(render / "render_arrays.npz", ("owner_id", "valid"))
    detections, evidence = load_npz(out / "detector_outputs.npz"), load_npz(out / "point_evidence.npz")
    validate_point_evidence(evidence, arrays["owner_id"], arrays["valid"], detections, N_POINTS)
    require(int(evidence["V"].sum()) == VISIBLE_POINTS, "fixed geometric domain changed")
    embeddings = load_npz(out / "text_embeddings.npz")
    require(set(embeddings) == {"embeddings"} and embeddings["embeddings"].ndim in (2, 3) and embeddings["embeddings"].shape[-2] == 57
            and np.isfinite(embeddings["embeddings"]).all(), "sealed complete text embedding axis")
    require(sha(out / "vocabulary.json") == VOCAB_SHA, "sealed vocabulary changed")
    before, after = read_json(out / "model_state_before.json"), read_json(out / "model_state_after.json")
    require(before == after, "semantic model parameters/buffers changed")
    require(sha(dev / "run.json") == DEV_SHA, "source dev run changed")
    commit_path = dev / "scenes" / SCENE / "commit.json"
    require(sha(commit_path) == identity["scene_commit_sha256"], "source commit changed")
    commit = read_json(commit_path)
    query_path = dev / "scenes" / SCENE / "query.npz"
    require(sha(query_path) == identity["query_sha256"] == commit["files"]["query.npz"], "source query hash")
    query = load_npz(query_path, ("point_id", "prob"))  # First source probability read, after complete output seal.
    require(np.array_equal(query["point_id"], evidence["point_id"]) and query["prob"].shape == (N_POINTS, 57)
            and query["prob"].dtype.kind == "f" and np.isfinite(query["prob"]).all(), "source point/prob identity")
    require(np.all(query["prob"] >= 0) and np.allclose(query["prob"].sum(1), 1., atol=1e-5, rtol=0), "source probability simplex")
    target_name = f"evaluator/targets_{SCENE}.npz"
    require(set(commit["evaluator_files"]) == {target_name}, "base target metadata whitelist")
    target_path = under(dev, target_name)
    require(sha(target_path) == identity["target_sha256"] == commit["evaluator_files"][target_name], "target file hash")
    target = load_npz(target_path)  # Sole query-GT array reader.
    require(set(target) == {"point_id", "target"} and np.array_equal(target["point_id"], evidence["point_id"]), "GT point identity")
    result = evaluate_domains(target["target"], query["prob"].argmax(1), evidence)
    require(np.bincount(target["target"][target["target"] >= 0], minlength=12).tolist() == commit["base_counts"], "authorized target counts differ")
    result.update(recomputed_detections_and_point_evidence=True, complete_identity_checks=True,
                  prediction_seal_sha256=sha(out / "prediction_seal.json"), source_probability_read_after_seal=True, query_GT_read_after_seal=True,
                  visible_points=int(evidence["V"].sum()), detected_points=int(evidence["C"].sum()),
                  limitations=["One repeatedly used development scene and one fixed view, not independent generalization.",
                      "RGB was already source input; only external model semantic knowledge is additional.",
                      "43.52% synthetic image holes; unseen raw points receive no external evidence.",
                      "External pretraining scene/class exposure not fully established; instance-oriented model may omit stuff classes."])
    return result


RUNTIME_PATCH_BEFORE = {
    "ultralytics/utils/__init__.py": "fca52a5db29c160375d7f64b1aba50b8f34e7526c81a1baffc804650fc3d8d7d",
    "ultralytics/nn/tasks.py": "011c6eec5648064767d3210754054fb31e18e2ef403dd9c32a3df520ccb308c7",
    "ultralytics/nn/text_model.py": "b1b003582c543449b606220ab0c524e6c3fec80281e236786887b3d9d89ddfdd",
    "third_party/ml-mobileclip/mobileclip/__init__.py": "1e36a5dd9bb1dd291cba40116ced611fc3598b44a3536e4c9859e3a0e3cc2e39",
}
PINS = {"timm": "0.9.5", "open-clip-torch": "2.20.0", "ftfy": "6.1.1", "huggingface-hub": "0.26.5",
        "sentencepiece": "0.2.0", "safetensors": "0.5.3", "protobuf": "3.20.3"}


def verify_files(root, inventory, excluded=()):
    actual = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "runtime/dependency symlink forbidden")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded:
            actual[path.relative_to(root).as_posix()] = sha(path)
    require(actual == inventory, "runtime/dependency complete file inventory mismatch")


def verified_runtime(runtime, dependencies):
    runtime_hash = os.environ.get("N6_RUNTIME_MANIFEST_SHA256", "")
    dep_hash = os.environ.get("N6_DEPENDENCY_MANIFEST_SHA256", "")
    require(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (runtime_hash, dep_hash)), "dispatch must bind runtime/dependency manifest SHA256")
    require(sha(runtime / "runtime_manifest.json") == runtime_hash and sha(dependencies / "dependency_manifest.json") == dep_hash, "runtime/dependency manifest binding")
    r, d = read_json(runtime / "runtime_manifest.json"), read_json(dependencies / "dependency_manifest.json")
    require(r["status"] == d["status"] == "completed" and r["source_commit"] == SOURCE_COMMIT, "runtime/dependency not completed")
    require(r["source_zip_sha256"] == "bec9d01917b2b96764b84c1338a4e72604e3890acecf9005ebc22c485d9951db", "fixed source ZIP identity")
    require(set(r["patches"]) == set(RUNTIME_PATCH_BEFORE), "reviewed runtime patch set differs")
    for name, digest in RUNTIME_PATCH_BEFORE.items():
        require(r["source_files"][name] == r["patches"][name]["before_sha256"] == digest and r["runtime_files"][name] == r["patches"][name]["after_sha256"], "reviewed runtime patch identity")
    require(d["pins"] == d["installed_distributions"] == PINS and d["system_metadata_unchanged"] is True and d["pointcept_metadata_unchanged"] is True, "private pins/system isolation mismatch")
    require(d["python"] == "3.10.12" and d["cpu_validation"]["status"] == "completed", "private dependencies CPU/Python validation incomplete")
    verify_files(runtime, r["runtime_files"], ("runtime_manifest.json",))
    verify_files(dependencies, d["files"], ("dependency_manifest.json",))
    return r, d


def private_settings(directory):
    directory.mkdir(parents=True, exist_ok=True)
    require(not any(directory.iterdir()), "YOLO_CONFIG_DIR must be new/empty")
    values = dict(settings_version="0.0.6", datasets_dir=str(directory / "datasets"), weights_dir=str(directory / "weights"),
                  runs_dir=str(directory / "runs"), uuid="0" * 64, api_key="", openai_api_key="")
    values.update({key: False for key in ("sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb", "vscode_msg")})
    write_json(directory / "settings.json", values)
    return values


def local_socket_address(address):
    if isinstance(address, str):  # AF_UNIX pathname/abstract socket, never a remote host.
        return True
    if isinstance(address, tuple) and address and isinstance(address[0], str):
        try:
            return ipaddress.ip_address(address[0]).is_loopback
        except ValueError:
            return address[0].lower() == "localhost"
    return False


@contextmanager
def runtime_scope(runtime, dependencies, weight, text_weight, config_dir):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "only GPU7 authorized")
    require(sys.version_info[:2] == (3, 10), "runtime requires fixed system Python3.10")
    require(not any(name in sys.modules for name in ("ultralytics", "mobileclip", "clip", "timm", "open_clip")), "private modules already imported")
    settings = private_settings(config_dir)
    scoped = dict(N6_YOLOE_PATH=str(weight), N6_MOBILECLIP_PATH=str(text_weight), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                  YOLO_CONFIG_DIR=str(config_dir), PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python", HF_HUB_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true", PYTHONDONTWRITEBYTECODE="1")
    previous = {key: os.environ.get(key) for key in scoped}; old_path = list(sys.path)
    enabled, violations, local_events = [True], [], []
    def audit(event, args):
        if not enabled[0]:
            return
        if event in ("socket.connect", "socket.bind"):
            if local_socket_address(args[1]):
                local_events.append(event)
                return
            violations.append(event)
            raise RuntimeError("N6 offline runtime forbids nonlocal socket action: " + event)
        if event == "socket.getaddrinfo":
            host = args[0]
            if host is None or isinstance(host, str) and local_socket_address((host, 0)):
                local_events.append(event)
                return
            violations.append(event)
            raise RuntimeError("N6 offline runtime forbids external DNS")
        if event == "subprocess.Popen":
            command = args[1]
            parts = list(command) if isinstance(command, (list, tuple)) else [str(command)]
            require(not any(str(x).lower() in ("pip", "pip3", "install", "download", "curl", "wget") for x in parts), "runtime package/download process forbidden")
        if event == "os.system":
            violations.append(event)
            raise RuntimeError("N6 offline runtime forbids shell execution")
    sys.addaudithook(audit)
    try:
        os.environ.update(scoped)
        sys.path[:0] = [str(runtime), str(runtime / "third_party" / "ml-mobileclip"), str(runtime / "third_party" / "CLIP"), str(dependencies)]
        yield dict(environment=scoped, settings=settings, network_or_process_events=violations, allowed_local_socket_events=local_events)
        require(not violations, "runtime attempted forbidden network/process action")
    finally:
        enabled[0] = False
        sys.path[:] = old_path
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def model_fingerprint(model, torch):
    require(not model.training and not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()), "model must be frozen eval")
    tensors = dict(model.state_dict())
    require(hasattr(model, "pe") and isinstance(model.pe, torch.Tensor), "full text PE missing")
    tensors["__explicit_nonpersistent_pe__"] = model.pe
    entries, digest = {}, hashlib.sha256()
    for name, value in sorted(tensors.items()):
        cpu = value.detach().cpu().contiguous()
        require(bool(torch.isfinite(cpu).all()), "nonfinite initialized model state: " + name)
        raw = cpu.reshape(-1).view(torch.uint8).numpy()
        entry = dict(shape=list(cpu.shape), dtype=str(cpu.dtype), sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        entries[name] = entry; digest.update(json.dumps([name, entry], sort_keys=True).encode())
    return dict(sha256=digest.hexdigest(), entries=entries, names=list(model.names.values()) if isinstance(model.names, dict) else list(model.names),
                scope="after load/text/set_classes/fuse/AutoBackend/eval warmup; parameters, persistent buffers and explicit PE")


def run_detector(image_path, labels, runtime, dependencies, weight, text_weight, out, progress, dependency_manifest):
    config_raw = os.environ.get("YOLO_CONFIG_DIR")
    require(config_raw and Path(config_raw).is_absolute(), "private YOLO_CONFIG_DIR required")
    config = Path(config_raw).resolve()
    started = time.monotonic()
    with runtime_scope(runtime, dependencies, weight, text_weight, config) as scope:
        progress("initialize_fixed_runtime_GPU7", 0, 1)
        import torch
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible GPU7 required")
        torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        native_load, native_save = torch.load, torch.save
        from ultralytics import YOLOE
        from PIL import Image
        from importlib import metadata
        require(torch.load is native_load and torch.save is native_save, "global torch IO was monkeypatched")
        for name in ("torch", "torchvision", "numpy"):
            require(metadata.version(name) == dependency_manifest["versions"][name], "system runtime package version differs: " + name)
        model = YOLOE(str(weight), task="segment", verbose=False)
        require(model.model.args.get("text_model") == "mobileclip:blt", "checkpoint text model differs from fixed MobileCLIP")
        model.model.to("cuda:0").eval().requires_grad_(False)
        with torch.inference_mode():
            text_start = time.monotonic(); embeddings = model.get_text_pe(labels); torch.cuda.synchronize(0)
            text_seconds = time.monotonic() - text_start
            require(embeddings.ndim == 3 and tuple(embeddings.shape[:2]) == (1, 57) and bool(torch.isfinite(embeddings).all()), "complete 57 text embeddings required")
            embedding_array = embeddings.detach().cpu().numpy().copy()
            model.set_classes(labels, embeddings)
            model.model.fuse(verbose=False); model.model.eval().requires_grad_(False)
            overrides = dict(model.overrides, **SETTINGS, batch=1, mode="predict", task="segment", project=str(config / "runs"), name="fixed_single")
            model.predictor = model._smart_load("predictor")(overrides=overrides, _callbacks=model.callbacks)
            model.predictor.set_fuse(False); model.predictor.setup_model(model=model.model, verbose=False)
            forward_calls = []
            def count_forward(module, inputs):
                forward_calls.append(list(inputs[0].shape))
            hook = model.model.register_forward_pre_hook(count_forward)
            try:
                warm_start = time.monotonic(); model.predictor.model.warmup(imgsz=(1, 3, 640, 640)); torch.cuda.synchronize(0)
                warm_seconds = time.monotonic() - warm_start; warm_calls = len(forward_calls)
                require(warm_calls == 1, "expected exactly one official eval warmup")
                model.predictor.done_warmup = True
                before = model_fingerprint(model.model, torch)
                progress("one_fixed_RGB_semantic_forward_GPU7", 0, 1)
                image = Image.open(image_path); image.load()
                require(image.mode == "RGB" and image.size == (WIDTH, HEIGHT), "fixed render RGB dimensions")
                infer_start = time.monotonic(); output = model.predict(source=image, **SETTINGS, fuse=False)
                torch.cuda.synchronize(0); infer_seconds = time.monotonic() - infer_start
                after = model_fingerprint(model.model, torch)
            finally:
                hook.remove()
            require(before == after, "post-initialization semantic model state/PE changed")
            require(len(forward_calls) - warm_calls == 1 and len(output) == 1, "expected one semantic image forward")
            result = output[0]
            require(tuple(result.orig_shape) == (HEIGHT, WIDTH), "detector original image shape mismatch")
            boxes = result.boxes; count = len(boxes) if boxes is not None else 0
            if count:
                raw_class = boxes.cls.detach().cpu().numpy()
                require(np.equal(raw_class, np.floor(raw_class)).all(), "noninteger detector class IDs")
                require(result.masks is not None, "nonempty detections lack masks")
                raw_masks = result.masks.data.detach().cpu().numpy()
                require(raw_masks.shape == (count, HEIGHT, WIDTH) and np.isin(raw_masks, [0, 1]).all(), "retina masks must be binary original-domain arrays")
                detections = dict(masks=raw_masks.astype(bool), boxes=boxes.xyxy.detach().cpu().numpy().copy(), class_id=raw_class.astype(np.int64),
                                  confidence=boxes.conf.detach().cpu().numpy().copy(), detection_index=np.arange(count, dtype=np.int64))
            else:
                require(result.masks is None or len(result.masks.data) == 0, "mask/box counts disagree")
                detections = dict(masks=np.empty((0, HEIGHT, WIDTH), dtype=bool), boxes=np.empty((0, 4), dtype=np.float32),
                                  class_id=np.empty(0, dtype=np.int64), confidence=np.empty(0, dtype=np.float32), detection_index=np.empty(0, dtype=np.int64))
        validate_detections(detections)
        module_paths = {}
        for prefix in ("ultralytics", "mobileclip", "clip"):
            for name, module in list(sys.modules.items()):
                if name == prefix or name.startswith(prefix + "."):
                    path = getattr(module, "__file__", None)
                    require(path is not None and runtime in Path(path).resolve().parents, "official module escaped fixed private runtime: " + name)
                    module_paths[name] = str(Path(path).resolve())
        for name in ("timm", "open_clip", "ftfy", "huggingface_hub", "sentencepiece", "safetensors", "google.protobuf"):
            module = importlib.import_module(name)
            require(dependencies in Path(module.__file__).resolve().parents, "private dependency escaped target: " + name)
            module_paths[name] = str(Path(module.__file__).resolve())
        runtime_identity = dict(source_commit=SOURCE_COMMIT, module_paths=module_paths, environment=scope["environment"], settings=scope["settings"],
                                network_or_process_events=scope["network_or_process_events"], allowed_local_socket_events=scope["allowed_local_socket_events"], native_torch_IO_unchanged=torch.load is native_load and torch.save is native_save,
                                versions={name: metadata.version(name) for name in ("torch", "torchvision", "numpy", *PINS)}, torch_runtime_version=torch.__version__,
                                main_checkpoint=dict(sha256=WEIGHT_SHA, loader="only exact audited official nn.Module; explicit weights_only=False"),
                                text_checkpoint=dict(sha256=TEXT_SHA, loader="weights_only=True strict state keys; no fallback"),
                                initialization="official MobileCLIP full image/text construction and reparameterize; text57 once; set_classes; fuse; eval AutoBackend warmup then state-before",
                                asset_static_review_sha256="b6382134842be1e08e3d1d73d01db53952284b50266bb9cb6a43ab480ba57d97",
                                runtime_manifest_sha256=os.environ["N6_RUNTIME_MANIFEST_SHA256"], dependency_manifest_sha256=os.environ["N6_DEPENDENCY_MANIFEST_SHA256"])
        timings = dict(runtime_total_seconds=time.monotonic() - started, text_encoding_seconds=text_seconds, eval_warmup_seconds=warm_seconds,
                       semantic_inference_seconds=infer_seconds, text_encoding_calls=1, official_eval_warmup_calls=warm_calls,
                       semantic_image_forward_calls=len(forward_calls) - warm_calls, forward_input_shapes=forward_calls,
                       detector_speed_ms=result.speed, peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    return detections, embedding_array, before, after, runtime_identity, timings


def execute(args, out, progress, publish):
    render, dev, vocab, runtime, dependencies, weight, text_weight = (Path(v).resolve() for v in
        (args.render_dir, args.dev_dir, args.vocabulary, args.runtime_dir, args.dependency_dir, args.weight, args.text_weight))
    progress("verify_inputs_CPU", 0, 1)
    expected = {render / "render.png": RENDER_SHA, render / "render_arrays.npz": ARRAYS_SHA, dev / "run.json": DEV_SHA,
                vocab: VOCAB_SHA, weight: WEIGHT_SHA, text_weight: TEXT_SHA}
    require(weight.stat().st_size == 27803986 and text_weight.stat().st_size == 599214572, "fixed checkpoint sizes")
    for path, digest in expected.items():
        require(sha(path) == digest, "fixed input SHA mismatch: " + str(path))
    runtime_manifest, dependency_manifest = verified_runtime(runtime, dependencies)
    r = read_json(render / "manifest.json")
    require(r["status"] == "completed" and r["geometry_preflight_passed"] is True and r["scene"] == SCENE and r["frame_id"] == "00000", "render preflight identity")
    arrays = load_npz(render / "render_arrays.npz")
    require(set(arrays) == {"rgb", "owner_id", "depth", "valid"} and arrays["rgb"].shape == (HEIGHT, WIDTH, 3), "render arrays exact schema")
    owner, valid = arrays["owner_id"], arrays["valid"]
    require(owner.shape == (HEIGHT, WIDTH) and owner.dtype == np.int64 and valid.dtype == bool and np.array_equal(valid, owner >= 0)
            and np.all(owner[~valid] == -1) and np.all(owner[valid] < N_POINTS), "render owner/valid identity")
    require(int(valid.sum()) == 173507 and len(np.unique(owner[valid])) == VISIBLE_POINTS, "fixed visible input population")
    vocabulary = read_json(vocab); labels = vocabulary["ordered_labels"]
    require(vocabulary["num_classes"] == 57 and vocabulary["num_base"] == 12 and len(labels) == 57 and len(set(labels)) == 57, "full fixed vocabulary required")
    run = read_json(dev / "run.json"); commit_path = dev / "scenes" / SCENE / "commit.json"
    require(run["status"] == "completed" and run["identity"]["partition"] == "development" and run["identity"]["split"] == "train", "source metadata permission")
    require(sha(commit_path) == run["scene_commit_sha256"][SCENE], "source commit SHA mismatch")
    commit = read_json(commit_path); target_name = f"evaluator/targets_{SCENE}.npz"
    require(commit["status"] == "committed" and commit["n_points"] == N_POINTS and set(commit["evaluator_files"]) == {target_name}, "source scene/target metadata")
    identity = dict(scene=SCENE, frame_id="00000", n_points=N_POINTS, dev_run_sha256=DEV_SHA,
                    scene_commit_sha256=run["scene_commit_sha256"][SCENE], query_sha256=commit["files"]["query.npz"], target_sha256=commit["evaluator_files"][target_name],
                    render_png_sha256=RENDER_SHA, render_arrays_sha256=ARRAYS_SHA, vocabulary_sha256=VOCAB_SHA,
                    generation_query_prob_read=False, generation_query_GT_read=False, input_sha256={str(p): d for p, d in expected.items()},
                    settings=SETTINGS, seed=SEED, source_sha256={name: sha(Path(__file__).with_name(name)) for name in
                        ("run_semantic_probe.py", "test_semantic_probe.py", "prepare_yoloe_runtime.py")})
    detections, embeddings, before, after, runtime_identity, timings = run_detector(render / "render.png", labels, runtime, dependencies, weight, text_weight, out, progress, dependency_manifest)
    progress("map_all_detections_to_unique_raw_points_CPU", 0, 1)
    evidence = point_evidence(owner, valid, detections)
    artifacts = {}
    for name, values in (("detector_outputs.npz", detections), ("text_embeddings.npz", dict(embeddings=embeddings)), ("point_evidence.npz", evidence)):
        artifacts[name] = save_npz(out / name, **values)
    with (out / "vocabulary.json").open("xb") as f:
        f.write(vocab.read_bytes())
    artifacts["vocabulary.json"] = sha(out / "vocabulary.json")
    for name, value in (("input_identity.json", identity), ("runtime_identity.json", runtime_identity), ("model_state_before.json", before),
                        ("model_state_after.json", after), ("timings.json", timings)):
        publish(name, value); artifacts[name] = sha(out / name)
    for path, digest in expected.items():
        require(sha(path) == digest, "input changed during inference: " + str(path))
    verify_files(runtime, runtime_manifest["runtime_files"], ("runtime_manifest.json",))
    verify_files(dependencies, dependency_manifest["files"], ("dependency_manifest.json",))
    require(set(artifacts) == REQUIRED, "missing pre-evaluation outputs")
    publish("prediction_seal.json", dict(predictions_before_source_prob_and_GT=True, artifacts=artifacts, settings=SETTINGS, source_sha256=identity["source_sha256"]))
    progress("evaluate_sealed_C_and_V_CPU", 0, 1)
    result = evaluator(out, dev, render)
    result.update(status="completed", detector_count=len(detections["class_id"]), output_sha256=artifacts, timings=timings,
                  source_sha256=identity["source_sha256"], runtime_manifest_sha256=os.environ["N6_RUNTIME_MANIFEST_SHA256"],
                  dependency_manifest_sha256=os.environ["N6_DEPENDENCY_MANIFEST_SHA256"])
    return result


class BudgetExceeded(RuntimeError):
    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("render-dir", "dev-dir", "vocabulary", "runtime-dir", "dependency-dir", "weight", "text-weight", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=300.)
    args = parser.parse_args(argv)
    require(math.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 300, "wall budget must be in (0,300]")
    out = Path(args.out_dir).resolve()
    for raw in (args.render_dir, args.dev_dir, args.runtime_dir, args.dependency_dir, str(Path(args.vocabulary).parent), str(Path(args.weight).parent), str(Path(args.text_weight).parent)):
        root = Path(raw).resolve(); require(out != root and root not in out.parents and out not in root.parents, "OUT must be isolated")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty; no overwrite/resume")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start", index=0, total=1, pid=os.getpid(), device="cuda:0", physical_gpu=7, cpu_threads=4,
                 wall_seconds=args.wall_seconds, completed=False, method_success=False, formal_eligible=False, unlock_locked_validation=False)
    with (out / "run.json").open("x", encoding="utf-8") as f:
        json.dump(state, f)
    def check():
        if time.monotonic() - started >= args.wall_seconds:
            raise BudgetExceeded("fixed N6-B wall budget exhausted")
    def publish(name, value):
        with lock:
            require(state["status"] == "running", "publish after terminal state")
            check(); write_json(out / name, value); check()
    def progress(phase, index, total):
        with lock:
            check(); state.update(phase=phase, index=index, total=total, elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            check(); print(f"[N6-B] {phase} {index}/{total}", flush=True)
    def fail(status, error):
        with lock:
            state.update(status=status, completed=False, error=error, decision="stop_N6_B", next_task_started=False, elapsed_seconds=time.monotonic() - started)
            for name in ("summary.json", "run.json", "progress.json"):
                write_json(out / name, state)
    def expire():
        with lock:
            if state["status"] == "running":
                try:
                    fail("budget_exhausted", "fixed N6-B wall budget exhausted")
                finally:
                    os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True; timer.start()
    try:
        progress("start", 0, 1)
        result = execute(args, out, progress, publish)
        with lock:
            check(); result.update(elapsed_seconds=time.monotonic() - started)
            write_json(out / "summary.json", result)
            final = dict(state, status="completed", completed=True, phase="finished", index=1, total=1, decision=result["decision"], elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, final)
            check(); state.update(final)
        return 0
    except BudgetExceeded as error:
        fail("budget_exhausted", str(error)); return 2
    except Exception as error:
        fail("failed", type(error).__name__ + ": " + str(error)); return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
