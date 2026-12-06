#!/usr/bin/env python3
"""CPU-only strict state_dict load audit for all twenty HOP3D checkpoints.

No CUDA context is created and no dataset sample or query ground truth is
opened.  The script verifies the sealed manifest/ledger/source inventory,
loads the exact recorded Pointcept modules, builds RegisTrainSegmentor, loads
each checkpoint with strict=True, confirms eval/frozen state, and compares the
canonical checkpoint and model state digests before and after the audit.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ALLOWED_TRAINERS = ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer")
TRAIN_TYPES = {"sc200": "ScanNet200Dataset_REGISTrain",
               "scpp": "ScanNetPPDataset_REGISTrain"}
CLASS_COUNTS = {"sc200": (57, 12), "scpp": (30, 12)}
NOVEL_COUNTS = {"sc200": 45, "scpp": 18}
HEX_LEN = 64


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            need(key not in out, "duplicate JSON key: " + str(key))
            out[key] = value
        return out
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             ValueError("nonfinite JSON")))


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state_digest(torch, state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)],
                                 separators=(",", ":")).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keys", default="")
    p.add_argument("--repo", default="")
    p.add_argument("--bootstrap-mode", choices=("normal", "minimal"), default="normal")
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--with-extractor", action="store_true",
                   help="also construct the sealed FrozenExtractor (needs data links)")
    return p


def verify_inputs(args):
    manifest_path = Path(args.manifest).resolve()
    anchor = manifest_path.with_name("manifest.sha256")
    need(manifest_path.is_file() and anchor.is_file(), "manifest or manifest.sha256 missing")
    expected = anchor.read_text(encoding="ascii").strip()
    need(len(expected) == HEX_LEN and sha(manifest_path) == expected, "manifest SHA anchor")
    manifest = read_json(manifest_path)
    need(manifest.get("schema_version") == 1
         and manifest.get("kind") == "hop3d_readout_transfer_v1", "manifest identity")
    root = Path(manifest["root"])
    plans = root / "plans_v1"
    bundle = root / "bundle_v1"
    tools = root / "tools_v1"
    need(plans == manifest_path.parent, "manifest is not in <root>/plans_v1")
    for relative, digest in manifest["code"].items():
        need(sha(bundle / relative) == digest, "code SHA mismatch: " + relative)
    for name, digest in manifest["tools"].items():
        need(sha(tools / name) == digest, "tool SHA mismatch: " + name)
    need(sha(plans / "source_ledger.json") == manifest["ledger_sha256"], "ledger SHA")
    need(sha(plans / "source_inventory.json") == manifest["source_inventory_sha256"],
         "inventory SHA")
    need(sha(root / "protocol_v1.md") == manifest["protocol_sha256"], "protocol SHA")
    inventory = read_json(plans / "source_inventory.json")
    repo = Path(args.repo or manifest["source_root"]).resolve()
    need(inventory.get("root") == str(repo), "inventory root mismatch")
    for relative, row in inventory["files"].items():
        path = repo / relative
        need(path.is_file() and sha(path) == row["sha256"], "source inventory mismatch: " + relative)
    ledger = read_json(plans / "source_ledger.json")
    need(ledger.get("schema_version") == 1
         and ledger.get("source_root") == str(repo), "ledger identity")
    need(ledger.get("teacher_control") == "no_extra_dualteacher_anchor", "ledger teacher control")
    need(ledger.get("checkpoint_tensors_loaded") is False
         and ledger.get("query_gt_read") is False, "ledger boundary flags")
    need(set(ledger["entries"]) == set(manifest["keys"]), "ledger key inventory")
    return manifest, bundle, tools, repo, inventory, ledger


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    out = Path(args.out).resolve()
    need(out.is_absolute() and not out.exists() and not out.is_symlink(), "fresh output required")
    manifest, bundle, tools, repo, inventory, ledger = verify_inputs(args)
    boot = load_module("_hop3d_bootstrap", tools / "bootstrap_pointcept.py")
    boot_report = boot.bootstrap(repo, mode=args.bootstrap_mode)
    need(boot_report.get("config_import_custom_modules") is False, "custom imports enabled")
    root_path = repo.resolve()
    for name, row in boot_report["modules"].items():
        path = Path(row["path"]).resolve()
        need(root_path in path.parents, "bootstrap module outside repo: " + name)
        relative = path.relative_to(root_path).as_posix()
        need(relative in inventory["files"]
             and inventory["files"][relative]["sha256"] == row["sha256"],
             "bootstrap module differs from inventory: " + relative)
    reference = (root_path / "pointcept").resolve()
    for name, paths in boot_report.get("namespace_modules", {}).items():
        need(isinstance(paths, list) and paths, "empty namespace path: " + name)
        for value in paths:
            path = Path(value).resolve()
            need(path == reference or reference in path.parents,
                 "bootstrap namespace outside repo: " + name)

    import numpy as np
    import torch
    from pointcept.models import build_model
    from pointcept.utils.config import Config

    feature_io = load_module("_hop3d_feature_io", bundle / "scannetpp_raw" / "feature_io.py")
    torch.set_num_threads(4)
    keys = sorted(ledger["entries"])
    if args.keys:
        requested = [value.strip() for value in args.keys.split(",") if value.strip()]
        need(set(requested) <= set(keys), "unknown key in --keys")
        keys = requested
    rows, failures = [], []
    for key in keys:
        entry = ledger["entries"][key]
        started = __import__("time").time()
        try:
            dataset = entry["dataset"]
            need(dataset in CLASS_COUNTS, "dataset")
            classes, base = CLASS_COUNTS[dataset]
            need(entry.get("num_classes") == classes and entry.get("num_base") == base,
                 "class counts")
            need(entry.get("training_type") == TRAIN_TYPES[dataset], "training dataset type")
            need(entry.get("trainer_type") in ALLOWED_TRAINERS, "trainer type")
            need(entry.get("dual_teacher_strict") is False and entry.get("anchor_path") is None,
                 "dual-teacher strict/anchor")
            config_posix = PurePosixPath(entry["config_path"])
            repo_posix = PurePosixPath(str(repo))
            need(config_posix == repo_posix or repo_posix in config_posix.parents,
                 "config outside source root")
            need(sha(entry["config_path"]) == entry["config_sha256"], "config SHA")
            need(sha(entry["original_config_path"]) == entry["original_config_sha256"],
                 "original config SHA")
            need(sha(entry["checkpoint_path"]) == entry["checkpoint_sha256"], "checkpoint SHA")
            need(Path(entry["checkpoint_path"]).stat().st_size == entry["checkpoint_bytes"],
                 "checkpoint bytes")
            need(sha(entry["support_path"]) == entry["support_sha256"], "support SHA")
            for relative, digest in entry["source_sha256"].items():
                need(inventory["files"].get(relative, {}).get("sha256") == digest,
                     "ledger source SHA vs inventory: " + relative)
                need(sha(repo / relative) == digest, "source SHA: " + relative)

            cfg = Config.fromfile(entry["config_path"], import_custom_modules=False)
            need(cfg.model.type == "RegisTrainSegmentor", "model type")
            need(cfg.model.num_base_classes == 12 and cfg.model.num_novel_classes == NOVEL_COUNTS[dataset],
                 "model class counts")
            need(cfg.model.backbone_out_channels == 256, "backbone width")
            need(cfg.model.backbone.type == "PT-v3m1", "backbone type")
            if dataset == "scpp":
                feature_io._validate_test_recipe(cfg.data.test)
            else:
                feature_io._parent._validate_test_recipe(cfg.data.test)
            if args.with_extractor:
                cls = feature_io.FrozenExtractor if dataset == "scpp" else feature_io._parent.FrozenExtractor
                cls(entry["config_path"], entry["checkpoint_path"], device="cpu", seed=args.seed)

            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            model = build_model(cfg.model)
            checkpoint = torch.load(entry["checkpoint_path"], map_location="cpu")
            need(isinstance(checkpoint, dict) and "state_dict" in checkpoint, "checkpoint state_dict")
            raw_state = checkpoint["state_dict"]
            state = {name[7:] if name.startswith("module.") else name: tensor
                     for name, tensor in raw_state.items()}
            need(len(state) == len(raw_state), "duplicate state keys after DDP prefix removal")
            need(all(isinstance(value, torch.Tensor) for value in state.values()),
                 "non-tensor checkpoint value")
            checkpoint_digest = state_digest(torch, state)

            # strict=True is the only load; it raises on any mismatch and
            # still returns the _IncompatibleKeys record (both lists empty).
            incompatible = model.load_state_dict(state, strict=True)
            missing = list(incompatible.missing_keys)
            unexpected = list(incompatible.unexpected_keys)
            need(not missing and not unexpected,
                 "missing=%d unexpected=%d" % (len(missing), len(unexpected)))
            model.requires_grad_(False)
            model.eval()
            need(model.training is False, "model is not eval")
            need(all(not parameter.requires_grad for parameter in model.parameters()),
                 "a parameter requires grad")
            need(all(parameter.device.type == "cpu" for parameter in model.parameters()),
                 "a parameter is outside CPU")
            model_state = model.state_dict()
            model_digest = state_digest(torch, model_state)
            need(model_digest == checkpoint_digest, "checkpoint/model state digests differ")
            need(len(model_state) == len(raw_state), "state tensor count differs")
            before = model_digest
            after = state_digest(torch, model.state_dict())
            need(before == after, "model state changed during the audit")
            rows.append(dict(
                key=key, dataset=dataset, shot=entry["shot"], regis=entry["regis"],
                checkpoint_path=entry["checkpoint_path"],
                checkpoint_sha256=entry["checkpoint_sha256"],
                checkpoint_bytes=entry["checkpoint_bytes"],
                config_path=entry["config_path"], config_sha256=entry["config_sha256"],
                trainer_type=entry["trainer_type"], training_type=entry["training_type"],
                blocked_reason=entry.get("blocked_reason"),
                strict_load=True, missing_keys=[], unexpected_keys=[],
                checkpoint_state_sha256=checkpoint_digest,
                model_state_before_sha256=before, model_state_after_sha256=after,
                state_tensor_count=len(model_state),
                parameter_count=int(sum(p.numel() for p in model.parameters())),
                eval=True, frozen=True, device="cpu", forward_run=False,
                query_gt_read=False, seconds=round(__import__("time").time() - started, 3),
            ))
            print(json.dumps({"key": key, "status": "ok", "seconds": rows[-1]["seconds"]}), flush=True)
            del state, raw_state, checkpoint, model, model_state, cfg
        except BaseException as error:
            failures.append(dict(key=key, error_type=type(error).__name__, error=str(error)))
            print(json.dumps({"key": key, "status": "failed", "error": str(error)}), flush=True)
        finally:
            gc.collect()
    report = dict(
        schema_version=1, status="complete" if not failures else "failed",
        out=str(out), manifest_sha256=sha(Path(args.manifest)),
        source_root=str(repo), entries_requested=len(keys), entries_loaded=len(rows),
        failures=failures, rows=rows,
        bootstrap={k: boot_report[k] for k in ("schema_version", "mode", "module_count",
                                               "skipped_package_inits",
                                               "config_import_custom_modules")},
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
        cpu_threads=torch.get_num_threads(), forward_run=False, query_gt_read=False,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "loaded": len(rows),
                      "failed": len(failures), "out": str(out)}, ensure_ascii=False), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
