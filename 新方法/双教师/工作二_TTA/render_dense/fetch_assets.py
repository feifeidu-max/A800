#!/usr/bin/env python3
"""Fetch N20's pinned public assets as inert data; standard library only.

Run with Python -I from a trusted directory. No downloaded module, checkpoint,
model, GPU, dataset, package installer, torch.hub or deserializer is invoked.
The parent enforces one 180-second budget over both concurrent HTTP jobs.
Existing output directories are refused; failed transfers keep .partial data.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.parse
import urllib.request

COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
BASE = "https://raw.githubusercontent.com/facebookresearch/dinov2/" + COMMIT + "/"
WEIGHT_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
WEIGHT_NAME = "dinov2_vits14_reg4_pretrain.pth"
WEIGHT_BYTES = 88291785
BUDGET_SECONDS = 180.0
SOURCE_FILES = (
    "dinov2/__init__.py",
    "dinov2/models/__init__.py",
    "dinov2/models/vision_transformer.py",
    "dinov2/layers/__init__.py",
    "dinov2/layers/attention.py",
    "dinov2/layers/block.py",
    "dinov2/layers/dino_head.py",
    "dinov2/layers/drop_path.py",
    "dinov2/layers/layer_scale.py",
    "dinov2/layers/mlp.py",
    "dinov2/layers/patch_embed.py",
    "dinov2/layers/swiglu_ffn.py",
)
CONSTRUCTOR_ARGS = dict(
    img_size=518, patch_size=14, in_chans=3, init_values=1.0,
    ffn_layer="mlp", block_chunks=0, num_register_tokens=4,
    interpolate_antialias=True, interpolate_offset=0.0,
    channel_adaptive=False, qkv_bias=True, proj_bias=True, ffn_bias=True,
    drop_path_rate=0.0, drop_path_uniform=False,
)
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "实验记录" / "20261107_render_dense_n20"


def atomic_json(path, record):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class PinnedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        old = urllib.parse.urlsplit(request.full_url)
        new = urllib.parse.urlsplit(newurl)
        if new.scheme != "https" or new.hostname != old.hostname or new.username or new.password:
            raise RuntimeError("Unapproved redirect: " + newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def open_http(url, deadline, method="GET"):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Shared 180-second budget exhausted")
    request = urllib.request.Request(url, method=method, headers={
        "User-Agent": "N20-InertAssetFetch/1.0", "Accept-Encoding": "identity",
    })
    return urllib.request.build_opener(PinnedRedirects()).open(request, timeout=min(20.0, remaining))


def transfer(url, destination, deadline, limit, exact=None):
    started = time.monotonic()
    partial = destination.with_name(destination.name + ".partial")
    hasher, count = hashlib.sha256(), 0
    with open_http(url, deadline) as response, partial.open("xb") as output:
        if response.status != 200:
            raise RuntimeError("Expected anonymous HTTP 200")
        content_length = response.headers.get("Content-Length")
        if exact is not None and content_length is not None and int(content_length) != exact:
            raise RuntimeError("Unexpected Content-Length: " + content_length)
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("Shared 180-second budget exhausted")
            block = response.read(64 * 1024)
            if not block:
                break
            count += len(block)
            if count > limit:
                raise RuntimeError("Asset exceeds allowed size")
            output.write(block)
            hasher.update(block)
    if time.monotonic() >= deadline:
        raise TimeoutError("Shared 180-second budget exhausted")
    if exact is not None and count != exact:
        raise RuntimeError("Size mismatch: " + str(count))
    os.replace(partial, destination)
    return dict(url=url, bytes=count, sha256=hasher.hexdigest(),
                sha256_provenance="computed_only", upstream_expected_sha256=None,
                upstream_sha256_verified=False, http_status=200,
                content_length=content_length, seconds=round(time.monotonic() - started, 6))


def static_imports(root):
    """Parse source as text, checking the declared package closure without imports."""
    modules = {}
    for name in SOURCE_FILES:
        if name.endswith(".py"):
            module = name[:-3].replace("/", ".")
            if module.endswith(".__init__"):
                module = module[:-9]
            modules[module] = name
    result, external = {}, set()
    for module, name in modules.items():
        source = (root / name).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=name)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        entries = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                entry = dict(line=node.lineno, statement=ast.get_source_segment(source, node))
                targets = []
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif node.level:
                    package = module if name.endswith("/__init__.py") else module.rpartition(".")[0]
                    target = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    targets = [target] if node.module else [target + "." + alias.name for alias in node.names]
                else:
                    targets = [node.module]
                for target in targets:
                    dependency = target.split(".")[0]
                    if dependency == "dinov2":
                        if target not in modules:
                            raise RuntimeError("Missing native package dependency: " + target)
                    elif dependency not in sys.stdlib_module_names:
                        if dependency not in {"torch", "numpy", "xformers"}:
                            raise RuntimeError("Unapproved dependency: " + target)
                        external.add(dependency)
                        if dependency == "xformers":
                            ancestor, guarded = node, False
                            while ancestor in parents:
                                ancestor = parents[ancestor]
                                if isinstance(ancestor, ast.Try):
                                    guarded |= any(isinstance(h.type, ast.Name) and h.type.id == "ImportError"
                                                   for h in ancestor.handlers)
                            if not guarded:
                                raise RuntimeError("xformers import lacks ImportError fallback")
                            entry["optional_ImportError_fallback"] = True
                entry["targets"] = targets
                entries.append(entry)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec", "compile", "__import__", "open"}:
                    raise RuntimeError("Unreviewed execution or filesystem call: " + name)
        result[name] = sorted(entries, key=lambda entry: entry["line"])
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*.py")}
    expected = {name for name in SOURCE_FILES if name.endswith(".py")}
    if actual != expected or any(p.is_symlink() for p in root.rglob("*")):
        raise RuntimeError("Unexpected Python file or symlink in snapshot")
    return dict(imports=result, external_dependencies=sorted(external),
                import_closure_complete=True, exact_python_allowlist=True,
                python_file_count=len(expected), source_imported_or_executed=False,
                manual_review_status="pending_reader_review")


def fetch_source(root, deadline):
    record = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    started = time.monotonic()
    source_root = root / "source"
    try:
        for name in SOURCE_FILES:
            destination = source_root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            record["files"][name] = transfer(BASE + name, destination, deadline, 128 * 1024)
            record["files"][name]["reviewed"] = False
            atomic_json(root / "manifest.json", record)
        record["static_analysis"] = static_imports(source_root)
        file_table = {name: {"bytes": entry["bytes"], "sha256": entry["sha256"]}
                      for name, entry in sorted(record["files"].items())}
        canonical = json.dumps(file_table, sort_keys=True, separators=(",", ":")).encode("utf-8")
        record.update(status="completed", file_table_sha256=hashlib.sha256(canonical).hexdigest(),
                      file_table_encoding="UTF-8 JSON sort_keys=True separators=(',', ':')",
                      seconds=round(time.monotonic() - started, 6))
        atomic_json(root / "manifest.json", record)
        return True
    except Exception as error:
        record.update(status="failed", error=type(error).__name__ + ": " + str(error),
                      seconds=round(time.monotonic() - started, 6))
        atomic_json(root / "manifest.json", record)
        return False


def fetch_checkpoint(root, deadline):
    record = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    started = time.monotonic()
    try:
        with open_http(WEIGHT_URL, deadline, "HEAD") as response:
            record["anonymous_head"] = dict(status=response.status,
                bytes=int(response.headers.get("Content-Length", "-1")), final_url=response.url)
        atomic_json(root / "receipt.json", record)
        if record["anonymous_head"]["status"] != 200 or record["anonymous_head"]["bytes"] != WEIGHT_BYTES:
            raise RuntimeError("Anonymous HEAD status or size mismatch")
        record["asset"] = transfer(WEIGHT_URL, root / WEIGHT_NAME, deadline, WEIGHT_BYTES, WEIGHT_BYTES)
        record.update(status="completed", exact_size_match=True,
                      seconds=round(time.monotonic() - started, 6))
        atomic_json(root / "receipt.json", record)
        return True
    except Exception as error:
        record.update(status="failed", error=type(error).__name__ + ": " + str(error),
                      seconds=round(time.monotonic() - started, 6))
        atomic_json(root / "receipt.json", record)
        return False


def main():
    if not sys.flags.isolated:
        raise SystemExit("Required invocation: python -I render_dense/fetch_assets.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--worker-deadline", type=float, help=argparse.SUPPRESS)
    options = parser.parse_args()
    root = options.out.resolve()
    source, checkpoint = root / "source_snapshot_v1", root / "checkpoint_attempt1"
    if options.worker_deadline is not None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            weights = pool.submit(fetch_checkpoint, checkpoint, options.worker_deadline)
            sources = pool.submit(fetch_source, source, options.worker_deadline)
            successful = weights.result() and sources.result()
        return 0 if successful else 1
    if source.exists() or checkpoint.exists():
        raise SystemExit("Refusing existing source_snapshot_v1 or checkpoint_attempt1; no retries")
    root.mkdir(parents=True, exist_ok=True)
    source.mkdir()
    checkpoint.mkdir()
    common = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  budget_seconds=BUDGET_SECONDS, retries=0, mirrors=False,
                  downloaded_code_executed=False, checkpoint_deserialized=False,
                  gpu_used=False, real_data_or_gt_used=False, environment_modified=False)
    atomic_json(source / "manifest.json", dict(common, schema_version=1, reviewed=False,
        source_root=str(source / "source"), repository="https://github.com/facebookresearch/dinov2",
        commit=COMMIT, allowed_files=list(SOURCE_FILES), files={},
        model="dinov2_vits14_reg", import_statement="from dinov2.models.vision_transformer import vit_small",
        constructor="vit_small", constructor_kwargs=CONSTRUCTOR_ARGS,
        constructor_reference=BASE + "dinov2/hub/backbones.py",
        backbone=dict(embed_dim=384, patch_size=14, depth=12, num_heads=6, mlp_ratio=4, registers=4),
        preprocessing=dict(original_wh=[640, 480], padded_wh=[644, 490],
            pad_right=4, pad_bottom=10, resize=False, view_unchanged=True,
            tensor_nchw=[1, 3, 490, 644], normalization="ImageNet RGB",
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
            output_key="x_norm_patchtokens", output_shape=[1, 1610, 384],
            output_shape_status="static_inference_not_executed"),
        future_worker_requirements=["Independent trusted cwd and python -I",
            "Verify manifest SHA plus every file SHA and exact .py allowlist before any import",
            "Explicitly add only reviewed snapshot root; real official package, no sys.modules spoofing",
            "Set XFORMERS_DISABLED=1 before native imports; tensor only, no list backbone",
            "Use vit_small with recorded exact kwargs; never torch.hub or automatic downloads",
            "Checkpoint schema, actual state keys and strict compatibility UNKNOWN until separately authorized safe inspect"],
        native_tensor_fallback="NestedTensorBlock Tensor -> Block -> MemEffAttention -> Attention -> torch SDPA",
        xformers_optional_modules=["attention.py", "block.py", "swiglu_ffn.py"],
        timm_required=False, runtime_tested=False))
    atomic_json(checkpoint / "receipt.json", dict(common, model="dinov2_vits14_reg",
        url=WEIGHT_URL, expected_bytes=WEIGHT_BYTES, upstream_expected_sha256=None,
        sha256_provenance="computed_only", upstream_sha256_verified=False,
        checkpoint_schema="UNKNOWN_NOT_DESERIALIZED", strict_state_keys="UNKNOWN_NOT_INSPECTED"))
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    timed_out = False
    try:
        process = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()),
            "--out", str(root), "--worker-deadline", str(deadline)],
            cwd=str(Path(__file__).resolve().parent), check=False,
            timeout=max(0.001, deadline - time.monotonic()))
        returncode = process.returncode
    except subprocess.TimeoutExpired:
        timed_out, returncode = True, 2
    elapsed = round(time.monotonic() - started, 6)
    for path in (source / "manifest.json", checkpoint / "receipt.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] == "running":
            record.update(status="timed_out" if timed_out else "failed",
                          error="Shared 180-second watchdog" if timed_out else "Worker exited unexpectedly")
        record.update(total_fetch_seconds=elapsed, watchdog_timeout=timed_out)
        partials = []
        for part in path.parent.rglob("*.partial"):
            partials.append(dict(path=str(part), bytes=part.stat().st_size,
                                 sha256=digest(part), sha256_provenance="computed_only_partial"))
        record["partials"] = partials
        atomic_json(path, record)
    receipt = json.loads((checkpoint / "receipt.json").read_text(encoding="utf-8"))
    receipt["source_manifest_sha256"] = digest(source / "manifest.json")
    receipt["source_manifest_path"] = str(source / "manifest.json")
    atomic_json(checkpoint / "receipt.json", receipt)
    print(json.dumps(dict(returncode=returncode, total_fetch_seconds=elapsed,
        source_manifest=str(source / "manifest.json"), checkpoint_receipt=str(checkpoint / "receipt.json")),
        ensure_ascii=False), flush=True)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
