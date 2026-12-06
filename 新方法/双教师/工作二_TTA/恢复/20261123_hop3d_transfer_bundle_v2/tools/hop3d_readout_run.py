#!/usr/bin/env python3
"""Run one HOP3D-readout stage against the fresh independent experiment root.

CPU ``select`` never creates a CUDA context.  Query ground truth is reachable
only through the separate evaluation entry point.  Each stage is launched
manually; this script never queues a subsequent stage.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path("/chencen005/users/duqifei/work2_hop3d_readout_20261123_v2")
BUNDLE = ROOT / "bundle_v1"
TOOLS = ROOT / "tools_v1"
PLANS = ROOT / "plans_v1"
SEEDS = (20261106, 20261107)
ALLOWED_TRAINERS = ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer")
TRAIN_TYPES = {"sc200": "ScanNet200Dataset_REGISTrain",
               "scpp": "ScanNetPPDataset_REGISTrain"}
CLASS_COUNTS = {"sc200": (57, 12), "scpp": (30, 12)}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Hop3DCommon:
    """Strict adapter around the patched common module for the new root."""

    def __init__(self, original, script_sha256, tools_dir):
        self.original = original
        self.script_sha256 = script_sha256
        self.tools_dir = Path(tools_dir)
        self.manifest = None
        self.ledger = None
        self.inventory = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    # -- hash-bound inputs -------------------------------------------------
    def _bind(self, path, expected):
        self.original.bind(Path(path), expected)

    def _bind_member(self, folder, relative, expected):
        path = self.original._member(Path(folder), relative)
        self.original.bind(path, expected)
        return path

    def _load_manifest(self):
        path = PLANS / "manifest.json"
        anchor = PLANS / "manifest.sha256"
        need(path.is_file() and anchor.is_file(), "manifest or manifest.sha256 missing")
        expected = anchor.read_text(encoding="ascii").strip()
        need(HEX.fullmatch(expected) is not None and sha(path) == expected,
             "manifest SHA-256 anchor mismatch")
        manifest = self.original.read_json(path)
        need(manifest.get("schema_version") == 1
             and manifest.get("kind") == "hop3d_readout_transfer_v1", "manifest identity")
        need(manifest.get("root") == str(ROOT), "manifest root mismatch")
        need(isinstance(manifest.get("source_root"), str)
             and PurePosixPath(manifest["source_root"]).is_absolute(), "manifest source root")
        self.manifest = manifest
        return manifest, expected

    def _verify_code_and_tools(self, manifest):
        for relative, digest in manifest["code"].items():
            self._bind_member(BUNDLE, relative, digest)
        need(self.script_sha256 == manifest.get("tools", {}).get(Path(__file__).name),
             "adapter file SHA differs from sealed manifest")
        for name, digest in manifest["tools"].items():
            self._bind_member(self.tools_dir, name, digest)
        for relative, digest in manifest.get("source_configs", {}).items():
            path = BUNDLE / relative
            self._bind(path, digest)

    def _verify_inventory(self, manifest):
        path = PLANS / "source_inventory.json"
        self._bind(path, manifest["source_inventory_sha256"])
        inventory = self.original.read_json(path)
        need(inventory.get("schema_version") == 1, "source inventory schema")
        need(inventory.get("root") == manifest["source_root"], "source inventory root")
        files = inventory.get("files")
        need(isinstance(files, dict) and len(files) >= 150, "source inventory too small")
        for relative, row in files.items():
            need(isinstance(relative, str) and relative.startswith("pointcept/")
                 and ".." not in PurePosixPath(relative).parts and "\\" not in relative,
                 "invalid inventory path")
            need(isinstance(row, dict) and isinstance(row.get("sha256"), str)
                 and HEX.fullmatch(row["sha256"]) is not None
                 and isinstance(row.get("bytes"), int) and row["bytes"] >= 0,
                 "invalid inventory row: " + relative)
            self._bind(Path(manifest["source_root"]) / relative, row["sha256"])
        self.inventory = inventory
        return inventory

    def _verify_ledger(self, manifest, inventory):
        path = PLANS / "source_ledger.json"
        self._bind(path, manifest["ledger_sha256"])
        ledger = self.original.read_json(path)
        need(ledger.get("schema_version") == 1, "ledger schema")
        need(ledger.get("source") == "HOP3D_same_protocol_reproduction", "ledger source")
        need(ledger.get("source_root") == manifest["source_root"], "ledger source root")
        need(ledger.get("teacher_control") == "no_extra_dualteacher_anchor", "ledger teacher control")
        need(ledger.get("checkpoint_tensors_loaded") is False
             and ledger.get("query_gt_read") is False, "ledger information boundary")
        entries = ledger.get("entries")
        need(isinstance(entries, dict) and set(entries) == set(manifest.get("keys", [])),
             "ledger/manifest key inventory mismatch")
        self.ledger = ledger
        return ledger

    # -- context -----------------------------------------------------------
    def load_context(self, args):
        manifest, manifest_sha = self._load_manifest()
        self._verify_code_and_tools(manifest)
        need((ROOT / "protocol_v1.md").is_file(), "protocol missing")
        self._bind(ROOT / "protocol_v1.md", manifest["protocol_sha256"])
        self._bind(PLANS / "protocol_v2_supplement.md", manifest["protocol_supplement_sha256"])
        self._bind(PLANS / "visualization_alias_evidence.json",
                   manifest["visualization_alias_evidence_sha256"])
        self._bind(PLANS / "baseline_sources.json", manifest["baseline_sources_sha256"])
        if manifest.get("equivalence_evidence_sha256"):
            self._bind(PLANS / "source_equivalence.json", manifest["equivalence_evidence_sha256"])
        self._bind(PLANS / "deploy_plan.json", manifest["deploy_plan_sha256"])
        inventory = self._verify_inventory(manifest)
        ledger = self._verify_ledger(manifest, inventory)

        key = getattr(args, "key", None)
        need(isinstance(key, str) and re.fullmatch(r"(sc200|scpp)_k[15]_r[1-5]", key),
             "invalid source key")
        need(key in ledger["entries"], "key absent from fresh ledger")
        entry = ledger["entries"][key]
        dataset = entry.get("dataset")
        need(dataset in CLASS_COUNTS, "unsupported dataset")
        classes, base = CLASS_COUNTS[dataset]
        need(key == "%s_k%d_r%d" % (dataset, entry.get("shot"), entry.get("regis"))
             and entry.get("num_classes") == classes and entry.get("num_base") == base,
             "source taxonomy mismatch")
        need(entry.get("already_completed") is False, "completed source must not be rerun")
        need(not entry.get("blocked_reason"), "registration is blocked: " + str(entry.get("blocked_reason")))
        need(entry.get("source_root") == manifest["source_root"], "entry source root")
        need(entry.get("source_model") in (None, "HOP3D"), "entry source model")
        need(entry.get("trainer_type") in ALLOWED_TRAINERS, "entry trainer type")
        need(entry.get("training_type") == TRAIN_TYPES[dataset], "entry training dataset type")
        need(entry.get("teacher_control") == "no_extra_dualteacher_anchor", "entry teacher control")
        need(entry.get("dual_teacher_strict") is False and entry.get("anchor_path") is None,
             "entry dual-teacher strict/anchor")
        need(entry.get("historical_metric_identity_pass") is True, "historical identity not verified")

        for name in ("config", "checkpoint", "support"):
            value, digest = entry.get(name + "_path"), entry.get(name + "_sha256")
            need(isinstance(value, str) and PurePosixPath(value).is_absolute()
                 and isinstance(digest, str) and HEX.fullmatch(digest) is not None,
                 "invalid %s identity" % name)
        config_posix = PurePosixPath(entry["config_path"])
        source_posix = PurePosixPath(manifest["source_root"])
        need(config_posix == source_posix or source_posix in config_posix.parents,
             "config is outside the sealed source root")
        self._bind(entry["config_path"], entry["config_sha256"])
        self._bind(entry["original_config_path"], entry["original_config_sha256"])
        self._bind(entry["checkpoint_path"], entry["checkpoint_sha256"])
        need(Path(entry["checkpoint_path"]).stat().st_size == entry["checkpoint_bytes"],
             "checkpoint byte count mismatch")
        self._bind(entry["support_path"], entry["support_sha256"])
        for relative, digest in entry["source_sha256"].items():
            need(relative in inventory["files"] and inventory["files"][relative]["sha256"] == digest,
                 "ledger source SHA differs from inventory: " + relative)
            self._bind(Path(manifest["source_root"]) / relative, digest)

        scenes = entry.get("query_scenes")
        geometry = entry.get("query_geometry")
        need(isinstance(scenes, list) and scenes and len(set(scenes)) == len(scenes),
             "invalid query scene inventory")
        need(isinstance(geometry, dict) and set(geometry) == set(scenes),
             "query geometry inventory mismatch")
        for scene in scenes:
            fields = geometry[scene]
            need(isinstance(fields, dict) and set(fields) == {"coord", "color", "normal"},
                 "query geometry fields")
            self.original.verify_geometry(entry, scene)

        resolved = self._verify_data_roots(manifest, dataset)

        stage = getattr(args, "stage", None) or "evaluate"
        need(stage in ("smoke", "support", "select", "query", "evaluate"), "invalid stage")
        gpu_value = getattr(args, "gpu", None)
        gpu = None if gpu_value in (None, "none") else int(gpu_value)
        need((gpu in (1, 7) and stage in ("smoke", "support", "query"))
             or (gpu is None and stage in ("select", "evaluate")), "stage GPU mismatch")
        seed = getattr(args, "seed", None) or SEEDS[0]
        need(seed in SEEDS and (stage == "query" or seed == SEEDS[0]), "invalid stage RNG")
        out = Path(args.out_dir).resolve()
        runs = (ROOT / "runs").resolve()
        need(out.is_absolute() and out.parent == runs and out.name.startswith(key + "_")
             and not out.exists() and not out.is_symlink(), "fresh source-specific output required")
        out.mkdir(parents=True, exist_ok=False)

        ctx = dict(entry=entry, key=key, root=ROOT, out=out, stage=stage,
                   physical_gpu=gpu, seed=seed, manifest=manifest,
                   manifest_sha256=manifest_sha, ledger_sha256=manifest["ledger_sha256"],
                   protocol_sha256=manifest["protocol_sha256"],
                   source_inventory_sha256=manifest["source_inventory_sha256"],
                   source_root=manifest["source_root"],
                   data_root_resolved=resolved,
                   bootstrap_sha256=None)
        provenance = dict(
            manifest_sha256=manifest_sha,
            ledger_sha256=manifest["ledger_sha256"],
            protocol_sha256=manifest["protocol_sha256"],
            source_inventory_sha256=manifest["source_inventory_sha256"],
            baseline_sources_sha256=manifest["baseline_sources_sha256"],
            equivalence_evidence_sha256=manifest.get("equivalence_evidence_sha256"),
            adapter_sha256=self.script_sha256,
            source_root=manifest["source_root"],
            data_root_resolved=resolved,
            stage=stage, seed=seed, physical_gpu=gpu,
            source_model="HOP3D_same_protocol_reproduction",
            official_hop3d_byte_snapshot=False,
            functional_equivalence_for_evaluation=True,
            dual_teacher_checkpoint_reuse=False,
            teacher_control="no_extra_dualteacher_anchor",
            checkpoint_path=entry["checkpoint_path"],
            checkpoint_sha256=entry["checkpoint_sha256"],
            config_path=entry["config_path"],
            config_sha256=entry["config_sha256"],
        )
        self.original.write_json(out / "hop3d_provenance.json", provenance)

        if stage in ("smoke", "support", "query"):
            boot = load_module("_hop3d_bootstrap", self.tools_dir / "bootstrap_pointcept.py")
            report = boot.bootstrap(manifest["source_root"])
            self._verify_bootstrap(report, inventory)
            self.original.write_json(out / "bootstrap.json", report)
            ctx["bootstrap_sha256"] = sha(out / "bootstrap.json")
        return ctx

    def _verify_data_roots(self, manifest, dataset):
        name = "ScanNet200" if dataset == "sc200" else "ScanNetpp"
        row = manifest["data_root_resolution"]["dataset_roots"][name]
        link, expected = Path(row["link"]), Path(row["expected"])
        need(link.is_dir(), "dataset link missing: " + str(link))
        need(link.resolve() == expected.resolve(), "dataset link resolves elsewhere: " + str(link))
        return {name: {"link": str(link.resolve()), "expected": str(expected.resolve())}}

    def _verify_bootstrap(self, report, inventory):
        need(report.get("schema_version") == 1
             and report.get("kind") == "minimal_recorded_pointcept_bootstrap", "bootstrap identity")
        need(report.get("source_root") == str(Path(self.manifest["source_root"]).resolve()),
             "bootstrap source root")
        need(report.get("config_import_custom_modules") is False, "custom imports must stay disabled")
        modules = report.get("modules")
        need(isinstance(modules, dict) and modules, "bootstrap module record")
        root = Path(self.manifest["source_root"]).resolve()
        for name, row in modules.items():
            path = Path(row["path"]).resolve()
            need(root in path.parents, "bootstrap module outside source root: " + name)
            relative = path.relative_to(root).as_posix()
            need(relative in inventory["files"], "bootstrap module absent from inventory: " + relative)
            need(inventory["files"][relative]["sha256"] == row["sha256"],
                 "bootstrap module SHA differs from inventory: " + relative)
        need("pointcept.models.default" in modules
             and "pointcept.models.point_transformer_v3.point_transformer_v3m1_base" in modules,
             "required model modules were not loaded")
        namespaces = report.get("namespace_modules", {})
        need(isinstance(namespaces, dict), "bootstrap namespace record")
        reference = (root / "pointcept").resolve()
        for name, paths in namespaces.items():
            need(isinstance(paths, list) and paths,
                 "empty Pointcept namespace path: " + name)
            for value in paths:
                path = Path(value).resolve()
                need(path == reference or reference in path.parents,
                     "Pointcept namespace outside source root: " + name)

    # -- seal --------------------------------------------------------------
    def input_identity(self, ctx):
        entry = ctx["entry"]
        return dict(
            key=ctx["key"], dataset=entry["dataset"], shot=entry["shot"], regis=entry["regis"],
            manifest_sha256=ctx["manifest_sha256"], ledger_sha256=ctx["ledger_sha256"],
            protocol_sha256=ctx["protocol_sha256"],
            source_inventory_sha256=ctx["source_inventory_sha256"],
            source_root=ctx["source_root"],
            config_path=entry["config_path"], config_sha256=entry["config_sha256"],
            original_config_path=entry["original_config_path"],
            original_config_sha256=entry["original_config_sha256"],
            checkpoint_path=entry["checkpoint_path"],
            checkpoint_sha256=entry["checkpoint_sha256"],
            checkpoint_bytes=entry["checkpoint_bytes"],
            training_type=entry["training_type"], trainer_type=entry["trainer_type"],
            teacher_control=entry["teacher_control"],
            dual_teacher_strict=False, anchor_path=None,
            support_sha256=entry["support_sha256"], source_sha256=entry["source_sha256"],
            query_inventory_sha256=entry["query_inventory_sha256"],
        )

    def seal_result(self, ctx, files, extra):
        out = Path(ctx["out"])
        if isinstance(files, dict):
            values = dict(files)
        else:
            values = {str(relative): sha(self.original._member(out, str(relative)))
                      for relative in files}
        for name in ("hop3d_provenance.json", "bootstrap.json"):
            if (out / name).is_file():
                values[name] = sha(out / name)
        need(values and "seal.json" not in values, "empty or recursive seal")
        for relative in values:
            self.original.bind(self.original._member(out, relative), values[relative])
        extra = dict(extra or {})
        extra.update(source_model="HOP3D_same_protocol_reproduction",
                     official_hop3d_byte_snapshot=False,
                     dual_teacher_checkpoint_reuse=False,
                     teacher_control="no_extra_dualteacher_anchor",
                     source_root=ctx["source_root"],
                     checkpoint_sha256=ctx["entry"]["checkpoint_sha256"],
                     config_sha256=ctx["entry"]["config_sha256"])
        result = dict(schema_version=1, status="complete", stage=ctx["stage"],
                      key=ctx["key"], seed=ctx["seed"],
                      inputs=self.input_identity(ctx), files=values, extra=extra)
        self.original.write_json(out / "seal.json", result)
        return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", required=True)
    p.add_argument("--stage", required=True, choices=("smoke", "support", "select", "query"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--gpu", type=int, choices=(1, 7), default=None)
    p.add_argument("--input-dir")
    p.add_argument("--input-seal-sha256")
    p.add_argument("--tools-dir", default=str(TOOLS))
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if args.gpu is not None else ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    need((args.gpu is None) == (args.stage == "select"),
         "select requires CPU; other stages require an explicit GPU")
    common_module = load_module("_hop3d_common", BUNDLE / "scannetpp_raw" / "common.py")
    runner = load_module("_hop3d_run", BUNDLE / "scannetpp_raw" / "run.py")
    adapter = Hop3DCommon(common_module, sha(Path(__file__)), args.tools_dir)
    runner.execute(args, adapter)
    print(json.dumps({"status": "complete", "stage": args.stage, "key": args.key,
                      "seed": args.seed, "out": args.out_dir,
                      "seal_sha256": sha(Path(args.out_dir) / "seal.json")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
