#!/usr/bin/env python
"""D2 bounded CPU development search. No model, raw query labels or heldout IO.

Fold scores are 8-class TARGET-RESTRICTED IoU proxies, not full-task IoU.
Raw MAD is fit on every non-source candidate of the fold's eight target classes.
Quota ranking pools every original point, ties by (scene, original row index).
Run with Python 3.8+ and NumPy; --skip-legacy is for tests and NEVER freezes.
"""
import argparse
from collections import Counter
from decimal import Decimal
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

sys.dont_write_bytecode = True
import numpy as np

try:
    from . import cache_development as cache
    from .evidence_solver import decode, apply_change_quota
except ImportError:
    import cache_development as cache
    from evidence_solver import decode, apply_change_quota

GRID = tuple((eta, tau) for eta in (0.5, 1.0) for tau in (0.0, math.log(1.5)))
ARMS = ("knn", "graph", "no_structure", "fixed")
MODES = ("unilateral", "bilateral", "mean_margin", "source_only")
QUOTAS = (0.005, 0.01, 0.02)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fold_classes(fold):
    require(fold in range(3), "fold must be 0, 1 or 2")
    held = np.arange(12)[np.arange(12) % 3 == fold]
    return np.setdiff1d(np.arange(12), held), held


def fit_sigma(samples, mode, fold):
    """samples: iterable of (cached evidence arrays, development targets)."""
    if mode == "source_only":
        return 1.0  # This mode never uses sigma; no synthetic evidence or grid.
    allowed, _ = fold_classes(fold)
    values = []
    for evidence, target in samples:
        keep = np.isin(target, allowed)[:, None]
        keep = keep & (evidence["candidate_classes"] != evidence["baseline"][:, None])
        values.append(evidence[mode][keep])
    values = np.concatenate(values)
    require(len(values) > 0 and np.isfinite(values).all(), "MAD population missing/nonfinite")
    return max(1e-3, float(np.median(np.abs(values - np.median(values)))))


def metrics(cm, classes):
    classes = np.asarray(classes, dtype=int)
    union = cm.sum(1) + cm.sum(0)[:12] - np.diag(cm[:, :12])
    iou = np.divide(100.0 * np.diag(cm[:, :12]), union,
                    out=np.zeros(12, dtype=float), where=union > 0)
    return dict(macro_iou=float(iou[classes].mean()), per_class_iou=iou.tolist(),
                classes_present=bool(np.all(cm.sum(1)[classes] > 0)), cm=cm.tolist())


def evaluate(rows, classes):
    """Sum confusion counts before computing IoU; rows are target, baseline, pred."""
    cm, base_cm = np.zeros((12, 57), dtype=np.int64), np.zeros((12, 57), dtype=np.int64)
    corrected = damaged = wrong_to_wrong = 0
    for target, baseline, pred in rows:
        require(target.shape == baseline.shape == pred.shape, "prediction/target shape mismatch")
        require(np.all((pred >= 0) & (pred < 57)), "prediction outside 57 classes")
        keep = np.isin(target, classes)
        y, b, p = target[keep], baseline[keep], pred[keep]
        cm += np.bincount(y * 57 + p, minlength=12 * 57).reshape(12, 57)
        base_cm += np.bincount(y * 57 + b, minlength=12 * 57).reshape(12, 57)
        corrected += int(((b != y) & (p == y)).sum())
        damaged += int(((b == y) & (p != y)).sum())
        wrong_to_wrong += int(((b != y) & (p != y) & (p != b)).sum())
    result, base = metrics(cm, classes), metrics(base_cm, classes)
    result.update(baseline=base, corrected=corrected, damaged=damaged,
                  wrong_to_wrong=wrong_to_wrong, net_corrected=corrected - damaged,
                  delta_macro_iou=result["macro_iou"] - base["macro_iou"])
    result["eligible"] = (result["classes_present"] and
                          result["delta_macro_iou"] >= -0.3 and corrected >= damaged)
    return result


def setting_tie(row):
    return (row.get("eta", row.get("config_index", 0)), -row.get("tau", 0))


def choose_fold(rows):
    eligible = [r for r in rows if r["development"]["eligible"]]
    return min(eligible, key=lambda r: (-r["development"]["macro_iou"], setting_tie(r))) if eligible else None


def modal_setting(winners):
    counts = Counter(r["param"] for r in winners)
    return min(winners, key=lambda r: (-counts[r["param"]], setting_tie(r)))["param"]


def summarize_structure(name, bank, mode, folds):
    winners = [choose_fold(rows) for rows in folds]
    failed = [i for i, w in enumerate(winners) if w is None]
    eligible = not failed
    control = mode not in ("unilateral", "bilateral")
    if control:
        winners = [w if w is not None else min(rows, key=lambda r: (-r["development"]["macro_iou"], setting_tie(r)))
                   for w, rows in zip(winners, folds)]
    return dict(name=name, bank=bank, mode=mode, eligible=eligible, retained_control=control, folds=folds,
                winners=winners, score=float(np.mean([w["development"]["macro_iou"] for w in winners])) if eligible or control else None,
                reason=None if eligible else "no safe setting in folds " + str(failed),
                control_status="ineligible_as_candidate_but_retained_as_control" if control and failed else None)


def choose_structure(structures, control=False):
    eligible = [s for s in structures if s["eligible"] or control]
    return min(eligible, key=lambda s: (-s["score"], s["mode"] == "bilateral", s["bank"] != "control")) if eligible else None


def quota_count(total, quota):
    return int(Decimal(str(quota)) * total)


def common_quota(total, candidate_changed, simple_changed):
    valid = [q for q in QUOTAS if 0 < quota_count(total, q) <= min(candidate_changed, simple_changed)]
    return max(valid) if valid else None


def eligibility_decision(candidate, simple, baselines, quota, skip_legacy=False):
    if candidate is None:
        return "stop_no_eligible_candidate"
    if skip_legacy:
        return "stop_test_only_legacy_skipped"
    if simple is None or len(baselines) != 8 or any(not s["retained_control"] for s in baselines):
        return "stop_incomplete_baselines"
    if quota is None:
        return "stop_no_common_change_quota"
    return "qualified_for_locked_validation_only"


def resource_counts(manifest):
    return {key: manifest[key] for key in ("control_nodes", "coverage_nodes", "legacy_occurrences",
            "legacy_unique_nodes", "class_unique_budgets", "scene_class_unique_budgets")}


def required_sources(extractor_code):
    old = Path(extractor_code).resolve()
    return tuple(p.resolve() for p in (Path(cache.__file__), Path(__file__).with_name("evidence_solver.py"),
                                      old / "feature_io.py", old / "joint_solver.py", Path(__file__)))


def verify_source_hashes(hashes, required=()):
    require(isinstance(hashes, dict) and bool(hashes), "source hashes must not be empty")
    normalized = {}
    for name, digest in hashes.items():
        path = Path(name)
        require(path.is_absolute() and path.is_file(), "source must be an existing absolute path: " + name)
        key = str(path.resolve())
        require(key not in normalized or normalized[key] == digest, "conflicting source aliases: " + name)
        require(cache.sha256_file(path) == digest, "source changed: " + name)
        normalized[key] = digest
    require({str(Path(p).resolve()) for p in required} <= set(normalized), "missing required source hashes")
    return normalized


def import_legacy(path):
    spec = importlib.util.spec_from_file_location("d2_frozen_joint_solver", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Search:
    def __init__(self, args):
        self.args = args
        self.root, self.bank, self.out = map(Path, (args.cache_dir, args.bank_dir, args.out_dir))
        self.started, self.cpu_started = time.monotonic(), time.process_time()
        self.pred_hashes, self.timings, self._targets = {}, [], {}
        self.input_hashes = {}

    def progress(self, phase, index, total, scene):
        require(time.monotonic() - self.started < self.args.wall_budget_seconds, "CPU wall budget exhausted")
        cache.atomic_json(self.out / "progress.json", dict(phase=phase, index=index, total=total,
                          scene=scene, elapsed_seconds=time.monotonic() - self.started))

    def verify(self):
        self.run = cache.read_json(self.root / "run.json")
        self.manifest = cache.read_json(self.bank / "manifest.json")
        self.plan = cache.read_json(self.args.split_plan)
        identity = self.run["identity"]
        require(self.run["status"] == "completed" and identity["partition"] == "development"
                and identity["split"] == "train", "only completed development/train caches allowed")
        require(cache.sha256_json(identity) == self.run["identity_sha256"], "cache identity hash mismatch")
        require(self.manifest["status"] == "completed", "bank incomplete")
        old = cache.read_json(self.manifest["old_manifest_path"])
        require(cache.sha256_file(self.manifest["old_manifest_path"]) == self.manifest["old_manifest_sha256"], "OLD manifest hash mismatch")
        rows = cache.validate_split(self.plan, old, "development")
        require(rows == identity["scenes"], "development scene list differs from split plan")
        require(isinstance(identity["seed"], int) and not isinstance(identity["seed"], bool), "cache seed must be an integer")
        self.scenes, self.seed = [r["scene"] for r in rows], identity["seed"]
        self.locked = [r["scene"] for r in self.plan["partitions"]["locked_validation"]["selected"]]
        for key, path in (("bank_manifest_sha256", self.bank / "manifest.json"), ("split_plan_sha256", self.args.split_plan)):
            require(identity[key] == cache.sha256_file(path), key + " mismatch")
        require(identity["model_sha256"] == self.manifest["model_sha256_after"] == self.manifest["model_sha256_before"]
                == self.run["model_sha256_before"] == self.run["model_sha256_after"], "model state mismatch")
        required = required_sources(self.args.extractor_code)
        self.source_hashes = verify_source_hashes(identity["source_sha256"], required[:-1])
        for bank in ("control", "coverage", "legacy"):
            require(cache.sha256_file(self.bank / (bank + "_memory.npz")) == self.manifest[bank + "_memory_sha256"], "bank artifact changed")
        require(set(self.run["scene_commit_sha256"]) == set(self.scenes), "cache must contain exactly development scenes")
        for row in rows:
            require(row["scene"][:9] not in {s[:9] for s in self.locked}, "development overlaps locked scene")
        budget = self.run["support_budget"]
        require(budget["same_support_budget"] is True, "support budgets differ")
        counts = [self.manifest["class_unique_budgets"][str(i)] for i in range(57)]
        require(all(budget["class_point_counts"][b] == counts and sum(counts) == self.manifest[b + "_nodes"]
                    for b in ("control", "coverage")), "actual node budgets mismatch")
        self.commits = {}
        for i, scene in enumerate(self.scenes):
            self.progress("verify", i, len(self.scenes), scene)
            folder = self.root / "scenes" / scene
            require(cache.sha256_file(folder / "commit.json") == self.run["scene_commit_sha256"][scene], "scene commit changed")
            record = cache.read_json(folder / "commit.json")
            require(record["status"] == "committed" and record["identity_sha256"] == self.run["identity_sha256"]
                    and record["scene"] == scene and record["physical_room"] == scene[:9], "scene commit identity mismatch")
            require(set(record["evaluator_files"]) == {"evaluator/targets_" + scene + ".npz"}, "unexpected evaluator path")
            cache.verify_hashes(folder, record["files"])
            cache.verify_hashes(self.root, record["evaluator_files"])
            self.commits[scene] = record
            self.input_hashes[str(folder / "commit.json")] = self.run["scene_commit_sha256"][scene]
            self.input_hashes.update({str(folder / p): h for p, h in record["files"].items()})
            self.input_hashes.update({str(self.root / p): h for p, h in record["evaluator_files"].items()})
        self.grid_path = Path(self.args.extractor_code) / "dev_candidates.json"
        self.oldgrid = cache.read_json(self.grid_path)["candidates"]
        require(len(self.oldgrid) == 4 and len({r["name"] for r in self.oldgrid}) == 4, "legacy requires exactly four original configs")
        for row in self.oldgrid:
            require(Path(row["name"]).name == row["name"] and row["name"] not in (".", ".."), "invalid config name")
            require("arms" not in row["settings"] and "debug" not in row["settings"], "legacy config overrides protocol")
        self.source_hashes.update({str(p.resolve()): cache.sha256_file(p) for p in (required[-1], self.grid_path)})
        self.code_hashes = dict(self.source_hashes)
        self.input_hashes.update(self.code_hashes)
        self.input_hashes.update({str(p): cache.sha256_file(p) for p in
                                 (self.root / "run.json", self.bank / "manifest.json", Path(self.args.split_plan))})
        self.input_hashes.update({str(self.bank / (b + "_memory.npz")): self.manifest[b + "_memory_sha256"]
                                 for b in ("control", "coverage", "legacy")})

    def evidence(self, scene, bank):
        folder = self.root / "scenes" / scene
        receipt = cache.read_json(folder / ("evidence_" + bank + ".json"))
        arrays = cache.load_npz(folder / ("evidence_" + bank + ".npz"))
        baseline = cache.load_npz(folder / "predictions.npz")["baseline"]
        require(receipt["npz_sha256"] == self.commits[scene]["files"]["evidence_" + bank + ".npz"], "evidence receipt mismatch")
        result = dict(arrays=arrays, metadata=receipt["metadata"])
        cache.validate_evidence(result, baseline)
        return result

    def targets(self, scene):
        if scene in self._targets:
            return self._targets[scene]
        value = cache.load_npz(self.root / "evaluator" / ("targets_" + scene + ".npz"))
        baseline = cache.load_npz(self.root / "scenes" / scene / "predictions.npz")
        require(np.array_equal(value["point_id"], baseline["point_id"]), "target identity mismatch")
        y = value["target"]
        require(y.shape == baseline["baseline"].shape and y.dtype.kind in "iu" and np.all((y >= -1) & (y < 12)), "only legal base targets allowed")
        record = self.commits[scene]
        require(record["n_points"] == len(y), "committed point count mismatch")
        self._targets[scene] = (y.astype(np.int64), baseline["baseline"])
        return self._targets[scene]

    def save(self, name, param, scene, point_id, result, baseline):
        path = self.out / "candidates" / name / param / (scene + ".npz")
        changed = result["predictions"] != baseline
        accepted = result.get("accepted", changed)
        values = dict(point_id=point_id, predictions=result["predictions"].astype(np.int16),
                      changed=changed, accepted=accepted, seed=np.asarray(self.seed), scene=np.asarray(scene))
        if "score_for_quota" in result:
            values["score_for_quota"] = result["score_for_quota"]
        self.pred_hashes[str(path.relative_to(self.out))] = cache.atomic_npz(path, values)
        self.timings.append(dict(name=name, param=param, scene=scene,
                            timings=result.get("timings", {}), diagnostics=result.get("diagnostics", {})))

    def predict_new(self):
        self.scales = {}
        for bank in ("control", "coverage"):
            samples = []
            for i, scene in enumerate(self.scenes):
                self.progress("MAD_" + bank, i, len(self.scenes), scene)
                evidence = self.evidence(scene, bank)["arrays"]
                # Keep only N x 6 arrays for MAD; no query features or dense scores.
                samples.append(({k: evidence[k] for k in ("candidate_classes", "baseline", "unilateral", "bilateral", "mean_margin")}, self.targets(scene)[0]))
            for mode in MODES:
                self.scales[bank + "_" + mode] = [fit_sigma(samples, mode, fold) for fold in range(3)]
            del samples
            for i, scene in enumerate(self.scenes):
                self.progress("decode_" + bank, i, len(self.scenes), scene)
                query = cache.load_npz(self.root / "scenes" / scene / "query.npz")
                cache.validate_query(query)
                evidence = self.evidence(scene, bank)
                require(np.array_equal(evidence["arrays"]["baseline"], query["prob"].argmax(1)), "baseline must be exact prob.argmax")
                for mode in MODES:
                    name = bank + "_" + mode
                    for sigma in sorted(set(self.scales[name])):
                        for j, (eta, tau) in enumerate(GRID):
                            result = decode(query["prob"], evidence, mode, eta=eta, tau=tau, sigma=sigma)
                            for fold, fold_sigma in enumerate(self.scales[name]):
                                if fold_sigma == sigma:
                                    self.save(name, "p%d_fold%d" % (j, fold), scene, query["point_id"], result, evidence["arrays"]["baseline"])

    def predict_legacy(self):
        if self.args.skip_legacy:
            return
        solver = import_legacy(Path(self.args.extractor_code) / "joint_solver.py")
        memory = cache.load_npz(self.bank / "legacy_memory.npz")
        require(len(memory["label"]) == self.manifest["legacy_occurrences"], "legacy node budget mismatch")
        for i, scene in enumerate(self.scenes):
            query = cache.load_npz(self.root / "scenes" / scene / "query.npz")
            baseline = query["prob"].argmax(1)
            for j, row in enumerate(self.oldgrid):
                self.progress("legacy_" + row["name"], i * 4 + j, len(self.scenes) * 4, scene)
                cfg = dict(row["settings"], arms=list(ARMS), debug=False)
                start, cpu = time.monotonic(), time.process_time()
                result = solver.infer_variants(query["coord"], query["feat"], query["prob"], memory, cfg, device="cpu")
                self.timings.append(dict(scene=scene, config=row["name"], shared_wall_seconds=time.monotonic() - start,
                                         shared_cpu_seconds=time.process_time() - cpu, checks=result["checks"]))
                for arm in ARMS:
                    self.save("legacy_" + arm, row["name"], scene, query["point_id"],
                              dict(predictions=result["predictions"][arm], accepted=result["accept_masks"][arm], timings=result["timings"][arm], diagnostics=result["diagnostics"][arm]), baseline)

    def evaluate_saved(self, name, param, classes):
        def rows():
            for i, scene in enumerate(self.scenes):
                self.progress("evaluate_" + name, i, len(self.scenes), scene)
                pred = cache.load_npz(self.out / "candidates" / name / param / (scene + ".npz"))
                target, baseline = self.targets(scene)  # prediction artifact exists before evaluator reads GT
                require(np.array_equal(pred["point_id"], np.arange(len(target))), "prediction identity mismatch")
                yield target, baseline, pred["predictions"].astype(np.int64)
        return evaluate(rows(), classes)

    def select(self):
        structures = []
        names = [(b + "_" + m, b, m) for b in ("control", "coverage") for m in MODES]
        if not self.args.skip_legacy:
            names += [("legacy_" + a, "legacy", a) for a in ARMS]
        for name, bank, mode in names:
            folds = []
            for fold in range(3):
                allowed, held = fold_classes(fold)
                settings = [dict(param="p%d" % j, eta=e, tau=t, sigma=self.scales[name][fold]) for j, (e, t) in enumerate(GRID)] if bank != "legacy" else [dict(param=r["name"], config_index=j) for j, r in enumerate(self.oldgrid)]
                for row in settings:
                    suffix = row["param"] + ("_fold%d" % fold if bank != "legacy" else "")
                    row["development"] = self.evaluate_saved(name, suffix, allowed)
                    row["held4_diagnostic"] = self.evaluate_saved(name, suffix, held)
                folds.append(settings)
            structures.append(summarize_structure(name, bank, mode, folds))
        return structures

    def freeze_outputs(self, structures):
        outputs = {}
        for structure in structures:
            if not structure["eligible"] and not structure["retained_control"]:
                continue
            name, bank, mode = (structure[k] for k in ("name", "bank", "mode"))
            param = modal_setting(structure["winners"])
            selected = next(r for r in structure["winners"] if r["param"] == param)
            config = dict(param=param, bank=bank, mode=mode)
            if bank != "legacy":
                config.update(eta=selected["eta"], tau=selected["tau"], sigma=float(np.median(self.scales[name])))
                for i, scene in enumerate(self.scenes):
                    self.progress("freeze_decode_" + name, i, len(self.scenes), scene)
                    query = cache.load_npz(self.root / "scenes" / scene / "query.npz")
                    evidence = self.evidence(scene, bank)
                    result = decode(query["prob"], evidence, mode, eta=config["eta"], tau=config["tau"], sigma=config["sigma"])
                    self.save(name, "frozen", scene, query["point_id"], result, evidence["arrays"]["baseline"])
                storage = "frozen"
            else:
                config["settings"] = dict(self.oldgrid[selected["config_index"]]["settings"], arms=list(ARMS), debug=False)
                storage = param
            scores = self.evaluate_saved(name, storage, np.arange(12))
            cm, bcm = np.asarray(scores["cm"]), np.asarray(scores["baseline"]["cm"])
            safety = []
            for fold in range(3):
                a, b = fold_classes(fold)
                hms = []
                for matrix in (cm, bcm):
                    x, y = metrics(matrix, a)["macro_iou"], metrics(matrix, b)["macro_iou"]
                    hms.append(2 * x * y / (x + y) if x + y else 0.0)
                safety.append(dict(fold=fold, hm=hms[0], baseline_hm=hms[1], delta=hms[0] - hms[1]))
            outputs[name] = dict(config=config, prediction_param=storage, base12=scores, base_group_safety=safety)
        return outputs

    def quota(self, candidate, simple, outputs):
        if candidate is None or simple is None:
            return None, {}
        pools, baseline = {}, []
        for structure in (candidate, simple):
            name = structure["name"]
            pools[name] = [cache.load_npz(self.out / "candidates" / name / outputs[name]["prediction_param"] / (s + ".npz")) for s in sorted(self.scenes)]
        for scene in sorted(self.scenes):
            baseline.append(cache.load_npz(self.root / "scenes" / scene / "predictions.npz")["baseline"])
        base = np.concatenate(baseline)
        counts = {n: sum(int(p["changed"].sum()) for p in parts) for n, parts in pools.items()}
        quota = common_quota(len(base), counts[candidate["name"]], counts[simple["name"]])
        report = dict(scope="all_development_points_global_pool", total_points=len(base), changed=counts,
                      primary=quota, target_count=quota_count(len(base), quota) if quota else None,
                      reachable={str(q): all(0 < quota_count(len(base), q) <= n for n in counts.values()) for q in QUOTAS})
        if quota is not None:
            for name, parts in pools.items():
                pred, score = (np.concatenate([p[k] for p in parts]) for k in ("predictions", "score_for_quota"))
                matched = apply_change_quota(pred, base, score, quota, point_id=np.arange(len(base)))
                require(int(matched["changed"].sum()) == quota_count(len(base), quota), "quota implementation mismatch")
                offset = 0
                for scene, part in zip(sorted(self.scenes), parts):
                    n = len(part["point_id"])
                    result = {k: matched[k][offset:offset + n] for k in ("predictions", "score_for_quota")}
                    self.save(name, "matched_quota", scene, part["point_id"], result, base[offset:offset + n])
                    offset += n
                report[name] = self.evaluate_saved(name, "matched_quota", np.arange(12))
        return quota, report

    def execute(self):
        self.verify()
        self.predict_new()
        self.predict_legacy()
        structures = self.select()
        candidate = choose_structure([s for s in structures if s["mode"] in ("unilateral", "bilateral")])
        simple = choose_structure([s for s in structures if s["mode"] == "mean_margin"], control=True)
        baselines = [s for s in structures if s["mode"] not in ("unilateral", "bilateral")]
        outputs = self.freeze_outputs(([candidate] if candidate else []) + baselines)
        quota, quota_report = self.quota(candidate, simple, outputs)
        decision = eligibility_decision(candidate, simple, baselines, quota, self.args.skip_legacy)
        identity = self.run["identity"]
        summary = dict(status="completed", decision=decision, eligible=decision == "qualified_for_locked_validation_only",
                       unlock_locked_validation=decision == "qualified_for_locked_validation_only", method_success=False,
                       selected_candidate=candidate["name"] if candidate else None, best_strong_simple=simple["name"] if simple else None,
                       structures=structures, frozen_outputs=outputs, quota=quota_report, resources=resource_counts(self.manifest),
                       scenes=self.scenes, seed=identity["seed"], seeds=[identity["seed"]], locked_validation_scenes=self.locked,
                       bank_manifest_sha256=identity["bank_manifest_sha256"], split_plan_sha256=identity["split_plan_sha256"],
                       cache_run_sha256=cache.sha256_file(self.root / "run.json"), model_sha256=identity["model_sha256"],
                       reasons=[s["name"] + ": " + s["reason"] for s in structures if s["reason"]],
                       control_complete=not self.args.skip_legacy and len(baselines) == 8,
                       source_sha256=self.source_hashes, resource_sha256=identity.get("resource_sha256", {}),
                       scene_commit_sha256=self.run.get("scene_commit_sha256", {}),
                       code_sha256=self.code_hashes, prediction_sha256=self.pred_hashes, timings=self.timings,
                       definitions=dict(fold_score="8-class target-restricted macro IoU selection proxy; cumulative CM, percent units",
                         mad="max(1e-3, median(abs(e-median(e)))); non-source candidates; eight allowed target classes only",
                         final_groups="base-group safety; all 12 legal base target rows; not unseen-class validation",
                         quota="floor(total original points * quota); descending score, then scene ascending and original index ascending; no rejected point promoted",
                         accepted="new point-level changed; legacy original solver accept_masks", tie="eta ascending then tau descending; legacy original config order",
                         controls="each fold selects eligible best, otherwise unrestricted development best; retain actual predictions even when unsafe",
                         quota_lock="primary quota immutable in locked validation; unreachable means insufficient evidence, no fallback",
                         gate="D2 qualifies only for locked validation; D3 and formal performance gates remain untested",
                         cap=math.log(3), source_only_sigma="unused fixed 1", legacy="B1 knn, B2 graph, B3 no_structure, B4 fixed; fresh shared features"))
        # Always report the exact shared baseline over ALL legal base points.
        summary["baseline_base12"] = evaluate(((y, b, b) for y, b in (self.targets(s) for s in self.scenes)), np.arange(12))
        required = required_sources(self.args.extractor_code)
        verify_source_hashes(self.source_hashes, required)
        verify_source_hashes(self.code_hashes, required)
        require(self.source_hashes == self.code_hashes, "freeze source/code hashes must match")
        for path, digest in self.input_hashes.items():
            require(cache.sha256_file(path) == digest, "input changed during selection: " + path)
        self.progress("finalize", len(self.scenes), len(self.scenes), None)
        summary.update(wall_seconds=time.monotonic() - self.started, cpu_seconds=time.process_time() - self.cpu_started)
        if decision == "stop_no_common_change_quota":
            summary["reasons"].append("Selected candidate and best strong simple cannot both reach any fixed development quota")
        cache.atomic_json(self.out / "summary.json", summary)
        if summary["eligible"]:
            freeze = dict(summary, status="frozen", configs={n: v["config"] for n, v in outputs.items()})
            cache.verify_freeze(freeze, identity["bank_manifest_sha256"], identity["split_plan_sha256"],
                                identity["model_sha256"], self.locked, identity["seed"], self.source_hashes)
            with (self.out / "frozen.json").open("x", encoding="utf-8") as stream:
                json.dump(freeze, stream, ensure_ascii=False, indent=2, allow_nan=False)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache-dir", "bank-dir", "split-plan", "out-dir", "extractor-code"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--skip-legacy", action="store_true", help="test only: cannot produce frozen.json")
    parser.add_argument("--wall-budget-seconds", type=float, default=7200,
                        help="CPU wall bound checked at scene/config boundaries, default 7200")
    args = parser.parse_args(argv)
    require(math.isfinite(args.wall_budget_seconds) and 0 < args.wall_budget_seconds <= 7200, "invalid CPU wall budget")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "refuse overwrite: OUT must be empty (including no frozen.json)")
    search = Search(args)
    with (out / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(status="running", started_unix=time.time(), device="cpu", stage="selection"), stream)
    def expire():
        if (out / "frozen.json").exists():
            (out / "frozen.json").unlink()
        cache.atomic_json(out / "run.json", dict(status="failed", decision="stop_cpu_budget_exhausted",
                          unlock_locked_validation=False, wall_seconds=time.monotonic() - search.started))
        os._exit(2)  # Bound even one slow legacy config; only this CPU worker.
    watchdog = threading.Timer(args.wall_budget_seconds, expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        summary = search.execute()
        watchdog.cancel()
        cache.atomic_json(out / "run.json", dict(status="completed", decision=summary["decision"],
                          frozen_path=str(out / "frozen.json") if summary["eligible"] else None,
                          summary_path=str(out / "summary.json"),
                          summary={k: summary[k] for k in ("decision", "baseline_base12", "selected_candidate", "best_strong_simple", "quota") if k in summary},
                          cpu_seconds=summary["cpu_seconds"], wall_seconds=summary["wall_seconds"]))
        cache.atomic_json(out / "progress.json", dict(phase="completed", index=len(search.scenes), total=len(search.scenes), scene=None))
        print(summary["decision"])
        return 0
    except Exception as error:
        if (out / "frozen.json").exists():
            (out / "frozen.json").unlink()
        cache.atomic_json(out / "run.json", dict(status="failed", decision="stop_execution_error",
                          unlock_locked_validation=False, error=str(error), wall_seconds=time.monotonic() - search.started))
        raise
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    sys.exit(main())
