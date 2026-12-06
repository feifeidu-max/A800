"""CPU-only D2 selection tests. All synthetic artifacts live in TemporaryDirectory."""
import ast
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np

try:
    from . import select_development as selection
    from . import evidence_solver as solver
except ImportError:
    import select_development as selection
    import evidence_solver as solver

cache = selection.cache


def extractor_fixture():
    default = Path(__file__).resolve().parent.parent / "joint_inference"
    directory = Path(os.environ.get("SELECTIVE_EXTRACTOR_CODE", str(default))).resolve()
    for name in ("joint_solver.py", "feature_io.py", "dev_candidates.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError("Missing OLD code fixture; set SELECTIVE_EXTRACTOR_CODE: " + str(directory / name))
    return directory


def source_fixture(directory):
    paths = selection.required_sources(directory) + (directory / "dev_candidates.json",)
    return {str(path): cache.sha256_file(path) for path in paths}


def option(param="p0", eta=0.5, tau=0.0, score=50.0, eligible=True):
    return dict(param=param, eta=eta, tau=tau,
                development=dict(macro_iou=score, eligible=eligible))


def evidence_fixture(n=24):
    labels = np.arange(n, dtype=np.int64) % 12
    baseline = labels.copy()
    baseline[::6] = (baseline[::6] + 1) % 12
    prob = np.full((n, 57), 0.001, dtype=np.float32)
    prob[np.arange(n), baseline] = 0.50
    prob[np.arange(n)[::6], labels[::6]] = 0.44
    prob /= prob.sum(axis=1, keepdims=True)
    classes = np.asarray([[int(b)] + [j for j in range(57) if j != b][:5] for b in baseline], dtype=np.int64)
    for i in range(n):
        if labels[i] not in classes[i]:
            classes[i, -1] = labels[i]
    own = classes == baseline[:, None]
    values = np.full((n, 6), -0.2, dtype=np.float32)
    values[(classes == labels[:, None]) & ~own] = 0.5
    values[own] = 0
    arrays = dict(candidate_classes=classes, bilateral=values.copy(), unilateral=values.copy(),
                  mean_margin=values.copy(), baseline=baseline,
                  candidate_room_counts=np.full((n, 6), 2, dtype=np.int32),
                  available=np.ones((n, 6), dtype=np.bool_), class_scores=np.zeros((n, 57), dtype=np.float32))
    metadata = dict(format_version=1, num_classes=57, num_base=12, class_room_counts=[2] * 57,
                    missing_classes=[], timings={})
    return prob, dict(arrays=arrays, metadata=metadata), labels


class SelectionTests(unittest.TestCase):
    def test_grid_and_python38_syntax(self):
        self.assertEqual(len(selection.GRID), 4)
        for name in ("select_development.py", "test_selection.py"):
            ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"), feature_version=(3, 8))

    def test_raw_mad_eight_classes_and_non_source_only(self):
        _, evidence, labels = evidence_fixture()
        arrays = evidence["arrays"]
        arrays["bilateral"][:] = np.arange(144, dtype=np.float32).reshape(24, 6)
        allowed, held = selection.fold_classes(0)
        mask = np.isin(labels, allowed)[:, None] & (arrays["candidate_classes"] != arrays["baseline"][:, None])
        values = arrays["bilateral"][mask]
        expected = np.median(np.abs(values - np.median(values)))
        sigma = selection.fit_sigma([(arrays, labels)], "bilateral", 0)
        self.assertEqual(sigma, expected)  # deliberately no Gaussian 1.4826 factor
        arrays["bilateral"][np.isin(labels, held)] = 10000000
        arrays["bilateral"][arrays["candidate_classes"] == arrays["baseline"][:, None]] = -10000000
        self.assertEqual(selection.fit_sigma([(arrays, labels)], "bilateral", 0), sigma)
        arrays["bilateral"].fill(2)
        self.assertEqual(selection.fit_sigma([(arrays, labels)], "bilateral", 0), 1e-3)

    def test_held_labels_do_not_change_fold_selection(self):
        prob, evidence, labels = evidence_fixture(240)
        allowed, held = selection.fold_classes(1)
        altered = labels.copy()
        mask = np.isin(labels, held)
        altered[mask] = held[(np.searchsorted(held, labels[mask]) + 1) % 4]
        winners = []
        for targets in (labels, altered):
            sigma = selection.fit_sigma([(evidence["arrays"], targets)], "bilateral", 1)
            rows = []
            for j, (eta, tau) in enumerate(selection.GRID):
                result = solver.decode(prob, evidence, eta=eta, tau=tau, sigma=sigma)
                rows.append(dict(param="p%d" % j, eta=eta, tau=tau, sigma=sigma,
                                 development=selection.evaluate([(targets, evidence["arrays"]["baseline"], result["predictions"])], allowed)))
            winners.append(selection.choose_fold(rows))
        self.assertEqual(winners[0], winners[1])
        self.assertIsNotNone(winners[0])

    def test_cm_accumulates_counts_before_iou(self):
        a = (np.array([0]), np.array([0]), np.array([0]))
        b = (np.zeros(9, dtype=int), np.zeros(9, dtype=int), np.ones(9, dtype=int))
        result = selection.evaluate([a, b], [0])
        self.assertEqual(result["macro_iou"], 10.0)
        self.assertEqual(result["baseline"]["macro_iou"], 100.0)
        self.assertEqual(result["damaged"], 9)
        self.assertFalse(result["eligible"])
        self.assertEqual(sum(map(sum, result["cm"])), 10)

    def test_safety_net_corrections_and_competition(self):
        y = np.array([0, 0, 1, 1, -1])
        b = np.array([0, 2, 1, 2, 0])
        p = np.array([56, 0, 3, 4, 1])
        result = selection.evaluate([(y, b, p)], [0, 1])
        self.assertEqual((result["corrected"], result["damaged"], result["wrong_to_wrong"]), (1, 2, 1))
        self.assertEqual(result["cm"][0][56], 1)
        self.assertFalse(result["eligible"])

    def test_vote_and_score_ties(self):
        low = option("p1", 0.5, np.log(1.5))
        high = option("p2", 1, 0)
        small_tau = option("p0", 0.5, 0)
        self.assertEqual(selection.modal_setting([high, small_tau, low]), "p1")
        self.assertEqual(selection.modal_setting([high, high, low]), "p2")
        self.assertEqual(selection.choose_fold([high, small_tau, low])["param"], "p1")
        bad = option("bad", score=99, eligible=False)
        self.assertEqual(selection.choose_fold([bad, low])["param"], "p1")

    def test_structure_only_uses_development_and_simplicity(self):
        structures = []
        for bank, mode in (("coverage", "bilateral"), ("control", "bilateral"), ("coverage", "unilateral"), ("control", "unilateral")):
            row = option()
            row["held4_diagnostic"] = dict(macro_iou=100 if bank == "coverage" else 0)
            structures.append(selection.summarize_structure(bank + mode, bank, mode, [[deepcopy(row)] for _ in range(3)]))
        self.assertEqual(selection.choose_structure(structures)["name"], "controlunilateral")
        structures[0]["score"] = 50.1
        self.assertEqual(selection.choose_structure(structures)["name"], "coveragebilateral")

    def test_bad_control_retained_without_relaxing_new_candidate(self):
        folds = [[option(eligible=False, score=20), option("p2", 1, 0, score=21, eligible=False)] for _ in range(3)]
        control = selection.summarize_structure("legacy_graph", "legacy", "graph", folds)
        self.assertFalse(control["eligible"])
        self.assertEqual(control["control_status"], "ineligible_as_candidate_but_retained_as_control")
        self.assertEqual(selection.modal_setting(control["winners"]), "p2")
        candidate = selection.summarize_structure("control_bilateral", "control", "bilateral", folds)
        self.assertIsNone(selection.choose_structure([candidate]))
        self.assertEqual(selection.eligibility_decision(None, control, [control] * 8, 0.01), "stop_no_eligible_candidate")
        self.assertEqual(selection.eligibility_decision({}, control, [control] * 8, 0.01), "qualified_for_locked_validation_only")

    def test_quota_is_reachability_only_and_no_fallback_after_failure(self):
        self.assertEqual(selection.common_quota(10000, 230, 110), 0.01)
        self.assertEqual(selection.common_quota(10000, 250, 210), 0.02)
        self.assertIsNone(selection.common_quota(10000, 49, 300))
        controls = [dict(retained_control=True)] * 8
        self.assertEqual(selection.eligibility_decision({}, {}, controls, None), "stop_no_common_change_quota")
        self.assertEqual(selection.eligibility_decision({}, {}, controls, 0.02, True), "stop_test_only_legacy_skipped")
        self.assertEqual(selection.eligibility_decision({}, {}, controls[:-1], 0.02), "stop_incomplete_baselines")
        self.assertEqual(selection.quota_count(2900, 0.01), 29)
        pred, base = np.ones(1000, dtype=np.int64), np.zeros(1000, dtype=np.int64)
        result = solver.apply_change_quota(pred, base, np.ones(1000), 0.005, point_id=np.arange(1000))
        self.assertEqual(np.flatnonzero(result["changed"]).tolist(), list(range(5)))

    def test_resource_numbers_come_from_manifest(self):
        manifest = dict(control_nodes=9, coverage_nodes=9, legacy_occurrences=11, legacy_unique_nodes=9,
                        class_unique_budgets={"0": 9}, scene_class_unique_budgets={"s": {"0": 9}})
        self.assertEqual(selection.resource_counts(manifest), manifest)
        manifest["control_nodes"] = 7
        self.assertEqual(selection.resource_counts(manifest)["control_nodes"], 7)


class SourceBindingTests(unittest.TestCase):
    def test_extractor_fixture_environment_and_missing_is_failure(self):
        actual = extractor_fixture()
        with patch.dict(os.environ, {"SELECTIVE_EXTRACTOR_CODE": str(actual)}):
            self.assertEqual(extractor_fixture(), actual)
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"SELECTIVE_EXTRACTOR_CODE": directory}):
                with self.assertRaisesRegex(FileNotFoundError, "SELECTIVE_EXTRACTOR_CODE"):
                    extractor_fixture()

    def test_freeze_rejects_every_required_source_drift_and_bad_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for source in selection.required_sources(extractor_fixture()):
                path = Path(directory) / source.name
                path.write_bytes(source.read_bytes())
                paths.append(path.resolve())
            sources = {str(path): cache.sha256_file(path) for path in paths}
            frozen = dict(status="frozen", eligible=True, unlock_locked_validation=True,
                          decision="qualified_for_locked_validation_only", seed=42, seeds=[42],
                          bank_manifest_sha256="bank", split_plan_sha256="plan", model_sha256="model",
                          locked_validation_scenes=["scene9000_00"], source_sha256=dict(sources), code_sha256=dict(sources))

            def verify(value):
                return cache.verify_freeze(value, "bank", "plan", "model", ["scene9000_00"], 42, sources)

            verify(frozen)
            for path in paths:
                with self.subTest(changed_source=path.name):
                    original = path.read_bytes()
                    try:
                        path.write_bytes(original + b"# synthetic code drift\n")
                        with self.assertRaisesRegex(ValueError, "hash mismatch"):
                            verify(frozen)
                        with self.assertRaisesRegex(ValueError, "source changed"):
                            selection.verify_source_hashes(sources, paths)
                    finally:
                        path.write_bytes(original)
            for key, value in (("seed", 43), ("seed", True), ("seeds", [43]),
                               ("source_sha256", {}), ("code_sha256", {})):
                with self.subTest(field=key, value=value):
                    invalid = dict(frozen, **{key: value})
                    with self.assertRaises(ValueError):
                        verify(invalid)
            invalid = deepcopy(frozen)
            absent = str(paths[-1])
            del invalid["source_sha256"][absent]
            del invalid["code_sha256"][absent]
            with self.assertRaisesRegex(ValueError, "does not bind current source"):
                verify(invalid)

    def test_selection_rejects_empty_relative_and_missing_source_inventories(self):
        required = selection.required_sources(extractor_fixture())
        sources = {str(path): cache.sha256_file(path) for path in required}
        self.assertEqual(selection.verify_source_hashes(sources, required), sources)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            selection.verify_source_hashes({}, required)
        with self.assertRaisesRegex(ValueError, "absolute path"):
            selection.verify_source_hashes({"select_development.py": sources[str(required[-1])]}, required)
        for missing in required:
            with self.subTest(missing_source=missing.name):
                reduced = {name: digest for name, digest in sources.items() if name != str(missing)}
                with self.assertRaisesRegex(ValueError, "missing required source hashes"):
                    selection.verify_source_hashes(reduced, required)


class ArtifactTests(unittest.TestCase):
    def make_search(self, directory, skip=True):
        root = Path(directory)
        args = SimpleNamespace(cache_dir=str(root / "cache"), bank_dir=str(root / "bank"),
                               out_dir=str(root / "out"), split_plan=str(root / "plan.json"),
                               extractor_code=str(extractor_fixture()), skip_legacy=skip, wall_budget_seconds=60)
        search = selection.Search(args)
        search.out.mkdir()
        search.scenes, search.locked, search.seed = ["scene0001_00"], ["scene9000_00"], 42
        search.source_hashes = source_fixture(Path(args.extractor_code))
        search.code_hashes = dict(search.source_hashes)
        search.run = dict(identity=dict(bank_manifest_sha256="bank", split_plan_sha256="plan", model_sha256="model",
                                        seed=42, source_sha256=dict(search.source_hashes)))
        search.manifest = dict(control_nodes=57, coverage_nodes=57, legacy_occurrences=60, legacy_unique_nodes=57,
                               class_unique_budgets={str(i): 1 for i in range(57)}, scene_class_unique_budgets={})
        search.oldgrid = [dict(name="c%d" % i, settings={}) for i in range(4)]
        prob, evidence, labels = evidence_fixture(240)
        scene = search.scenes[0]
        folder = search.root / "scenes" / scene
        ids = np.arange(len(prob))
        cache.atomic_npz(folder / "query.npz", dict(point_id=ids, coord=np.zeros((240, 3), dtype=np.float32),
                                                     feat=np.zeros((240, 256), dtype=np.float32), prob=prob))
        cache.atomic_npz(folder / "predictions.npz", dict(point_id=ids, baseline=evidence["arrays"]["baseline"]))
        cache.atomic_npz(search.root / "evaluator" / ("targets_" + scene + ".npz"), dict(point_id=ids, target=labels))
        files = {}
        for bank in ("control", "coverage"):
            name = "evidence_" + bank + ".npz"
            files[name] = cache.atomic_npz(folder / name, evidence["arrays"])
            cache.atomic_json(folder / ("evidence_" + bank + ".json"), dict(metadata=evidence["metadata"], npz_sha256=files[name]))
        search.commits = {scene: dict(files=files, n_points=240)}
        cache.atomic_json(search.root / "run.json", search.run)
        return search

    def test_saved_predictions_evaluated_and_skip_cannot_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            search = self.make_search(directory)
            with patch.object(search, "verify"):
                result = search.execute()
            self.assertEqual(result["decision"], "stop_test_only_legacy_skipped")
            self.assertFalse(result["unlock_locked_validation"])
            self.assertFalse((search.out / "frozen.json").exists())
            self.assertEqual(len(list((search.out / "candidates").glob("*/*fold*/*.npz"))), 96)
            self.assertIn("base_group_safety", next(iter(result["frozen_outputs"].values())))
            self.assertIn("baseline_base12", result)
            self.assertEqual(result["quota"]["total_points"], 240)
            artifact = next((search.out / "candidates").glob("*/*/*.npz"))
            self.assertNotIn("target", cache.load_npz(artifact))

    def test_legacy_once_per_scene_config_shares_four_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            search = self.make_search(directory, skip=False)
            memory = dict(label=np.zeros(60, dtype=np.int64))
            cache.atomic_npz(search.bank / "legacy_memory.npz", memory)
            calls = []

            def infer(coord, feat, prob, mem, settings, device):
                self.assertEqual(device, "cpu")
                self.assertEqual(settings["arms"], list(selection.ARMS))
                self.assertFalse(settings["debug"])
                calls.append((id(prob), id(mem)))
                baseline = prob.argmax(1)
                return dict(predictions={a: baseline.copy() for a in selection.ARMS}, checks={},
                            accept_masks={a: np.zeros(len(prob), dtype=bool) for a in selection.ARMS},
                            diagnostics={a: {} for a in selection.ARMS}, timings={a: 0 for a in selection.ARMS})

            with patch.object(selection, "import_legacy", return_value=SimpleNamespace(infer_variants=infer)):
                search.predict_legacy()
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(set(calls)), 1)
            self.assertEqual(len(list((search.out / "candidates").glob("legacy_*/*/*.npz"))), 16)

    def test_formal_freeze_with_complete_controls_and_unique_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            search = self.make_search(directory, skip=False)

            def legacy_predictions():
                for scene in search.scenes:
                    pred = cache.load_npz(search.root / "scenes" / scene / "predictions.npz")
                    for arm in selection.ARMS:
                        for row in search.oldgrid:
                            search.save("legacy_" + arm, row["name"], scene, pred["point_id"],
                                        dict(predictions=pred["baseline"].copy()), pred["baseline"])

            with patch.object(search, "verify"), patch.object(search, "predict_legacy", side_effect=legacy_predictions):
                result = search.execute()
            frozen = cache.read_json(search.out / "frozen.json")
            self.assertEqual(result["decision"], "qualified_for_locked_validation_only")
            self.assertEqual(frozen["status"], "frozen")
            self.assertEqual(len(frozen["configs"]), 9)  # unique candidate plus eight controls
            self.assertFalse(frozen["method_success"])
            cache.verify_freeze(frozen, "bank", "plan", "model", ["scene9000_00"], 42, search.source_hashes)
            self.assertEqual(frozen["seed"], search.run["identity"]["seed"])
            self.assertEqual(frozen["seeds"], [42])
            self.assertEqual(frozen["source_sha256"], frozen["code_sha256"])
            self.assertTrue({str(p) for p in selection.required_sources(search.args.extractor_code)} <= set(frozen["source_sha256"]))
            self.assertEqual(frozen["quota"]["primary"], 0.02)

    def test_evaluator_runs_after_predictions_and_decode_never_sees_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            search = self.make_search(directory)
            original = search.targets

            def check_artifact(scene):
                self.assertTrue((search.out / "candidates" / "control_bilateral" / "p0_fold0" / (scene + ".npz")).exists())
                return original(scene)

            original_decode = selection.decode

            def check_decode(prob, evidence, mode, **kwargs):
                self.assertEqual(set(evidence), {"arrays", "metadata"})
                self.assertNotIn("target", evidence["arrays"])
                self.assertEqual(set(kwargs), {"eta", "tau", "sigma"})
                return original_decode(prob, evidence, mode, **kwargs)

            with patch.object(selection, "decode", side_effect=check_decode):
                search.predict_new()
            with patch.object(search, "targets", side_effect=check_artifact):
                search.evaluate_saved("control_bilateral", "p0_fold0", np.arange(12))

    def test_cli_failed_and_stop_statuses(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["--cache-dir", directory, "--bank-dir", directory, "--split-plan", directory,
                    "--out-dir", str(Path(directory) / "out"), "--extractor-code", directory]
            with patch.object(selection.Search, "execute", side_effect=ValueError("fixture failure")):
                with self.assertRaisesRegex(ValueError, "fixture failure"):
                    selection.main(args)
            self.assertEqual(cache.read_json(Path(directory) / "out" / "run.json")["status"], "failed")
            args[7] = str(Path(directory) / "stopped")

            def stopped(search):
                search.scenes = []
                return dict(decision="stop_no_eligible_candidate", eligible=False, cpu_seconds=0, wall_seconds=0)

            with patch.object(selection.Search, "execute", stopped):
                self.assertEqual(selection.main(args), 0)
            run = cache.read_json(Path(directory) / "stopped" / "run.json")
            self.assertEqual((run["status"], run["decision"]), ("completed", "stop_no_eligible_candidate"))
            self.assertFalse((Path(directory) / "stopped" / "frozen.json").exists())

    def test_verify_binds_development_and_artifact_hashes_without_loading_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            search = self.make_search(directory)
            old_code = extractor_fixture()
            search.args.extractor_code = str(old_code)
            old_manifest = Path(directory) / "old_manifest.json"
            cache.atomic_json(old_manifest, {})
            model = "frozen_model"
            search.manifest.update(status="completed", old_manifest_path=str(old_manifest),
                                   old_manifest_sha256=cache.sha256_file(old_manifest),
                                   model_sha256_before=model, model_sha256_after=model)
            for bank in ("control", "coverage", "legacy"):
                path = search.bank / (bank + "_memory.npz")
                search.manifest[bank + "_memory_sha256"] = cache.atomic_npz(path, dict(label=np.arange(57)))
            cache.atomic_json(search.bank / "manifest.json", search.manifest)
            rows = [dict(scene=search.scenes[0])]
            cache.atomic_json(search.args.split_plan, dict(partitions=dict(development=dict(selected=rows),
                              locked_validation=dict(selected=[dict(scene=search.locked[0])]))))
            identity = dict(format_version=1, partition="development", split="train", seed=42, scenes=rows,
                            source_sha256={str(p): cache.sha256_file(p) for p in selection.required_sources(old_code)[:-1]},
                            bank_manifest_sha256=cache.sha256_file(search.bank / "manifest.json"),
                            split_plan_sha256=cache.sha256_file(search.args.split_plan), model_sha256=model)
            scene = search.scenes[0]
            folder = search.root / "scenes" / scene
            files = {p.name: cache.sha256_file(p) for p in folder.iterdir()}
            target_path = "evaluator/targets_" + scene + ".npz"
            record = dict(status="committed", identity_sha256=cache.sha256_json(identity), scene=scene,
                          physical_room=scene[:9], n_points=240, files=files,
                          evaluator_files={target_path: cache.sha256_file(search.root / target_path)})
            cache.atomic_json(folder / "commit.json", record)
            run = dict(status="completed", identity=identity, identity_sha256=cache.sha256_json(identity),
                       support_budget=dict(same_support_budget=True, class_point_counts={b: [1] * 57 for b in ("control", "coverage")}),
                       model_sha256_before=model, model_sha256_after=model,
                       scene_commit_sha256={scene: cache.sha256_file(folder / "commit.json")})
            cache.atomic_json(search.root / "run.json", run)
            with patch.object(cache, "validate_split", return_value=rows), patch.object(cache, "load_npz", side_effect=AssertionError("no target loads during verify")):
                search.verify()
            identity["partition"] = "locked_validation"
            run["identity_sha256"] = cache.sha256_json(identity)
            cache.atomic_json(search.root / "run.json", run)
            with self.assertRaisesRegex(ValueError, "only completed development"):
                search.verify()

    def test_cli_refuses_existing_freeze_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            out.mkdir()
            freeze = out / "frozen.json"
            freeze.write_text("sentinel", encoding="utf-8")
            args = ["--cache-dir", directory, "--bank-dir", directory, "--split-plan", directory,
                    "--out-dir", str(out), "--extractor-code", directory]
            with self.assertRaisesRegex(ValueError, "refuse overwrite"):
                selection.main(args)
            self.assertEqual(freeze.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
