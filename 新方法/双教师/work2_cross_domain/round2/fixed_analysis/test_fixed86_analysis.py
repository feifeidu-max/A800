"""CPU边界测试。合成合同仅在内存/TemporaryDirectory，禁止作为研究证据。

运行：python -B -I round2/fixed_analysis/test_fixed86_analysis.py
不生成图，不运行GPU/远程/预测/GT，不修改旧脚本或旧产物。
"""
from copy import deepcopy
import builtins
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load(HERE / "build_fixed86_analysis.py", "test_fixed86_analysis_main")
P = load(HERE / "fixed86_plots.py", "test_fixed86_analysis_plots")
U = load(HERE.parent / "audit_fixed86_score.py", "test_fixed86_analysis_upstream")
A, H = F.A, F.H


def sealed(value, field):
    value.pop(field, None)
    value[field] = F.canonical(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return H.read_json(path)[1]


def make_fixture(root):
    """合同替身，不调用真实audit86发布或数值validator；实件全在临时目录。"""
    old, original, _, _ = A.synthetic_fixture()
    mapping = {r["id"]: "%s_k%d_trial%d_seed%d" % H.key(r) for r in original["models"]}
    for collection in (original["models"], old["models"]):
        for row in collection:
            row["id"] = mapping[row["id"]]
            if "baseline_id" in row:
                row["baseline_id"] = mapping[row["baseline_id"]]
    sealed(original, "manifest_sha256")
    old["registry_sha256"] = F.canonical(original)
    pairs, stability = A.score_pairs(old["models"])
    old.update(trial_summaries=A.score_trial_summaries(old["models"], "metrics_percent"), paired_per_trial=pairs,
        paired_trial_summaries=A.score_trial_summaries(pairs, "gain_pp"), two_training_seed_stability=stability)
    sealed(old, "report_sha256")
    paths = {name: root / (name + ".json") for name in ("score", "registry", "audit", "tables", "old_score", "old_audit", "original", "old_tables")}
    write_json(paths["old_score"], old)
    ob = write_json(paths["original"], original)
    old_tables = A.expected_tables(old["models"], F.file_sha(paths["old_score"]), old["query_history"])
    write_json(paths["old_tables"], old_tables)
    old_audit = A.audit_files(paths["old_score"], paths["original"], paths["old_tables"])
    assert old_audit["passed"], old_audit
    write_json(paths["old_audit"], old_audit)
    # This is a deliberately in-memory contract double, NOT a real runtime PASS.
    library = dict(modules={"synthetic_module": dict(path="/TEST_ONLY/library.py", sha256="f" * 64)})
    identity = dict(execution_variant=F.RUNTIME_VARIANT, runtime_source_sha256="a" * 64,
        policy_sha256="b" * 64, synthetic_cpu_backend=False, installed_library=library,
        TEST_FIXTURE_NOT_EVIDENCE=True)
    runtime = dict(schema="fixed_spconv_prediction_binding_v1", execution_variant=F.RUNTIME_VARIANT,
        runtime_module=dict(path="/TEST_ONLY/runtime.py", sha256="a" * 64),
        policy=dict(path="/TEST_ONLY/policy.json", file_sha256="c" * 64, canonical_sha256="b" * 64),
        validation=dict(path="/TEST_ONLY/validation.json", file_sha256="d" * 64, report_sha256="e" * 64),
        runtime_identity=identity, runtime_identity_sha256=F.canonical(identity), static_library_sha256=F.canonical(library))
    registry = deepcopy(original)
    old_keys = H.expected_keys()
    by_key = {H.key(r): r for r in original["models"]}
    for key in sorted(F.expected_keys() - old_keys):
        c, k, t, s = key
        row = deepcopy(by_key[("LF1", 5, 1, s)])
        row.update(candidate=c, shot=k, trial=t, seed=s, id="%s_k%d_trial%d_seed%d" % key,
            steps=180*k, checkpoint="/TEST_ONLY/new_lf1.pth", head_sha256=F.canonical(key),
            baseline_id=by_key[("B2_ORTH", k, t, s)]["id"], cache_identity_sha256=by_key[("B2_ORTH", k, t, s)]["cache_identity_sha256"])
        registry["models"].append(row)
    registry["fixed86"] = dict(schema="fixed86_registry_provenance_v1", original68_query_seen=True, lf1_post_query=True,
        training_weights_unchanged=True, prediction_execution_variant=F.VARIANT, primary_preregistered_candidates=list(F.MAIN[:3]),
        post_query_model_ids=[r["id"] for r in registry["models"] if r["candidate"] == "LF1"],
        original_rows_sha256=F.canonical(original["models"]), inputs=dict(original_registry=ob), numerical_runtime=runtime)
    sealed(registry, "manifest_sha256")
    new = deepcopy(old)
    new.update(registry_sha256=F.canonical(registry), predictions_prevalidated=4300,
        execution_variant=F.VARIANT, numerical_runtime=runtime, models=[], TEST_FIXTURE_NOT_EVIDENCE=True)
    old_by_key = {H.key(r): r for r in old["models"]}
    for row in registry["models"]:
        key = H.key(row)
        if key in old_by_key:
            cm = deepcopy(old_by_key[key]["confusion_25x26"])
            # Mixed signs and a maximum on a late trial; no favorable row filtering.
            gain = (-4 if row["trial"] == 5 else 2) if row["candidate"] == "LF0" else -1
        else:
            cm = deepcopy(old_by_key[("B2_ORTH", row["shot"], row["trial"], row["seed"])]["confusion_25x26"])
            gain = -5
        cm[7][7] += gain
        cm[7][25] -= gain
        new["models"].append(dict(row, confusion_25x26=cm, **A.recompute_cm(cm)))
    sealed(new, "report_sha256")
    bindings = {"score": write_json(paths["score"], new), "registry": write_json(paths["registry"], registry),
                "prediction_manifest": dict(path="/TEST_ONLY/manifest.json", file_sha256="1" * 64, canonical_full_sha256="2" * 64, bytes=123)}
    tables = U.build_tables(new["models"], bindings, runtime)
    tb = write_json(paths["tables"], tables)
    checks = dict(models_checked=86, predictions_prevalidated_claim=4300, original_scenes=50,
        score_derived_tables_recomputed=True, numerical_runtime_actual_pass_verified=True, prediction_manifest_verified=True,
        table_coverage_checked=True, trial_seed_aggregation_independently_rechecked=True, fixed_comparisons=12,
        preregistered_primary_rows=6, post_query_lf1_rows=2, counts={k: new[k] for k in ("raw_points", "valid_gt_points", "ignored_gt_points")},
        shared_class_gt_points=[c["gt_points"] for c in tables["raw_models"][0]["classes"]])
    audit = dict(schema="fixed86_score_audit_v1", passed=True, status="complete", inputs=bindings, checks=checks,
        numerical_runtime=runtime, marker_files=[dict(path="/TEST_ONLY/scene%d.json" % i, file_sha256="3" * 64) for i in range(50)],
        outputs={"tables.json": dict(file="tables.json", file_sha256=tb["file_sha256"], tables_sha256=tables["tables_sha256"])},
        tools_sha256={name: F.file_sha(HERE.parent / name) for name in ("audit_fixed86_score.py", "build_fixed86_registry.py", "audit_final_score.py", "build_thesis_analysis.py")},
        TEST_FIXTURE_NOT_EVIDENCE=True)
    sealed(audit, "audit_sha256")
    write_json(paths["audit"], audit)
    return paths


class ArithmeticBoundaries(unittest.TestCase):
    def test_exact_86_set_and_six_pairs(self):
        self.assertEqual(len(F.expected_keys()), 86)
        self.assertEqual(len(F.expected_keys() - H.expected_keys()), 18)
        self.assertTrue(all(k[0] == "LF1" for k in F.expected_keys() - H.expected_keys()))
        self.assertEqual(F.PAIRS, (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"),
            ("LF1", "LF0"), ("LF1", "LF01"), ("LF1", "B2_ORTH")))

    def test_two_level_sd_and_undefined(self):
        values = {(t, s): float(t + (s - F.SEEDS[0]) * 10) for t in F.TRIALS for s in F.SEEDS}
        stat = H.two_level(values)["across_trials"]
        self.assertEqual(stat["values"], [6., 7., 8., 9., 10.])
        self.assertEqual(stat["mean"], 8.)
        self.assertAlmostEqual(stat["sample_std"], math.sqrt(2.5))
        values[(5, F.SEEDS[1])] = None
        self.assertIsNone(H.two_level(values)["across_trials"]["mean"])
        with self.assertRaises(ValueError):
            H.two_level({k: v for k, v in values.items() if k != (1, F.SEEDS[0])})
        one = F.aggregate({(1, s): float(i) for i, s in enumerate(F.SEEDS)}, (1,))
        self.assertIsNone(one["across_trials"]["sample_std"])

    def test_flow_microprecision_and_zero_denominators(self):
        cm = [[0] * 26 for _ in range(25)]
        cm[0][0], cm[0][1], cm[0][7], cm[0][25] = 4, 2, 5, 1
        cm[7][7], cm[7][8], cm[7][0], cm[7][25] = 5, 4, 2, 1
        cm[8][8], cm[8][7] = 3, 2
        row = dict(id="toy", candidate="LF1", role="ablation", shot=1, trial=1, seed=F.SEEDS[0],
            head_sha256="a"*64, cache_identity_sha256="b"*64, confusion_25x26=cm, **A.recompute_cm(cm))
        raw = F.enriched_model(row)
        self.assertEqual(raw["flows"]["base"]["counts"], dict(correct=4, within_group_wrong=2, cross_group_wrong=5, source_private=1))
        self.assertEqual(raw["error_counts"]["base_to_novel"], 5)
        self.assertEqual(raw["error_counts"]["novel_to_base"], 2)
        self.assertEqual(raw["error_counts"]["novel_to_source_base_including_private"], 3)
        rec = raw["group_recognition"]["novel"]
        self.assertAlmostEqual(rec["micro_precision_percent"], 8 / 19 * 100)
        self.assertAlmostEqual(rec["micro_recall_percent"], 8 / 17 * 100)
        self.assertIsNone(rec["macro_recall_percent"])
        self.assertEqual(raw["classes"][9]["iou_percent"], 0.)
        self.assertIsNone(raw["classes"][9]["precision_percent"])
        self.assertIsNone(raw["classes"][9]["recall_percent"])
        empty = H.group_flow([[0]*26 for _ in range(25)], "novel")
        self.assertTrue(all(v is None for v in empty["percent"].values()))

    def test_iou_per_model_not_pooled_cm(self):
        values = {(t, s): 100. if s == F.SEEDS[0] else 1. for t in F.TRIALS for s in F.SEEDS}
        self.assertEqual(H.two_level(values)["across_trials"]["mean"], 50.5)
        self.assertNotAlmostEqual(50.5, 2 / 101 * 100)

    def test_cm_rejects_bool_negative_shape_and_preserves_large_integer(self):
        for cm in ([[True]*26 for _ in range(25)], [[-1]*26 for _ in range(25)], [[0]*25 for _ in range(25)]):
            with self.assertRaises(ValueError):
                A.recompute_cm(cm)
        cm = [[0]*26 for _ in range(25)]
        cm[0][0], cm[0][25] = 2**53 + 1, 7
        result = A.recompute_cm(cm)
        self.assertEqual(result["per_class"][0]["intersection"], 2**53 + 1)
        self.assertEqual(result["error_counts"]["valid_gt_points"], 2**53 + 8)
        delta = F.tree_delta({"count": 2**53+1, "ratio": None}, {"count": 2**53, "ratio": 1.})
        self.assertEqual(delta, dict(count=1, ratio=None))
        self.assertEqual(F.number(2**53 + 1), str(2**53 + 1))

    def test_plot_contract_and_glyph_failure_without_rendering(self):
        specs = P.figure_specs()
        self.assertEqual(len(specs), 5)
        self.assertEqual(specs[0]["posterior"], ["LF1"])
        self.assertEqual(specs[1]["pairs"], [list(p) for p in F.PAIRS])
        self.assertEqual(specs[1]["trials"], list(F.TRIALS))
        for spec, shot in zip(specs[2:4], F.SHOTS):
            self.assertEqual(spec["shot"], shot)
            self.assertEqual(spec["evaluation_ids"], list(range(25)))
            self.assertEqual(len(spec["pairs"]), 6)
        P.require_glyphs("中文0", {ord(c): i for i, c in enumerate("中文0")})
        with self.assertRaises(ValueError):
            P.require_glyphs("中文0", {ord("0"): 0})


class ContractBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="fixed86_contract_TEST_ONLY_")
        cls.root = Path(cls.temp.name)
        cls.paths = make_fixture(cls.root)
        cls.original_bytes = {k: p.read_bytes() for k, p in cls.paths.items()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        for name, data in self.original_bytes.items():
            self.paths[name].write_bytes(data)

    def verified(self):
        return F.load_verified(*(self.paths[n] for n in ("score", "registry", "audit", "tables")))

    def mutate(self, name, fn, field):
        obj, _ = H.read_json(self.paths[name])
        fn(obj)
        sealed(obj, field)
        write_json(self.paths[name], obj)

    def test_full_contract_tables_and_lf1_deltas(self):
        values, bindings = self.verified()
        report = F.build_report(values, bindings)
        self.assertEqual(len(report["audited_tables"]["raw_models"]), 86)
        self.assertEqual(len(report["lf1_supplement"]["class_gains_losses"]), 150)
        self.assertEqual(len(report["lf1_supplement"]["novel_recognition_comparisons"]), 6)
        self.assertTrue(all(r["analysis_phase"] == "post_query" for r in report["lf1_supplement"]["class_gains_losses"]))
        negative = values["tables"]["comparisons"][0]["gain_pp"]["hm"]["across_trials"]["values"]
        self.assertEqual(len(negative), 5)
        self.assertLess(negative[0], 0)
        self.assertFalse(report["independent_second_statistical_audit"])
        self.assertFalse(report["oldnew68"]["available"])

    def test_fail_missing_actual_pass_partial_coverage_or_changed_code(self):
        audit_original = json.loads(self.original_bytes["audit"])
        changes = [lambda x: x.update(passed=False), lambda x: x["checks"].pop("numerical_runtime_actual_pass_verified"),
            lambda x: x["checks"].update(prediction_manifest_verified=False), lambda x: x["checks"].update(models_checked=85),
            lambda x: x["checks"].update(predictions_prevalidated_claim=4250), lambda x: x["checks"].update(original_scenes=49),
            lambda x: x["checks"].update(post_query_lf1_rows=True),
            lambda x: x["tools_sha256"].update({"audit_fixed86_score.py": "0"*64})]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                audit = deepcopy(audit_original)
                change(audit)
                sealed(audit, "audit_sha256")
                write_json(self.paths["audit"], audit)
                with self.assertRaises(ValueError):
                    self.verified()

    def test_exact_file_bytes_even_whitespace_change(self):
        for name in ("score", "registry", "tables"):
            with self.subTest(name=name):
                self.paths[name].write_bytes(self.original_bytes[name] + b" ")
                with self.assertRaises(ValueError):
                    self.verified()
                self.paths[name].write_bytes(self.original_bytes[name])

    def test_reject_changed_runtime_binding(self):
        self.mutate("audit", lambda a: a["numerical_runtime"]["validation"].update(report_sha256="0"*64), "audit_sha256")
        with self.assertRaises(ValueError):
            self.verified()
        runtime = json.loads(self.original_bytes["score"])["numerical_runtime"]
        runtime["runtime_identity"]["synthetic_cpu_backend"] = True
        with self.assertRaises(ValueError):
            F.runtime_gate(runtime)

    def test_tables_missing_pair_duplicate_class_or_mislabeled_lf1(self):
        original = json.loads(self.original_bytes["tables"])
        score = json.loads(self.original_bytes["score"])
        changes = [lambda x: x["comparisons"].pop(), lambda x: x["per_class"].append(deepcopy(x["per_class"][0])),
            lambda x: x["lf1_post_query"][0].update(analysis_phase="preregistered_primary"),
            lambda x: x["raw_models"].pop(),
            lambda x: x["comparisons"][0]["gain_pp"]["hm"]["trials"][0]["seed_values"].pop(str(F.SEEDS[0]))]
        for change in changes:
            tables = deepcopy(original)
            change(tables)
            with self.assertRaises(ValueError):
                F.table_gate(tables, score)

    def test_oldnew_all_68_columns_maxima_and_unchanged_gt(self):
        values, bindings = self.verified()
        old, ob = F.load_old(self.paths["old_score"], self.paths["old_audit"], values["registry"], values["score"])
        report = F.build_report(values, dict(bindings, **ob), old)
        diff = report["oldnew68"]
        self.assertEqual(diff["models_checked"], 68)
        self.assertEqual(len(diff["model_rows"]), 68)
        self.assertEqual(len(diff["summaries"]), 10)
        raw_new = {r["id"]: r for r in values["tables"]["raw_models"]}
        raw_old = {r["id"]: r for r in old}
        metric_values = []
        for r in diff["model_rows"]:
            mid = r["identity"]["id"]
            for m in F.METRICS:
                self.assertAlmostEqual(r["delta"]["metrics_percent"][m], raw_new[mid]["metrics_percent"][m] - raw_old[mid]["metrics_percent"][m])
            metric_values.append(r["delta"]["metrics_percent"]["hm"])
            self.assertEqual(len(r["delta"]["classes"]), 25)
            self.assertEqual(len(r["delta"]["confusion_25x26"]), 25)
            self.assertTrue(all(len(x) == 26 for x in r["delta"]["confusion_25x26"]))
            self.assertTrue(all(c["gt_points"] == 0 for c in r["delta"]["classes"]))
        self.assertLess(min(metric_values), 0)
        self.assertGreater(max(metric_values), 0)
        extrema = diff["max_changes"]["metrics_percent.hm"]
        self.assertAlmostEqual(extrema["max_abs"], max(abs(v) for v in metric_values))
        self.assertAlmostEqual(extrema["signed_min"], min(metric_values))
        self.assertAlmostEqual(extrema["signed_max"], max(metric_values))
        self.assertEqual(diff["max_changes"]["confusion_25x26"]["defined_count"], 68*25*26)
        text = F.markdown(report)
        self.assertIn("support OOF预选", text)
        self.assertIn("不能称为原选型优胜者", text)
        self.assertTrue(all(r["identity"]["id"] in text for r in diff["model_rows"]))
        changed = deepcopy(old)
        changed[0]["classes"][0]["gt_points"] += 1
        with self.assertRaises(ValueError):
            F.oldnew_diff(values["tables"]["raw_models"], changed, values["registry"])

    def test_old_identity_and_query_mismatch_rejected(self):
        values, _ = self.verified()
        bad_registry = deepcopy(values["registry"])
        bad_registry["models"][0]["checkpoint_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            F.load_old(self.paths["old_score"], self.paths["old_audit"], bad_registry, values["score"])
        bad_new = deepcopy(values["score"])
        bad_new["scene_counts"][0]["scene"] = "fffffffffe"
        with self.assertRaises(ValueError):
            F.load_old(self.paths["old_score"], self.paths["old_audit"], values["registry"], bad_new)
        self.mutate("old_audit", lambda x: x["inputs"]["registry"].update(file_sha256="0"*64), "audit_sha256")
        with self.assertRaises(ValueError):
            F.load_old(self.paths["old_score"], self.paths["old_audit"], values["registry"], values["score"])

    def test_numerical_publish_temp_only_no_plot_import_and_no_overwrite(self):
        out = self.root / "TEST_ONLY_output"
        original_import = builtins.__import__
        def reject_plot(name, *args, **kwargs):
            if name.split(".")[0] in ("matplotlib", "torch", "numpy"):
                raise AssertionError("CPU数值模式不应导入 " + name)
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=reject_plot):
            report = F.generate(*(self.paths[n] for n in ("score", "registry", "audit", "tables")), out)
        loaded, _ = H.read_json(out / "analysis.json")
        H.self_hash(loaded, "analysis_sha256")
        self.assertFalse(report["plots"]["generated"])
        self.assertEqual({p.suffix for p in out.iterdir()}, {".json", ".md"})
        with self.assertRaises(ValueError):
            F.generate(*(self.paths[n] for n in ("score", "registry", "audit", "tables")), out)

    def test_failure_atomicity_optional_old_pair_and_font(self):
        inputs = [self.paths[n] for n in ("score", "registry", "audit", "tables")]
        with self.assertRaises(ValueError):
            F.generate(*inputs, self.root / "missing-old", old_score_path=self.paths["old_score"])
        with self.assertRaises(ValueError):
            F.generate(*inputs, self.root / "no-font", plots=True)
        with self.assertRaises(ValueError):
            F.generate(*inputs, self.root / "wrong-font", plots=True, font_path="fake.ttf")
        output = self.root / "failed-output"
        with patch.object(F, "markdown", side_effect=ValueError("模拟发布前失败")):
            with self.assertRaises(ValueError):
                F.generate(*inputs, output)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".fixed86-analysis-*")))

    def test_input_changed_during_generation_does_not_publish(self):
        inputs = [self.paths[n] for n in ("score", "registry", "audit", "tables")]
        original_build = F.build_report
        def mutate_after_load(*args, **kwargs):
            report = original_build(*args, **kwargs)
            self.paths["score"].write_bytes(self.original_bytes["score"] + b" ")
            return report
        output = self.root / "changed-input"
        with patch.object(F, "build_report", side_effect=mutate_after_load):
            with self.assertRaises(ValueError):
                F.generate(*inputs, output)
        self.assertFalse(output.exists())

    def test_duplicate_json_keys_and_nonfinite_fail(self):
        bad = self.root / "bad.json"
        for data in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}'):
            bad.write_bytes(data)
            with self.assertRaises(ValueError):
                H.read_json(bad)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
