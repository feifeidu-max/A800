#!/usr/bin/env python3
"""Run with python -IB. Synthetic files and evaluator outputs exist only in RAM."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().with_name("evaluate_fold_sc200.py")
SPEC = importlib.util.spec_from_file_location("local_fold_sc200_evaluator", SCRIPT)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)

ROOT = Path(SCRIPT.anchor) / "__hcis_sc200_in_memory_test__"
MANIFEST = ROOT / "experiment_inputs.json"
PRED = ROOT / "pred"
BINS = PRED / "predictions"
SEAL = PRED / "prediction_seal.json"
OUT = ROOT / "out"
TARGETS = ROOT / "synthetic" / "val"


def npy(values):
    stream = io.BytesIO()
    E.np.save(stream, E.np.array(values, dtype=E.np.int32), allow_pickle=False)
    return stream.getvalue()


class Fixture:
    def __init__(self):
        self.files = {SCRIPT: SCRIPT.read_bytes()}
        self.dirs = {ROOT, PRED, BINS}
        self.opens = []
        self.rows, self.axes, self.targets, self.bins = [], [], [], []
        for i in range(312):
            scene = f"scene{i:04d}_00"
            labels = bytes([0, 12, 12, 56, 56, 0, 0, 12] if i == 0 else [0])
            truth = [23, 23, 48, 48, 65, 65, -1, 199] if i == 0 else [[23 if i == 311 else -1]]
            digest = E.sha256(labels)
            ref = E.sha256(bytes(len(labels))) if i == 0 else digest
            prediction, target = BINS / f"{scene}.bin", TARGETS / scene / "segment200.npy"
            self.files[prediction], self.files[target] = labels, npy(truth)
            self.bins.append(prediction)
            self.targets.append(target)
            self.axes.append([scene, len(labels)])
            self.rows.append(dict(scene=scene, points=len(labels), sha256=digest,
                                  archived_sgca_label_equal=digest == ref))
        references = {r["scene"]: dict(points=r["points"], labels={"fp64": r["sha256"]}) for r in self.rows}
        references[self.rows[0]["scene"]]["labels"]["fp64"] = E.sha256(bytes(self.rows[0]["points"]))
        self.manifest = dict(schema=E.MANIFEST_SCHEMA, seed=E.SEED, references=references,
                             scenes=[dict(scene=scene, points=n) for scene, n in self.axes])
        self.files[MANIFEST] = E.json_bytes(self.manifest)
        self.manifest_pin = E.sha256(self.files[MANIFEST])
        self.axes_pin = E.sha256(json.dumps(self.axes, separators=(",", ":")).encode("ascii"))
        self.seal = dict(schema=E.PREDICTION_SCHEMA, status="sealed", seed=E.SEED,
                         query_labels_read=False, manifest_sha256=self.manifest_pin, rows=self.rows)
        self.persist_seal()
        self.on_first_target = None

    def persist_seal(self):
        self.files[SEAL] = E.json_bytes(self.seal)

    def open(self, path, mode="r"):
        self.opens.append((mode, path))
        if mode == "rb":
            if path == self.targets[0] and self.on_first_target is not None:
                self.on_first_target()
            if path not in self.files:
                raise FileNotFoundError(path)
            return io.BytesIO(self.files[path])
        if mode != "xb" or path.parent != OUT or OUT not in self.dirs:
            raise AssertionError(f"unexpected write: {path}")
        if path in self.files:
            raise FileExistsError(path)
        files = self.files

        class Output(io.BytesIO):
            def fileno(self):
                return 1  # fsync is mocked; no OS file is used.

            def close(self):
                if not self.closed:
                    files[path] = self.getvalue()
                super().close()

        return Output()

    def mkdir(self, path, **kwargs):
        if path in self.dirs:
            raise FileExistsError(path)
        if path != OUT or kwargs.get("exist_ok") is not False:
            raise AssertionError(f"unexpected mkdir: {path}")
        self.dirs.add(path)

    def rename(self, source, destination):
        if source.parent != OUT or destination != OUT / "evaluation_seal.json" or destination in self.files:
            raise AssertionError(f"unexpected rename: {source} -> {destination}")
        self.files[destination] = self.files.pop(source)
        return destination

    def unlink(self, path, missing_ok=False):
        if path != OUT / ".evaluation_seal.tmp":
            raise AssertionError(f"unexpected unlink: {path}")
        if path in self.files or not missing_ok:
            del self.files[path]

    def run(self):
        stderr = io.StringIO()
        with patch.multiple(
            Path,
            open=lambda p, mode="r": self.open(p, mode),
            exists=lambda p: p in self.files or p in self.dirs,
            is_dir=lambda p: p in self.dirs,
            is_file=lambda p: p in self.files,
            is_symlink=lambda p: False,
            resolve=lambda p: p,
            iterdir=lambda p: (f for f in self.files if f.parent == p),
            mkdir=lambda p, **kw: self.mkdir(p, **kw),
            rename=lambda p, q: self.rename(p, q),
            unlink=lambda p, **kw: self.unlink(p, **kw),
        ), patch.multiple(E, GT_ROOT=TARGETS, MANIFEST_SHA256=self.manifest_pin,
                          SCENE_AXES_SHA256=self.axes_pin, TOTAL_POINTS=319, VALID_POINTS=7, IGNORE_POINTS=312), \
             patch.object(E.os, "fsync"), contextlib.redirect_stderr(stderr):
            code = E.main(["--manifest", str(MANIFEST), "--pred", str(PRED), "--out", str(OUT)])
        return code, stderr.getvalue()


class EvaluatorTest(unittest.TestCase):
    def test_all_312_scenes_are_preverified_and_evaluated_in_raw_order(self):
        f = Fixture()
        # Simulate a file changing after preflight. Scoring must use the hashed immutable bytes.
        f.on_first_target = lambda: f.files.update({f.bins[0]: bytes([56] * 8)})
        code, error = f.run()
        self.assertEqual(code, 0, error)
        reads = [path for mode, path in f.opens if mode == "rb"]
        self.assertEqual(reads, [MANIFEST, SEAL, *f.bins, SCRIPT, *f.targets])
        self.assertEqual({p.name for p in f.files if p.parent == OUT},
                         {"eval.json", "evaluation_seal.json", "class_iou.csv"})
        result = json.loads(f.files[OUT / "eval.json"])
        seal = json.loads(f.files[OUT / "evaluation_seal.json"])
        self.assertEqual(seal["schema"], E.SEAL_SCHEMA)
        self.assertEqual(seal["status"], "sealed")
        self.assertEqual(seal["gt_files_opened"], 312)
        self.assertEqual(seal["manifest_sha256"], f.manifest_pin)
        self.assertEqual(seal["prediction_seal_sha256"], E.sha256(f.files[SEAL]))
        self.assertEqual(seal["evaluator_sha256"], E.sha256(f.files[SCRIPT]))
        self.assertEqual(seal["files"], {name: E.sha256(f.files[OUT / name])
                                         for name in ("eval.json", "class_iou.csv")})
        self.assertEqual(result["counts"], dict(total_points=319, valid_points=7, ignored_points=312,
                                                raw_ignore_points=311, out_of_task_points=1, correct_points=4))
        self.assertEqual([r["scene"] for r in result["per_scene"]], [scene for scene, _ in f.axes])
        self.assertEqual(result["archived_label_parity"]["equal_scenes"], 311)
        cm = result["confusion_matrix"]
        self.assertEqual((cm[0][0], cm[0][12], cm[12][56], cm[56][0]), (2, 1, 1, 1))
        classes = list(csv.DictReader(io.StringIO(f.files[OUT / "class_iou.csv"].decode("utf-8"))))
        self.assertEqual(len(classes), 57)
        self.assertEqual([int(classes[i]["raw_class_id"]) for i in (0, 12, 56)], [23, 48, 65])
        self.assertEqual([float(classes[i]["iou_pct"]) for i in (0, 1)], [50, 0])
        self.assertAlmostEqual(float(classes[12]["iou_pct"]), 100 / 3)
        self.assertAlmostEqual(float(classes[56]["iou_pct"]), 100 / 3)
        base, novel = 50 / 12, (200 / 3) / 45
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["base_iou"], base)
        self.assertAlmostEqual(metrics["novel_iou"], novel)
        self.assertAlmostEqual(metrics["hm"], 2 * base * novel / (base + novel))
        self.assertAlmostEqual(metrics["mean_iou"], (50 + 200 / 3) / 57)
        self.assertAlmostEqual(metrics["accuracy"], 400 / 7)
        history = result["historical_sgca_reference"]
        self.assertAlmostEqual(history["metrics"]["hm"], 47.24445553446975)
        self.assertAlmostEqual(history["delta_pp"]["hm"], metrics["hm"] - history["metrics"]["hm"])

    def test_bad_prediction_inputs_never_open_any_target(self):
        def seal_update(key, value):
            def change(f):
                f.seal[key] = value
                f.persist_seal()
            return change

        def wrong_order(f):
            f.rows[-2], f.rows[-1] = f.rows[-1], f.rows[-2]
            f.persist_seal()

        def wrong_range(f):
            f.files[f.bins[-1]] = bytes([57])
            f.rows[-1].update(sha256=E.sha256(bytes([57])), archived_sgca_label_equal=False)
            f.persist_seal()

        def wrong_parity(f):
            f.rows[-1]["archived_sgca_label_equal"] = False
            f.persist_seal()

        def wrong_manifest_order(f):
            f.manifest["scenes"].reverse()
            f.files[MANIFEST] = E.json_bytes(f.manifest)
            f.manifest_pin = E.sha256(f.files[MANIFEST])

        cases = (
            ("manifest SHA-256", lambda f: f.files.update({MANIFEST: f.files[MANIFEST] + b" "})),
            ("manifest scene order", wrong_manifest_order),
            ("identity mismatch", seal_update("schema", "wrong")),
            ("identity mismatch", seal_update("query_labels_read", 0)),
            ("does not bind", seal_update("manifest_sha256", "a" * 64)),
            ("312 rows", seal_update("rows", [])),
            ("order or point count", wrong_order),
            ("inventory mismatch", lambda f: f.files.pop(f.bins[-1])),
            ("inventory mismatch", lambda f: f.files.update({BINS / "extra.bin": b""})),
            ("byte length", lambda f: f.files.update({f.bins[-1]: b"\x00\x00"})),
            ("prediction SHA-256", lambda f: f.files.update({f.bins[-1]: b"\x01"})),
            ("outside [0,56]", wrong_range),
            ("parity flag does not match", wrong_parity),
        )
        for message, mutate in cases:
            with self.subTest(message=message, case=mutate):
                f = Fixture()
                mutate(f)
                code, error = f.run()
                self.assertEqual(code, 1, error)
                self.assertIn(message, error)
                self.assertFalse(any(path in f.targets for _, path in f.opens))
                self.assertNotIn(OUT, f.dirs)

    def test_bad_target_never_seals(self):
        for bad in (npy([200]), npy([-2]), npy([[23, 23]]), npy([23]) + b"trailing"):
            with self.subTest(bad=bad):
                f = Fixture()
                f.files[f.targets[-1]] = bad
                code, error = f.run()
                self.assertEqual(code, 1)
                self.assertIn("target evaluation", error)
                self.assertEqual([path for _, path in f.opens if path in f.targets], f.targets)
                self.assertFalse(any(path.parent == OUT for path in f.files))

    def test_existing_output_is_never_reused(self):
        f = Fixture()
        f.dirs.add(OUT)
        f.files[OUT / "keep"] = b"unchanged"
        code, error = f.run()
        self.assertEqual(code, 1)
        self.assertIn("output directory must not exist", error)
        self.assertEqual(f.opens, [])
        self.assertEqual(f.files[OUT / "keep"], b"unchanged")


if __name__ == "__main__":
    unittest.main(verbosity=2)
