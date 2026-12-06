#!/usr/bin/env python3
"""Synthetic N2 freezer checks. No remote or real scene content is opened."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import pickletools
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("n2_prepare", Path(__file__).with_name("prepare_inputs.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
np = p.np
import torch


def proposal(n=5):
    return dict(ins=[dict(length=np.int64(n), counts=np.array([1, 2, 5, 1], dtype=np.int64)) for _ in range(100)],
                conf=[np.float32(.7) for _ in range(100)])


def query(n=5):
    return dict(point_id=np.arange(n), coord=np.arange(n*3, dtype=np.float32).reshape(n, 3),
                prob=np.full((n, 57), 1/57, dtype=np.float32))


def fixture(root):
    dev, prop, dc, data, out = [root / name for name in ("dev", "proposal", "dc", "data", "out")]
    for folder in (dev, prop, dc, data):
        folder.mkdir()
    rows = [dict(scene=s) for s in p.SCENES]
    identity = dict(partition="development", split="train", scenes=rows, query_input_sha256={})
    for scene in p.SCENES:
        geom = data / "train" / scene / "coord.npy"
        geom.parent.mkdir(parents=True)
        np.save(geom, query()["coord"])
        identity["query_input_sha256"][geom.as_posix()] = p.sha(geom)
    ident_sha = p.json_sha(identity)
    run = dict(status="completed", identity=identity, identity_sha256=ident_sha, scene_commit_sha256={})
    for scene in p.SCENES:
        folder = dev / "scenes" / scene
        folder.mkdir(parents=True)
        np.savez(folder / "query.npz", **query(), feat=np.zeros((5, 256), dtype=np.float32))
        rec = dict(status="committed", identity_sha256=ident_sha, scene=scene, physical_room=scene[:9], n_points=5,
                   checks=dict(raw_point_alignment=True), files={"query.npz": p.sha(folder/"query.npz")},
                   evaluator_files={f"evaluator/targets_{scene}.npz": "0" * 64})
        p.write_json(folder / "commit.json", rec)
        run["scene_commit_sha256"][scene] = p.sha(folder/"commit.json")
        value = proposal()
        if scene == p.SCENES[0]:
            value = dict(ins=[], conf=[])
        elif scene == p.SCENES[1]:
            value = dict(ins=value["ins"][:3], conf=value["conf"][:3])
        torch.save(value, prop / (scene + ".pth"))
        torch.save(torch.arange(160, dtype=torch.float32).reshape(5, 32), dc / (scene + ".pth"))
    p.write_json(dev / "run.json", run)
    # Poison sentinels would fail if the implementation tried broader loading.
    (dev / "evaluator").mkdir()
    (dev / "evaluator" / "targets_scene0392_00.npz").write_text("FORBIDDEN GT")
    (prop / "scene0707_00.pth").write_text("FORBIDDEN held/val")
    (prop / "scene0392_00_inst_nostuff.pth").write_text("FORBIDDEN GT-bearing input")
    argv = ["--dev-dir", str(dev), "--proposal-dir", str(prop), "--dc-dir", str(dc),
            "--data-root", str(data), "--out-dir", str(out), "--wall-seconds", "30"]
    return argv, (dev, prop, dc, data, out), p.sha(dev / "run.json")


def write_pickle_zip(path, payload, extra=()):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", payload)
        for name, data in extra:
            archive.writestr(name, data)


class MaliciousReduce:
    def __reduce__(self):
        return eval, ("__import__('os').environ.__setitem__('N2_BAD_REDUCE_EXECUTED','yes')",)


class BadEncoding:
    def __reduce__(self):
        import codecs
        return codecs.encode, ("payload", "utf8")


class PrepareTests(unittest.TestCase):
    def test_numpy_serialization_schema_and_exact_global_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proposal.pth"
            torch.save(proposal(), path)
            with zipfile.ZipFile(path) as archive:
                payload = archive.read(next(n for n in archive.namelist() if n.endswith("/data.pkl")))
            names = {arg for op, arg, pos in pickletools.genops(payload) if op.name == "GLOBAL"}
            self.assertTrue({"numpy dtype", "numpy ndarray", "_codecs encode"} <= names)
            self.assertTrue(any(n.endswith(" scalar") for n in names))
            with mock.patch.object(torch, "load", side_effect=AssertionError("proposal must not use torch.load")):
                decoded = p.load_proposals(path)
            self.assertIsInstance(decoded["conf"][0], np.float32)
            self.assertIsInstance(decoded["ins"][0]["length"], np.int64)
            np.testing.assert_array_equal(decoded["ins"][0]["counts"], [1, 2, 5, 1])
            for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
                rewritten = payload.replace(b"numpy._core.multiarray", module.encode()).replace(b"numpy.core.multiarray", module.encode())
                write_pickle_zip(path, rewritten)
                masks, confidence = p.proposal_arrays(p.load_proposals(path), 5)
                self.assertEqual(masks.shape, (100, 5))
                np.testing.assert_array_equal(confidence, np.full(100, float(np.float32(.7))))
            write_pickle_zip(path, pickle.dumps(proposal(), protocol=4))
            self.assertEqual(len(p.load_proposals(path)["ins"]), 100)

    def test_restricted_proposals_reject_unknown_reduce_and_object_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proposal.pth"
            os.environ.pop("N2_BAD_REDUCE_EXECUTED", None)
            for value in (MaliciousReduce(), BadEncoding(), np.array([1], dtype=object), np.array(["x"]),
                          dict(ins=[], conf=[np.dtype("float32")])):
                write_pickle_zip(path, pickle.dumps(value, protocol=2))
                with self.assertRaises((ValueError, pickle.UnpicklingError)):
                    p.load_proposals(path)
                self.assertNotIn("N2_BAD_REDUCE_EXECUTED", os.environ)
            cycle = []; cycle.append(cycle)
            write_pickle_zip(path, pickle.dumps(dict(ins=[], conf=cycle), protocol=2))
            with self.assertRaisesRegex(ValueError, "recursive"):
                p.load_proposals(path)
            write_pickle_zip(path, pickle.dumps(dict(ins=[], conf=[]), protocol=2), [("archive/data/0", b"storage")])
            with self.assertRaisesRegex(ValueError, "storage"):
                p.load_proposals(path)
            stream = io.BytesIO()
            pickler = pickle.Pickler(stream, protocol=2)
            pickler.persistent_id = lambda obj: "forbidden-storage" if obj is None else None
            pickler.dump(dict(ins=[], conf=[None]))
            write_pickle_zip(path, stream.getvalue())
            with self.assertRaisesRegex(ValueError, "storage"):
                p.load_proposals(path)
            with self.assertRaisesRegex(ValueError, "persistent"):
                p._ProposalUnpickler(io.BytesIO(stream.getvalue())).load()
            with self.assertRaisesRegex(ValueError, "forbidden"):
                p._ProposalUnpickler(io.BytesIO()).find_class("arbitrary.import.path", "scalar")

    def test_proposal_archive_and_decoded_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "proposal.pth"
            write_pickle_zip(path, pickle.dumps(dict(ins=[], conf=[]), protocol=2))
            with mock.patch.object(p, "MAX_PROPOSAL_BYTES", 1), self.assertRaisesRegex(ValueError, "compressed"):
                p.load_proposals(path)
            write_pickle_zip(path, pickle.dumps(dict(ins=[], conf=["x" * 5000]), protocol=2))
            with mock.patch.object(p, "MAX_PROPOSAL_BYTES", 1000), self.assertRaisesRegex(ValueError, "expanded"):
                p.load_proposals(path)
            write_pickle_zip(path, pickle.dumps(proposal(), protocol=2))
            with mock.patch.object(p, "MAX_ARRAY_BYTES", 16), self.assertRaisesRegex(ValueError, "limit|bounded"):
                p.load_proposals(path)
            with mock.patch.object(p, "MAX_PICKLE_OPS", 5), self.assertRaisesRegex(ValueError, "limit"):
                p.load_proposals(path)
            write_pickle_zip(path, pickle.dumps(dict(ins=[], conf=[]), protocol=2), [("other/data.pkl", b".")])
            with self.assertRaisesRegex(ValueError, "unique"):
                p.load_proposals(path)

    def test_rle_one_based_formats_and_boundaries(self):
        expected = np.array([True, True, False, False, True])
        for counts in ("1 2 5 1", [1, 2, 5, 1], (1, 2, 5, 1), np.array([1, 2, 5, 1]), torch.tensor([1, 2, 5, 1])):
            np.testing.assert_array_equal(p.decode_rle(dict(length=5, counts=counts), 5), expected)
        for counts in ("", [], "   "):
            self.assertFalse(p.decode_rle(dict(length=5, counts=counts), 5).any())
        for counts in ([0, 1], [-1, 1], [1, 0], [5, 2], [1], [1, 3, 3, 1], [5, 1, 1, 1],
                       [True, 1], [1., 2.], [[1, 2]], "1 2.0", "-1 1", "1 2 __import__('os')"):
            with self.subTest(counts=str(counts)), self.assertRaises((ValueError, TypeError)):
                p.decode_rle(dict(length=5, counts=counts), 5)
        with self.assertRaisesRegex(ValueError, "length"):
            p.decode_rle(dict(length=6, counts=[]), 5)
        with self.assertRaisesRegex(ValueError, "whitelist"):
            p.decode_rle(dict(length=5, counts=[], label=0), 5)

    def test_exact_original_ids_coords_and_schema(self):
        q = query(); raw = q["coord"].copy()
        p.validate_query(q, raw, 5)
        for ids in (np.array([0, 1, 2, 4, 3]), np.arange(5, dtype=float), np.arange(4)):
            with self.assertRaisesRegex(ValueError, "point_id"):
                p.validate_query(dict(q, point_id=ids), raw, 5)
        changed = raw.copy(); changed[0, 0] = -0.  # Numerically equal, different bits.
        with self.assertRaisesRegex(ValueError, "bitwise"):
            p.validate_query(q, changed, 5)
        with self.assertRaisesRegex(ValueError, "bitwise"):
            p.validate_query(q, raw.astype(np.float64), 5)
        with self.assertRaisesRegex(ValueError, "whitelist"):
            p.validate_query(dict(q, target=np.zeros(5)), raw, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "query.npz"
            np.savez(path, **q, target=np.zeros(5))
            with self.assertRaisesRegex(ValueError, "whitelist"):
                p.load_query(path)
        prob = q["prob"].copy(); prob[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            p.validate_query(dict(q, prob=prob), raw, 5)

    def test_proposal_schema_counts_confidence_and_no_clipping(self):
        masks, confidence = p.proposal_arrays(proposal(), 5)
        self.assertEqual(masks.shape, (100, 5)); self.assertEqual(masks.dtype, bool)
        self.assertEqual(confidence.shape, (100,))
        for value in (dict(proposal(), label=0), dict(proposal(), ins=proposal()["ins"] + [dict(length=5, counts=[])]),
                      dict(proposal(), conf=[.5]*99), dict(proposal(), conf=[True]*100)):
            with self.assertRaises(ValueError):
                p.proposal_arrays(value, 5)
        for value in (1.001, -.01, np.inf, np.nan):
            scores = [.5]*100; scores[3] = value
            with self.assertRaisesRegex(ValueError, "outside|nonfinite"):
                p.proposal_arrays(dict(proposal(), conf=scores), 5)
        empty = proposal(); empty["ins"][0]["counts"] = ""
        self.assertFalse(p.proposal_arrays(empty, 5)[0][0].any())
        np.testing.assert_array_equal(p.proposal_arrays(dict(proposal(), conf=torch.full((100,), .5)), 5)[1], [.5]*100)

    def test_whitelist_safe_load_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for scene in ("scene0707_00", "../scene0392_00", "scene0392_01"):
                with self.assertRaisesRegex(ValueError, "whitelist"):
                    p.scene_path(root, scene, "proposal")
            with self.assertRaisesRegex(ValueError, "whitelist"):
                p.scene_path(root, p.SCENES[0], "target")
            with mock.patch.object(torch, "load", side_effect=RuntimeError("unsupported numpy scalar")) as load:
                with self.assertRaisesRegex(ValueError, "weights_only.*no unsafe fallback"):
                    p.safe_load(root / "scene0392_00.pth")
                load.assert_called_once_with(root / "scene0392_00.pth", map_location="cpu", weights_only=True)
            # Actual weights_only behavior is exercised by the seven-scene fixture below.
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key], "4")

    def test_synthetic_seven_scene_freeze_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv, roots, fixture_sha = fixture(Path(tmp))
            dev, prop, dc, data, out = roots
            with mock.patch.object(p, "DEV_SHA", fixture_sha), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(argv), 0)  # Test-only monkeypatch; no CLI bypass for real DEV_SHA.
            m = p.read_json(out / "manifest.json")
            self.assertEqual(m["status"], "completed")
            self.assertEqual(m["provenance_status"], "legacy_cache_provenance_partial")
            self.assertTrue(m["conditional_probe_allowed"])
            for key in ("method_success", "formal_eligible", "historical_checkpoint_identity_verified", "query_gt_loaded", "predictions_generated"):
                self.assertFalse(m[key])
            self.assertEqual(m["input_sha256_before"], m["input_sha256_after"])
            self.assertEqual(len(m["output_sha256"]), 7)
            self.assertFalse(any("evaluator" in x or "inst_nostuff" in x or "scene0707" in x for x in m["input_sha256_before"]))
            for scene in p.SCENES:
                relative = f"inputs/{scene}.npz"
                self.assertEqual(p.sha(out/relative), m["output_sha256"][relative])
                with np.load(out/relative, allow_pickle=False) as frozen:
                    self.assertEqual(set(frozen.files), p.OUTPUT_KEYS)
                    for k in ("point_id", "coord", "prob"):
                        np.testing.assert_array_equal(frozen[k], query()[k])
                    self.assertEqual(frozen["dc_feat"].shape, (5, 32))
                    k = 0 if scene == p.SCENES[0] else 3 if scene == p.SCENES[1] else 100
                    self.assertEqual(frozen["masks"].shape, (k, 5))
                    self.assertEqual(frozen["confidence"].shape, (k,))
            empty = m["scene_records"][p.SCENES[0]]
            self.assertTrue(empty["zero_proposals"])
            self.assertIsNone(empty["confidence_min"])
            self.assertIsNone(empty["confidence_max"])
            self.assertEqual(empty["n_proposals"], 0)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                p.main(argv)

    def test_real_sha_gate_and_posthash_mutation_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv, roots, fixture_sha = fixture(Path(tmp)); out = roots[-1]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(argv), 1)
            self.assertIn("SHA256 mismatch", p.read_json(out/"run.json")["error"])
        with tempfile.TemporaryDirectory() as tmp:
            argv, roots, fixture_sha = fixture(Path(tmp)); out = roots[-1]
            original = p.safe_load
            mutated = False
            def mutate_after_hash(path):
                nonlocal mutated
                value = original(path)
                if not mutated:
                    mutated = True
                    with Path(path).open("ab") as f:
                        f.write(b"changed-after-read")
                return value
            with mock.patch.object(p, "DEV_SHA", fixture_sha), mock.patch.object(p, "safe_load", side_effect=mutate_after_hash), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(argv), 1)
            m = p.read_json(out/"manifest.json")
            self.assertEqual(m["status"], "not_valid")
            self.assertFalse(m["conditional_probe_allowed"])
            self.assertIn("input changed during freeze", m["error"])

    def test_first_manifest_and_timer_are_serialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root / "out"
            code = """import importlib.util,sys,time
s=importlib.util.spec_from_file_location('prepare',sys.argv[1])
p=importlib.util.module_from_spec(s); s.loader.exec_module(p)
write=p.write_json
def delayed(path,value):
    if path.name=='manifest.json' and value.get('status')=='preparing': time.sleep(.15)
    write(path,value)
def fake(*args):
    args[-1]({'status':'preparing'})
    time.sleep(5)
p.write_json=delayed; p.freeze_inputs=fake
sys.exit(p.main(sys.argv[2:]))
"""
            args = [sys.executable, "-I", "-B", "-c", code, p.__file__]
            for flag in ("dev-dir", "proposal-dir", "dc-dir", "data-root"):
                args += ["--" + flag, str(root / flag)]
            done = subprocess.run(args + ["--out-dir", str(out), "--wall-seconds", ".05"], capture_output=True, timeout=15)
            self.assertEqual(done.returncode, 2, done.stderr.decode(errors="replace"))
            for name in ("manifest.json", "run.json", "progress.json"):
                self.assertEqual(p.read_json(out/name)["status"], "budget_exhausted")
            # Even a terminal writer failure must terminate this child through finally.
            code = code.replace("    write(path,value)", "    if value.get('status')=='budget_exhausted': raise OSError('terminal write unavailable')\n    write(path,value)", 1)
            args[4] = code
            done = subprocess.run(args + ["--out-dir", str(root / "write_failure"), "--wall-seconds", ".05"], capture_output=True, timeout=15)
            self.assertEqual(done.returncode, 2, done.stderr.decode(errors="replace"))

    def test_budget_only_stops_current_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root / "out"
            code = ("import importlib.util,sys,time; "
                    "s=importlib.util.spec_from_file_location('prepare',sys.argv[1]); "
                    "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); "
                    "p.freeze_inputs=lambda *a: time.sleep(10); sys.exit(p.main(sys.argv[2:]))")
            args = [sys.executable, "-I", "-B", "-c", code, p.__file__]
            for flag in ("dev-dir", "proposal-dir", "dc-dir", "data-root"):
                args += ["--"+flag, str(root/flag)]
            done = subprocess.run(args+["--out-dir", str(out), "--wall-seconds", ".05"], capture_output=True, timeout=15)
            self.assertEqual(done.returncode, 2, done.stderr.decode(errors="replace"))
            for name in ("run.json", "progress.json", "manifest.json"):
                state = p.read_json(out/name)
                self.assertEqual(state["status"], "budget_exhausted")
                self.assertFalse(state["formal_eligible"])
            self.assertTrue({"status", "index", "total", "phase"} <= set(p.read_json(out/"progress.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
